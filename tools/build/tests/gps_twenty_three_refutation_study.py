"""Verify mate within 23 and a complete 21-ply refutation on the two-king fixture."""

import argparse
import os
from pathlib import Path
import subprocess

from gps_combine_mate_refutation import combine_verified_trees
from gps_compare_mate_lines import legal_line
from gps_verify_certificate_cshogi import verify_certificate, verify_one_king_certificate_with_added_king
from gps_verify_refutation_cshogi import verify_refutation


def parse_tree(output, label):
    lines = output.splitlines()
    fields = lines[0].split('\t') if lines else []
    if len(fields) != 5 or fields[2] != '1':
        raise RuntimeError('malformed search result')
    tree = []
    for line in lines[1:]:
        cells = line.split('\t')
        if len(cells) < 3 or cells[0] != label or int(cells[1]) != len(tree):
            raise RuntimeError(f'malformed {label} node')
        tree.append((cells[2], [int(child) for child in cells[3:]]))
    return fields, tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('refutation_corpus', help='corpus built with GPS_DFPN_REFUTATION_STUDY')
    parser.add_argument('mate_corpus', help='corpus built with GPS_DFPN_LONG_DEPTH_STUDY')
    parser.add_argument('--one-king', action='store_true', help='also verify the original one-king refutation using python-shogi')
    args = parser.parse_args()
    sfen = (Path(__file__).with_name('data') / 'gps_twenty_three_added_king.sfen').read_text().strip()
    env = dict(os.environ, GPS_CORPUS_HASH_MB='512', GPS_CORPUS_HISTORY_TREE_BYTES='536870912',
               GPS_CORPUS_HISTORY_TREE_NODES='12000000')

    def run(binary, mode, nodes, extra_env=None, position=sfen):
        run_env = dict(env)
        if extra_env:
            run_env.update(extra_env)
        return subprocess.run([binary, mode, str(nodes)], input=position + '\t\n', text=True,
                              capture_output=True, env=run_env, timeout=120, check=True)

    limited = run(args.refutation_corpus, 'historydfpn21refutation', 1)
    fields, tree = parse_tree(limited.stdout, 'refutation')
    if (tree or fields[3:] != ['none', 'none'] or 'status=node-limit' not in limited.stderr
            or 'refutation-export=unavailable' not in limited.stderr):
        raise RuntimeError(f'node limit returned a refutation: {limited.stderr}')
    bounded = run(args.refutation_corpus, 'historydfpn21refutation', 30000000,
                  {'GPS_CORPUS_REFUTATION_NODES': '1'})
    _, bounded_tree = parse_tree(bounded.stdout, 'refutation')
    if (bounded_tree or 'status=refuted-within-depth' not in bounded.stderr
            or 'refutation-export=node-limit' not in bounded.stderr):
        raise RuntimeError(f'partial refutation was exposed: {bounded.stderr}')
    result = run(args.refutation_corpus, 'historydfpn21refutation', 30000000)
    fields, tree = parse_tree(result.stdout, 'refutation')
    if ('status=refuted-within-depth' not in result.stderr
            or 'refutation-export=complete' not in result.stderr or fields[3:] != ['none', 'none']):
        raise RuntimeError(f'complete refutation not available: {result.stderr}')
    count, depth = verify_refutation(sfen, tree, 21)
    if not tree[0][1]:
        raise RuntimeError('expected root attacks')
    damaged = list(tree)
    damaged[0] = (tree[0][0], tree[0][1][1:])
    try:
        verify_refutation(sfen, damaged, 21)
    except ValueError:
        pass
    else:
        raise RuntimeError('refutation with a missing attack was accepted')
    defense_index = tree[0][1][0]
    if not tree[defense_index][1]:
        raise RuntimeError('expected a defense at the first child')
    damaged = list(tree)
    damaged[defense_index] = (tree[defense_index][0], [])
    try:
        verify_refutation(sfen, damaged, 21)
    except ValueError:
        pass
    else:
        raise RuntimeError('refutation with a missing defense was accepted')
    print(f'independent 21-ply refutation: {count} nodes, depth {depth}', flush=True)

    result = run(args.mate_corpus, 'historydfpn23certificate', 500000)
    _, mate_tree = parse_tree(result.stdout, 'certificate')
    if 'status=mate' not in result.stderr or 'certificate-export=complete' not in result.stderr:
        raise RuntimeError(f'mate certificate not available: {result.stderr}')
    count, depth = verify_certificate(sfen, mate_tree, 23)
    print(f'independent 23-ply mate proof: {count} nodes, bound {depth}', flush=True)
    two_king_optimal = combine_verified_trees(mate_tree, tree, 21)
    if not legal_line(sfen, two_king_optimal):
        raise RuntimeError('combined two-king line is not a legal mate')
    print('optimal two-king line: ' + ' '.join(two_king_optimal), flush=True)
    if args.one_king:
        from gps_verify_one_king_refutation import verify_one_king_mate_line, verify_one_king_refutation
        original = (Path(__file__).with_name('data') / 'gps_twenty_three_one_king.sfen').read_text().strip()
        result = run(args.refutation_corpus, 'historydfpn21refutation', 30000000, position=original)
        _, original_tree = parse_tree(result.stdout, 'refutation')
        if 'status=refuted-within-depth' not in result.stderr or 'refutation-export=complete' not in result.stderr:
            raise RuntimeError(f'one-king refutation not available: {result.stderr}')
        count, depth = verify_one_king_refutation(original, original_tree, 21, progress=True)
        print(f'independent one-king 21-ply refutation: {count} nodes, depth {depth}', flush=True)
        proof = run(args.mate_corpus, 'historydfpn23certificate', 500000, position=original)
        _, original_mate_tree = parse_tree(proof.stdout, 'certificate')
        if 'status=mate' not in proof.stderr or 'certificate-export=complete' not in proof.stderr:
            raise RuntimeError(f'one-king mate certificate not available: {proof.stderr}')
        _, bound = verify_one_king_certificate_with_added_king(original, sfen, original_mate_tree, 23, 80)
        if bound > 23:
            raise RuntimeError('mate proof exceeds 23 plies')
        optimal = combine_verified_trees(original_mate_tree, original_tree, 21)
        verify_one_king_mate_line(original, optimal)
        print('optimal one-king line: ' + ' '.join(optimal), flush=True)


if __name__ == '__main__':
    main()
