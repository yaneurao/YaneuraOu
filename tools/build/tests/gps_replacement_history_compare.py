"""Check a three-way mate comparison, including independent history-df-pn proofs."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess

from gps_compare_mate_lines import read_results, legal_line
from gps_shortest_five_verify import legal_move
from gps_verify_certificate_cshogi import verify_certificate
from gps_verify_history_mate import HistoryVerifier


def independent_certificate(binary, sfen, first, nodes, hash_mb, tree_nodes):
    env = dict(os.environ, GPS_CORPUS_HASH_MB=str(hash_mb),
               GPS_CORPUS_HISTORY_TREE_BYTES=str(hash_mb * 1024 * 1024),
               GPS_CORPUS_HISTORY_TREE_NODES=str(tree_nodes))
    result = subprocess.run([binary, 'historydfpn21certificate', str(nodes)], input=sfen + '\t\n',
                            text=True, capture_output=True, check=True, timeout=120, env=env)
    lines = result.stdout.splitlines()
    fields = lines[0].split('\t') if lines else []
    if (len(fields) != 5 or fields[2] != '1' or int(fields[1]) > nodes
            or 'status=mate ' not in result.stderr or 'certificate-export=complete' not in result.stderr
            or fields[3].split()[0] != first):
        raise RuntimeError('cannot reproduce the USI first move with a complete certificate')
    tree = []
    for line in lines[1:]:
        cells = line.split('\t')
        if len(cells) < 3 or cells[0] != 'certificate' or int(cells[1]) != len(tree):
            raise RuntimeError('malformed certificate node')
        tree.append((cells[2], [int(child) for child in cells[3:]]))
    if not tree or not tree[0][1] or tree[tree[0][1][0]][0] != first:
        raise RuntimeError('certificate has a different first move')
    return verify_certificate(sfen, tree, 21)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', type=Path)
    parser.add_argument('tanuki', type=Path)
    parser.add_argument('any_mate', type=Path)
    parser.add_argument('optimal', type=Path)
    parser.add_argument('certificate_binary')
    parser.add_argument('--nodes', type=int, default=100000)
    parser.add_argument('--hash-mb', type=int, default=8)
    parser.add_argument('--tree-nodes', type=int, default=100000)
    parser.add_argument('--verify-nodes', type=int, default=1000000)
    parser.add_argument('--optimal-diagnostics', type=Path, help='JSONL written by the collection tool')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    if min(args.nodes, args.hash_mb, args.tree_nodes, args.verify_nodes) < 1:
        parser.error('limits must be positive')
    positions = args.corpus.read_text().splitlines()
    if not positions:
        raise ValueError('empty corpus')
    outputs = {name: read_results(path, len(positions)) for name, path in
               (('tanuki', args.tanuki), ('any', args.any_mate), ('optimal', args.optimal))}
    counts = Counter()
    if args.optimal_diagnostics:
        records = [json.loads(line) for line in args.optimal_diagnostics.read_text().splitlines()]
        if len(records) != len(positions):
            raise ValueError('diagnostic and position counts differ')
        for index, record in enumerate(records):
            lines = record.get('output', [])
            if (record.get('line') != index + 1 or not lines
                    or lines[-1] != 'checkmate ' + outputs['optimal'][index]):
                raise ValueError(f'diagnostics differ from result at line {index + 1}')
            if outputs['optimal'][index] == 'none':
                info = [line[len('info string '):] for line in lines if line.startswith('info string ')]
                reason = info[-1] if info else 'no diagnostic'
                counts['optimal-reason:' + reason] += 1
    for i, sfen in enumerate(positions):
        optimal_proven = False
        for name, results in outputs.items():
            result = results[i]
            if result in ('none', 'timeout', 'nomate'):
                counts[f'{name}-{result}'] += 1
                continue
            moves = result.split()
            if not legal_line(sfen, moves):
                raise RuntimeError(f'{name} line {i + 1}: illegal or incomplete witness')
            path = HistoryVerifier(sfen, [], 1)
            for token in moves:
                path.push(legal_move(path.board, token))
                if path.fourfold() is not None:
                    raise RuntimeError(f'{name} line {i + 1}: repetition in witness')
            counts[f'{name}-legal'] += 1
            if name == 'any':
                independent_certificate(args.certificate_binary, sfen, moves[0], args.nodes, args.hash_mb, args.tree_nodes)
                counts['any-first-move-verified'] += 1
            elif name == 'optimal':
                verifier = HistoryVerifier(sfen, [], args.verify_nodes, prune_longer_attacks=True)
                verdict = verifier.verify(moves)
                counts['optimal-' + verdict] += 1
                optimal_proven = verdict == 'exact'
                if verdict == 'unresolved':
                    print(f'optimal line {i + 1}: independent verification reached {verifier.nodes} nodes', flush=True)
                if verdict not in ('exact', 'unresolved'):
                    raise RuntimeError(f'optimal line {i + 1}: {verdict}')
        if outputs['any'][i] not in ('none', 'timeout', 'nomate'):
            if outputs['tanuki'][i] == 'nomate' or outputs['optimal'][i] == 'nomate':
                raise RuntimeError(f'line {i + 1}: nomate contradicts an independently verified mate')
        if optimal_proven and (outputs['tanuki'][i] == 'nomate' or outputs['any'][i] == 'nomate'):
            raise RuntimeError(f'line {i + 1}: nomate contradicts an independently verified optimal line')
        if args.verbose and (i + 1) % 10 == 0:
            print(f'checked {i + 1}/{len(positions)} positions', flush=True)
    print(' '.join(f'{name}={value}' for name, value in sorted(counts.items())), flush=True)


if __name__ == '__main__':
    main()
