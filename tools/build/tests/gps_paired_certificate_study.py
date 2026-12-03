"""Validate the C++ paired-tree line against independent proof verifiers."""

import argparse
import os
from pathlib import Path
import re
import subprocess

from gps_combine_mate_refutation import combine_verified_trees
from gps_compare_mate_lines import legal_line
from gps_verify_certificate_cshogi import verify_certificate, verify_one_king_certificate_with_added_king
from gps_verify_refutation_cshogi import verify_refutation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', help='corpus with LONG_DEPTH_STUDY and REFUTATION_STUDY')
    parser.add_argument('--one-king', action='store_true', help='also validate the one-king position with python-shogi')
    parser.add_argument('--native-verify', action='store_true', help='also run native proof verification')
    args = parser.parse_args()
    data = Path(__file__).with_name('data')
    added = (data / 'gps_twenty_three_added_king.sfen').read_text().strip()
    positions = [added]
    if args.one_king:
        positions.append((data / 'gps_twenty_three_one_king.sfen').read_text().strip())
    env = dict(os.environ, GPS_CORPUS_HASH_MB='512', GPS_CORPUS_HISTORY_TREE_BYTES='536870912',
               GPS_CORPUS_HISTORY_TREE_NODES='12000000')

    def run(position, limit):
        mode = 'historydfpn23pairedverify' if args.native_verify else 'historydfpn23paired'
        result = subprocess.run([args.binary, mode, str(limit)], input=position + '\t\n',
                                text=True, capture_output=True, env=env, timeout=120, check=True)
        lines = result.stdout.splitlines()
        fields = lines[0].split('\t') if lines else []
        if len(fields) != 5 or fields[2] != '1' or int(fields[1]) > limit:
            raise RuntimeError(f'malformed result: {result.stderr}')
        trees = {'paired-mate': [], 'paired-refutation': []}
        for line in lines[1:]:
            cells = line.split('\t')
            if len(cells) < 3 or cells[0] not in trees or int(cells[1]) != len(trees[cells[0]]):
                raise RuntimeError('malformed tree')
            trees[cells[0]].append((cells[2], [int(child) for child in cells[3:]]))
        return result.stderr, fields, trees

    for position in positions:
        log, fields, trees = run(position, 30000000)
        match = re.search(r'mate-nodes=(\d+) refutation-nodes=(\d+)', log)
        if not match or 'paired=candidate' not in log:
            raise RuntimeError(f'candidate not available: {log}')
        if args.native_verify and ('mate-validation=verified' not in log
                                   or 'refutation-validation=verified' not in log):
            raise RuntimeError(f'native verification did not complete: {log}')
        total, mate_nodes, ref_nodes = int(fields[1]), int(match.group(1)), int(match.group(2))
        if total != mate_nodes + ref_nodes:
            raise RuntimeError('search phases do not share their node accounting')
        mate, refutation = trees['paired-mate'], trees['paired-refutation']
        if position == added:
            verify_certificate(position, mate, 23)
            verify_refutation(position, refutation, 21)
        else:
            from gps_verify_one_king_refutation import verify_one_king_mate_line, verify_one_king_refutation
            verify_one_king_certificate_with_added_king(position, added, mate, 23, 80)
            verify_one_king_refutation(position, refutation, 21, progress=True)
        line = combine_verified_trees(mate, refutation, 21)
        if line != fields[4].split():
            raise RuntimeError('C++ and Python reconstructed different lines')
        if position == added:
            if not legal_line(position, line):
                raise RuntimeError('reconstructed line is not mate')
        else:
            verify_one_king_mate_line(position, line)
        for limit in (1, mate_nodes):
            boundary_log, boundary, partial = run(position, limit)
            if ('paired=unresolved' not in boundary_log or boundary[4].strip() != 'none'
                    or any(partial.values())):
                raise RuntimeError(f'partial pair exposed: {boundary_log}')
            if limit == mate_nodes and boundary[3].strip() == 'none':
                raise RuntimeError('completed mate witness was lost')
        print(f'{"one" if position != added else "two"}-king: '
              f'mate={mate_nodes}, refutation={ref_nodes}, total={total}; line=' + ' '.join(line), flush=True)


if __name__ == '__main__':
    main()
