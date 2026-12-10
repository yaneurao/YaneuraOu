"""Independently verify paired certificates on a corpus of one SFEN per line.

Usage: python3 tools/tests/mate/certificate/gps_paired_certificate_corpus.py ENGINE POSITIONS.sfen
ENGINE must have GPS_ENGINE_INTERFACE_CORPUS=1, GPS_DFPN_REFUTATION_STUDY,
GPS_DFPN_LONG_DEPTH_STUDY and GPS_DFPN_FLAT_CERTIFICATE_STUDY enabled.
The default is at most 20 positions, 100000 nodes each, and depth 11.
Requires cshogi. Unresolved positions are counted, not treated as non-mates.
"""
import argparse
import hashlib
import os
import re
import subprocess

from gps_combine_mate_refutation import combine_verified_trees
from gps_paired_variable_depth_check import legal_line
from gps_verify_certificate_cshogi import verify_certificate
from gps_verify_refutation_cshogi import verify_refutation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('positions')
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--nodes', type=int, default=100000)
    parser.add_argument('--depth', type=int, default=11)
    parser.add_argument('--tree-nodes', type=int, default=1000000)
    parser.add_argument('--tree-mib', type=int, default=128)
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    if (args.count < 1 or args.nodes < 1 or args.tree_nodes < 1 or args.tree_mib < 1
            or args.depth < 1 or args.depth > 31 or args.depth % 2 != 1):
        parser.error('limits must be positive; depth must be odd and at most 31')
    env = dict(os.environ, GPS_CORPUS_PAIRED_DIRECT_FLAT='1', GPS_CORPUS_PAIRED_FLAT_VIEW='1',
               GPS_CORPUS_HISTORY_TREE_BYTES=str(args.tree_mib * 1024 * 1024),
               GPS_CORPUS_HISTORY_TREE_NODES=str(args.tree_nodes), GPS_CORPUS_PAIR_DEPTH=str(args.depth))
    checked = verified = 0
    with open(args.positions, encoding='utf-8') as source:
        for position in source:
            position = position.strip()
            if not position:
                continue
            if checked == args.count:
                break
            checked += 1
            result = subprocess.run([args.engine, 'historydfpnpairedauto', str(args.nodes)],
                                    input=position + '\t\n', text=True, capture_output=True,
                                    env=env, timeout=120, check=True)
            lines = result.stdout.splitlines()
            fields = lines[0].split('\t')
            if len(fields) != 5:
                raise AssertionError('invalid corpus result')
            line_hash = hashlib.sha256('\t'.join(fields[3:]).encode()).hexdigest()
            if 'paired=candidate' not in result.stderr:
                if args.verbose:
                    print(f'{checked}\tunresolved\t{fields[1]}\t{line_hash}', flush=True)
                continue
            if 'direct-flat=verified' not in result.stderr:
                raise AssertionError('direct flat certificate comparison was not performed')
            match = re.search(r'final-candidate-depth=(\d+)', result.stderr)
            if not match:
                raise AssertionError('missing certificate result')
            depth = int(match.group(1))
            trees = {'paired-mate': [], 'paired-refutation': []}
            for line in lines[1:]:
                cells = line.split('\t')
                rows = trees[cells[0]]
                if int(cells[1]) != len(rows):
                    raise AssertionError('non-sequential certificate node')
                rows.append((cells[2], [int(child) for child in cells[3:]]))
            mate_nodes, _ = verify_certificate(position, trees['paired-mate'], depth)
            refutation_nodes = 0
            if depth > 1:
                refutation_nodes, _ = verify_refutation(position, trees['paired-refutation'], depth - 2)
                if combine_verified_trees(trees['paired-mate'], trees['paired-refutation'], depth - 2) != fields[4].split():
                    raise AssertionError('certificate line mismatch')
            if not legal_line(position, fields[4].split()):
                raise AssertionError('invalid mating line')
            verified += 1
            if args.verbose:
                tree_hash = hashlib.sha256('\n'.join(lines[1:]).encode()).hexdigest()
                print(f'{checked}\tverified\t{depth}\t{fields[1]}\t{mate_nodes}\t{refutation_nodes}'
                      f'\t{line_hash}\t{tree_hash}', flush=True)
    if not checked:
        raise ValueError('no positions supplied')
    print(f'{verified} verified; {checked - verified} unresolved; {checked} positions')


if __name__ == '__main__':
    main()
