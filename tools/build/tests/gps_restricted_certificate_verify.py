#!/usr/bin/env python3
"""Verify restricted certificates and cross-check both bounds with cshogi."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('positions', type=Path)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--depth', type=int, default=5)
    parser.add_argument('--nodes', type=int, default=100000)
    parser.add_argument('--verify-nodes', type=int, default=200000)
    args = parser.parse_args()
    if args.count <= 0 or args.depth < 3 or args.depth % 2 != 1 or args.nodes <= 0 or args.verify_nodes <= 0:
        parser.error('invalid count, depth or node limit')
    rows = args.positions.read_text().splitlines()[:args.count]
    data = '\n'.join(rows) + '\n'

    def run(command):
        return subprocess.run(command, input=data, capture_output=True, text=True, check=True, timeout=120).stdout.splitlines()

    bound = run([args.engine, '--gps-restricted-root-bound', str(args.depth), str(args.nodes)])
    certificates = run([args.engine, '--gps-restricted-certificate', str(args.depth), str(args.nodes)])
    if len(bound) != len(rows) or len(certificates) != len(rows):
        raise RuntimeError('unexpected number of outputs')
    counts = Counter()
    for row, (before, after) in enumerate(zip(bound, certificates), 1):
        b, c = before.split('\t'), after.split('\t')
        if (len(b) != 3 or len(c) != 4 or b[0] not in ('established', 'unknown')
                or c[0] not in ('verified', 'unknown') or int(c[2]) > args.nodes or int(c[3]) > args.nodes):
            raise RuntimeError(f'invalid result row {row}: {before} / {after}')
        if b[2] != c[2] or (b[0] == 'unknown' and (c[0] != 'unknown' or c[1] != '-' or c[3] != '0')):
            raise RuntimeError(f'certificate construction changed bound row {row}')
        if b[0] == 'established' and c[1] != b[1]:
            raise RuntimeError(f'certificate changed first move row {row}')
        counts[f'{b[0]}->{c[0]}'] += 1
    scripts = Path(__file__).parent
    for script, depth, extra in (('gps_meaningful_root_lower_verify.py', args.depth - 2, ['--responses']),
                                  ('gps_restricted_root_bound_verify.py', args.depth, [])):
        subprocess.run([sys.executable, str(scripts / script), args.engine, str(args.positions),
                        '--count', str(args.count), '--depth', str(depth), '--nodes', str(args.nodes),
                        '--verify-nodes', str(args.verify_nodes), *extra], check=True, timeout=120)
    print(f'positions={len(rows)} ' + ' '.join(f'{key}={value}' for key, value in sorted(counts.items())))


if __name__ == '__main__':
    main()
