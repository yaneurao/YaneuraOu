"""Retry unresolved independent checks from gps_public_corpus.py without rerunning the engine.

Usage: python3 tools/tests/mate/gps_reverify_public_corpus.py POSITIONS.sfen RESULTS.tsv --solver TanukiMate --depth 7 --output /tmp/reverified.tsv
Requires cshogi and the same position list used for the original results.
"""
import argparse
from collections import Counter
from pathlib import Path

from gps_public_corpus import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('positions', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('--solver', required=True,
                        choices=('32bitNodeSolver', '64bitNodeSolver', 'GPSHistoryExperimental', 'TanukiMate'))
    parser.add_argument('--depth', type=int, required=True)
    parser.add_argument('--verify-nodes', type=int, default=1000000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.depth < 1 or args.verify_nodes < 1:
        parser.error('limits must be positive')
    if args.output.resolve() in (args.positions.resolve(), args.results.resolve()):
        parser.error('output must differ from the input files')
    positions = [line.strip() for line in args.positions.read_text(encoding='utf-8').splitlines() if line.strip()]
    rows = [line.split('\t') for line in args.results.read_text(encoding='utf-8').splitlines()]
    if not positions or len(rows) != len(positions) or any(len(row) != 6 for row in rows):
        raise ValueError('positions and result rows must have the same nonzero length; results need six columns')
    counts = Counter()
    with args.output.open('w', encoding='utf-8') as output:
        for index, (sfen, row) in enumerate(zip(positions, rows), 1):
            if row[0] != str(index):
                raise ValueError(f'unexpected result index: {row[0]}')
            if row[1] in ('mate', 'mate-outside-depth') and row[3] in ('unresolved', 'not-proven-within-depth'):
                moves = row[4].split()
                depth = max(args.depth, len(moves)) if args.solver == 'TanukiMate' else args.depth
                row[3] = validate(sfen, moves, depth, args.verify_nodes, args.solver != 'TanukiMate')
            counts[(row[1], row[3])] += 1
            output.write('\t'.join(row) + '\n')
            output.flush()
    print(f'{len(rows)} positions: {dict(counts)}')


if __name__ == '__main__':
    main()
