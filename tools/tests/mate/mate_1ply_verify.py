"""Compare the complete one-ply detector with all cshogi legal moves.

Usage: python3 mate_1ply_verify.py BENCHMARK_BINARY TWO_KING_POSITIONS.sfen
Requires cshogi. Each SFEN is treated as a root with no earlier history.
"""

import argparse
from pathlib import Path
import subprocess

import cshogi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark', type=Path)
    parser.add_argument('positions', type=Path)
    args = parser.parse_args()
    positions = [line.strip() for line in args.positions.read_text().splitlines() if line.strip()]
    if not positions:
        parser.error('positions must not be empty')
    result = subprocess.run([str(args.benchmark.resolve()), str(args.positions), 'dump', '1'],
                            capture_output=True, text=True, check=True)
    rows = [line.split() for line in result.stdout.splitlines() if line.startswith('result ')]
    if len(rows) != len(positions):
        raise RuntimeError('benchmark did not report one result per position')
    mismatches = 0
    found = 0
    for index, (sfen, row) in enumerate(zip(positions, rows), 1):
        board = cshogi.Board(sfen)
        if len(row) != 3 or row[1] != str(index) or not board.is_ok():
            raise ValueError(f'case {index}: invalid result or two-king SFEN')
        mates = set()
        for move in list(board.legal_moves):
            board.push(move)
            mate = board.is_check() and not any(board.legal_moves)
            board.pop()
            if mate:
                mates.add(cshogi.move_to_usi(move))
        found += bool(mates)
        actual = row[2]
        if (actual == 'none') != (not mates) or (actual != 'none' and actual not in mates):
            mismatches += 1
            print(f'{index}: returned {actual}, expected {sorted(mates)}, SFEN {sfen}')
    print(f'cases={len(positions)} mates={found} mismatches={mismatches}')
    if mismatches:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
