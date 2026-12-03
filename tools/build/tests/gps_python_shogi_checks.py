"""Compare python-shogi checking moves with the GPS corpus driver."""

import argparse
from pathlib import Path
import subprocess

try:
    import shogi
except ImportError as exc:
    raise SystemExit('this comparison requires python-shogi') from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('corpus', type=Path, help='one root SFEN per line')
    args = parser.parse_args()
    positions = args.corpus.read_text().splitlines()
    if not positions or any(not line.strip() for line in positions):
        parser.error('corpus must contain nonempty SFEN lines')
    result = subprocess.run([str(args.binary), 'checks'], input=''.join(s + '\n' for s in positions),
                            text=True, capture_output=True, check=True, timeout=120)
    rows = result.stdout.splitlines()
    if len(rows) != len(positions):
        raise ValueError('result count differs')
    for i, (sfen, row) in enumerate(zip(positions, rows)):
        fields = row.split('\t')
        if len(fields) != 4 or fields[0] != str(i) or fields[2] != '1':
            raise ValueError(f'line {i + 1}: invalid corpus result')
        moves = fields[3].split()
        if len(moves) != len(set(moves)):
            raise ValueError(f'line {i + 1}: duplicate checking move')
        board = shogi.Board(sfen)
        expected = set()
        for move in board.legal_moves:
            board.push(move)
            checking = board.is_check()
            board.pop()
            if checking:
                expected.add(move.usi())
        actual = set(moves)
        if actual != expected:
            raise ValueError(f'line {i + 1}: missing={sorted(expected - actual)} extra={sorted(actual - expected)}')
    print(f'{len(positions)} positions: checking moves agree')


if __name__ == '__main__':
    main()
