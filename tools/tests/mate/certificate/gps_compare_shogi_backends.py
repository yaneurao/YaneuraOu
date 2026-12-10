"""Compare python-shogi and cshogi legal moves on valid two-king SFENs.

Usage: python3 tools/tests/mate/certificate/gps_compare_shogi_backends.py POSITIONS.sfen
Requires cshogi and python-shogi. This checks only supplied root positions.
"""
import argparse

import cshogi
import shogi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('positions')
    args = parser.parse_args()
    count = 0
    with open(args.positions, encoding='utf-8') as source:
        for position in source:
            position = position.strip()
            if not position:
                continue
            count += 1
            python_board = shogi.Board(position)
            cshogi_board = cshogi.Board(position)
            if not cshogi_board.is_ok():
                raise ValueError(f'position {count} is not a valid cshogi position')
            python_moves = {move.usi() for move in python_board.legal_moves}
            cshogi_moves = {cshogi.move_to_usi(move) for move in cshogi_board.legal_moves}
            if python_moves != cshogi_moves:
                raise AssertionError(f'position {count}: python-only {sorted(python_moves - cshogi_moves)}, '
                                     f'cshogi-only {sorted(cshogi_moves - python_moves)}')
    if not count:
        raise ValueError('no positions supplied')
    print(f'{count} root legal move sets match')


if __name__ == '__main__':
    main()
