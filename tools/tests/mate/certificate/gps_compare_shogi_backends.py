"""Compare python-shogi and cshogi legal moves on valid two-king SFENs.

Usage: python3 tools/tests/mate/certificate/gps_compare_shogi_backends.py POSITIONS.sfen
Requires cshogi and python-shogi. This checks only supplied root positions.
"""
import argparse

import cshogi
import shogi

from gps_verify_one_king_shogi import OneKingHistory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('positions')
    parser.add_argument('--kingless-shortcut', action='store_true',
                        help='also compare checking-move generators after removing the black king')
    args = parser.parse_args()
    count = 0
    kingless_count = 0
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
            if args.kingless_shortcut and python_board.turn == shogi.BLACK:
                king = python_board.king_squares[shogi.BLACK]
                if king is None:
                    raise ValueError(f'position {count} has no black king')
                python_board.remove_piece_at(king)
                path = OneKingHistory(python_board.sfen(), (), 1)
                expected = set()
                for move in list(path.board.legal_moves):
                    path.push(move)
                    if path.board.is_check():
                        expected.add(move)
                    path.pop()
                before = path.board.sfen(), list(path.states)
                if path.checking_moves() != expected or (path.board.sfen(), path.states) != before:
                    raise AssertionError(f'position {count}: kingless shortcut differs or changed history')
                kingless_count += 1
    if not count:
        raise ValueError('no positions supplied')
    print(f'{count} root legal move sets match')
    if args.kingless_shortcut:
        if not kingless_count:
            raise ValueError('no black-to-move positions supplied for kingless comparison')
        print(f'{kingless_count} kingless root checking move sets match')


if __name__ == '__main__':
    main()
