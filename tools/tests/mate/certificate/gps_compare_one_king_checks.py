"""Compare engine and python-shogi checking moves for black one-king SFENs.

Usage: python3 tools/tests/mate/certificate/gps_compare_one_king_checks.py CORPUS_BINARY POSITIONS.sfen
Requires python-shogi 1.1.1, cshogi, and GPS_ENGINE_INTERFACE_CORPUS=1.
White-to-move rows are skipped. Every used row must lack the black king and
contain the white king. This checks only the supplied root positions.
"""
import argparse
import subprocess

import shogi

from gps_verify_one_king_shogi import OneKingHistory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('positions')
    parser.add_argument('--defenses', type=int, default=0,
                        help='also compare up to this many resulting defender positions')
    args = parser.parse_args()
    if args.defenses < 0:
        parser.error('defenses must not be negative')
    with open(args.positions, encoding='utf-8') as source:
        positions = [line.strip() for line in source if line.strip() and line.split()[1] == 'b']
    if not positions:
        raise ValueError('no black-to-move positions supplied')
    result = subprocess.run([args.engine, 'checks'],
                            input=''.join(position + '\t\n' for position in positions),
                            text=True, capture_output=True, timeout=120, check=True)
    rows = result.stdout.splitlines()
    if len(rows) != len(positions):
        raise AssertionError('unexpected number of engine results')
    children = []
    for index, (position, row) in enumerate(zip(positions, rows)):
        fields = row.split('\t')
        if len(fields) != 4 or int(fields[0]) != index or fields[2] != '1':
            raise AssertionError(f'position {index + 1}: invalid engine result')
        engine_moves = fields[3].split()
        path = OneKingHistory(position, (), 1)
        checks = path.checking_moves()
        expected = {move.usi() for move in checks}
        if len(engine_moves) != len(set(engine_moves)) or set(engine_moves) != expected:
            raise AssertionError(f'position {index + 1}: engine and python-shogi checking moves differ')
        for move in sorted(checks, key=lambda item: item.usi()):
            if len(children) == args.defenses:
                break
            path.push(move)
            children.append(path.board.sfen())
            path.pop()
    print(f'{len(positions)} one-king checking move sets match')
    if args.defenses:
        if not children:
            raise ValueError('no defender positions generated')
        result = subprocess.run([args.engine, 'escapes'],
                                input=''.join(position + '\t\n' for position in children),
                                text=True, capture_output=True, timeout=120, check=True)
        rows = result.stdout.splitlines()
        if len(rows) != len(children):
            raise AssertionError('unexpected number of defender results')
        for index, (position, row) in enumerate(zip(children, rows)):
            fields = row.split('\t')
            board = shogi.Board(position)
            if len(fields) != 4 or int(fields[0]) != index or fields[1:3] != ['1', '1'] or not board.is_check():
                raise AssertionError(f'defender position {index + 1}: invalid engine result')
            engine_moves = fields[3].split()
            expected = {move.usi() for move in board.legal_moves}
            if len(engine_moves) != len(set(engine_moves)) or set(engine_moves) != expected:
                raise AssertionError(f'defender position {index + 1}: move sets differ')
        print(f'{len(children)} one-king defender move sets match')


if __name__ == '__main__':
    main()
