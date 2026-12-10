"""Compare one-king fourfold classification with the engine.

Usage: python3 tools/tests/mate/certificate/gps_compare_one_king_history.py CORPUS_BINARY
Requires python-shogi 1.1.1, cshogi and GPS_ENGINE_INTERFACE_CORPUS=1.
"""
import argparse
import subprocess

import shogi

from gps_verify_one_king_shogi import OneKingHistory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    args = parser.parse_args()
    quiet = '4k4/9/9/9/9/9/G8/9/9 b - 1'
    quiet_cycle = ['9g9f', '5a4a', '9f9g', '4a5a']
    checking = shogi.Board('5k3/9/4R4/9/9/9/9/9/9 b - 1')
    checking.push_usi('5c4c')
    checking_start = checking.sfen()
    checking_cycle = ['4a5a', '4c5c', '5a4a', '5c4c']
    cases = [(quiet, quiet_cycle * 2, quiet_cycle, 'neither', 'draw', 'black'),
             (checking_start, checking_cycle * 2 + checking_cycle[:3], ['5c4c'],
              'black-only', 'win', 'white')]
    for initial, history, tail, category, repetition, side in cases:
        path = OneKingHistory(initial, history, 1)
        for token in tail:
            move = shogi.Move.from_usi(token)
            if not path.board.is_legal(move):
                raise ValueError(f'illegal move: {token}')
            path.push(move)
        if path.fourfold() != 'not-mate':
            raise AssertionError('python-shogi history did not reject fourfold mate')
        result = subprocess.run([args.engine, 'historyclassify'],
                                input=initial + '\t' + ' '.join(history + tail) + '\n',
                                text=True, capture_output=True, timeout=30, check=True)
        if result.stdout.strip().split('\t') != ['0', 'fourfold', category, repetition, side]:
            raise AssertionError(f'engine classification differs: {result.stdout!r}')
    print('one-king normal repetition and perpetual check match')


if __name__ == '__main__':
    main()
