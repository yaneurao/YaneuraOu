"""Independently check research GPS one-king repetition and mate.

Usage: python3 tools/tests/mate/gps_history_gps_one_king.py CORPUS_BINARY
Requires python-shogi 1.1.1, cshogi and GPS_ENGINE_INTERFACE_CORPUS=1.
"""
import os
from pathlib import Path
import subprocess
import sys

import shogi

sys.path.insert(0, str(Path(__file__).parent / 'certificate'))
from gps_compare_one_king_history import IndependentSearch
from gps_verify_history_mate import UNKNOWN
from gps_verify_one_king_shogi import legal_line


def run(engine, position, history, depth, adjudicate):
    env = dict(os.environ, GPS_HISTORY_GPS_DEPTH=str(depth), GPS_HISTORY_GPS_LINE='1',
               GPS_HISTORY_GPS_RECORD_BYTES=str(16 * 1024 * 1024))
    for name in ('GPS_HISTORY_GPS_ADJUDICATE', 'GPS_HISTORY_GPS_RECORD_LIMIT', 'GPS_HISTORY_GPS_INDEX_SLOTS'):
        env.pop(name, None)
    if adjudicate:
        env['GPS_HISTORY_GPS_ADJUDICATE'] = '1'
    row = position + ('\t' + ' '.join(history) if history else '') + '\n'
    output = subprocess.run([engine, 'historygpsstudy', '100000'], input=row, env=env,
                            text=True, capture_output=True, check=True, timeout=60).stdout.strip()
    status, nodes, line = output.split('\t')
    if not 0 < int(nodes) <= 100000:
        raise AssertionError(f'invalid node count: {output}')
    return status, line


def main():
    engine, = sys.argv[1:]
    board = shogi.Board('5k3/9/4R4/9/9/9/9/9/9 b - 1')
    board.push_usi('5c4c')
    position = board.sfen()
    cycle = ['4a5a', '4c5c', '5a4a', '5c4c']
    history = cycle * 2 + cycle[:3]
    oracle = IndependentSearch(position, history)
    move = shogi.Move.from_usi(cycle[3])
    if not oracle.board.is_legal(move):
        raise AssertionError('illegal checking repetition')
    oracle.push(move)
    if not oracle.board.is_check() or oracle.fourfold() != 'not-mate':
        raise AssertionError('checking repetition was not recognized')
    oracle.pop()
    result = oracle.search(3)
    if result is UNKNOWN or result is not None:
        raise AssertionError('independent search did not refute mate within three plies')
    if run(engine, position, history, 3, False) != ('unknown', 'none'):
        raise AssertionError('unexpected result without adjudication')
    if run(engine, position, history, 3, True) != ('no-mate-within-depth', 'none'):
        raise AssertionError('unexpected result with adjudication')

    for piece in ('G', 'S', 'P', 'N', 'B', 'R', 'L'):
        board = shogi.Board(f'5k3/9/4R4/9/9/9/9/9/9 b {piece} 1')
        board.push_usi('5c4c')
        position = board.sfen()
        oracle = IndependentSearch(position, history)
        expected = oracle.search(3)
        if expected is UNKNOWN:
            raise AssertionError(f'{piece}: independent result unresolved')
        status, line = run(engine, position, history, 3, True)
        if expected is None:
            if (status, line) != ('no-mate-within-depth', 'none'):
                raise AssertionError(f'{piece}: expected a refutation: {status} {line}')
        else:
            if status != 'mate' or not legal_line(position, line.split(), history):
                raise AssertionError(f'{piece}: invalid mate line: {status} {line}')
            oracle = IndependentSearch(position, history)
            move = shogi.Move.from_usi(line.split()[0])
            if not oracle.board.is_legal(move):
                raise AssertionError(f'{piece}: illegal mate move')
            oracle.push(move)
            child = oracle.search(2)
            if not oracle.board.is_check() or oracle.fourfold() is not None or child is UNKNOWN or child is None:
                raise AssertionError(f'{piece}: mate move was not independently proved')

    mate = '4k4/9/3LGL3/9/9/9/9/9/9 b G 1'
    mate_oracle = IndependentSearch(mate, [])
    if mate_oracle.search(1) != 1:
        raise AssertionError('independent search did not find a one-ply mate')
    status, line = run(engine, mate, [], 1, True)
    if status != 'mate' or not legal_line(mate, line.split()):
        raise AssertionError(f'invalid one-king mate line: {status} {line}')
    print('eight one-king checking histories and one-ply mate: independently verified')


if __name__ == '__main__':
    main()
