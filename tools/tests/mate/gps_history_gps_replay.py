"""Check the research GPS solver with a real 118-ply history; requires cshogi.

Usage: python3 tools/tests/mate/gps_history_gps_replay.py CORPUS_BINARY
Build CORPUS_BINARY with GPS_ENGINE_INTERFACE_CORPUS=1.
"""
import os
from pathlib import Path
import subprocess
import sys

import cshogi


def main():
    engine, = sys.argv[1:]
    fixture = Path(__file__).parent / 'data' / 'gps_history_sensitive_118.moves'
    moves = fixture.read_text(encoding='utf-8').split()
    assert len(moves) == 118
    board = cshogi.Board()
    initial = board.sfen()
    for text in moves:
        move = board.move_from_usi(text)
        assert board.is_legal(move), text
        board.push(move)
    env = dict(os.environ, GPS_HISTORY_GPS_DEPTH='1', GPS_HISTORY_GPS_LINE='1',
               GPS_HISTORY_GPS_RECORD_BYTES=str(16 * 1024 * 1024))
    env.pop('GPS_HISTORY_GPS_INDEX_SLOTS', None)
    row = initial + '\t' + ' '.join(moves) + '\n'
    def run(environment):
        return subprocess.run([engine, 'historygpsstudy', '100000'], input=row, env=environment,
                              text=True, capture_output=True, check=True, timeout=60).stdout.strip()

    output = run(env)
    linear = dict(env, GPS_HISTORY_GPS_INDEX_SLOTS='0')
    unbounded = dict(env)
    del unbounded['GPS_HISTORY_GPS_RECORD_BYTES']
    assert run(linear) == output and run(unbounded) == output
    status, _, line = output.split('\t')
    assert status == 'mate' and line == 'G*4b', output
    move = board.move_from_usi(line)
    assert board.is_legal(move)
    board.push(move)
    assert board.is_check() and not any(board.legal_moves)
    invalid = subprocess.run([engine, 'historygpsstudy', '100000'],
                             input=initial + '\t7g7z\n', env=env, text=True,
                             capture_output=True, timeout=60)
    assert invalid.returncode != 0
    print('118-ply history, mate line and invalid history: passed')


if __name__ == '__main__':
    main()
