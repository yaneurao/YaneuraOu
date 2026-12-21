"""Verify GPS can search the known 21-ply one-king history beyond 19 plies.

Usage: python3 tools/tests/mate/gps_long_depth_usi.py ENGINE [THREADS]
The resulting line is checked for legality and mate, not all defenses.
Requires python-shogi 1.1.1.
"""
import queue
import subprocess
import sys
import threading

import shogi

POSITION = '4n2nl/3+R1sk2/5p1p1/6G1p/6P2/9/9/9/9 b S2NPr2b3g2s3l13p 1'
HISTORY = ['N*2d', '2c2d']


def main():
    engine = sys.argv[1]
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    proc = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    output = queue.Queue()
    def reader():
        for line in proc.stdout:
            output.put(line.rstrip())
        output.put(None)
    threading.Thread(target=reader, daemon=True).start()
    def send(command):
        proc.stdin.write(command + '\n')
        proc.stdin.flush()
    def until(prefix):
        seen = []
        while True:
            line = output.get(timeout=90)
            if line is None:
                raise RuntimeError(f'engine exited: {seen[-10:]}')
            seen.append(line)
            if line.startswith(prefix):
                return seen
    try:
        send('usi')
        if not any('GPSHistoryExperimental' in line for line in until('usiok')):
            raise RuntimeError('GPSHistoryExperimental needs GPS_DFPN_RESEARCH_OPTIONS')
        send('setoption name SolverType value GPSHistoryExperimental')
        send('setoption name USI_Hash value 4096')
        send(f'setoption name Threads value {threads}')
        send('isready'); until('readyok')
        send('position sfen ' + POSITION + ' moves ' + ' '.join(HISTORY))
        send('go mate 60000 depth 21')
        lines = until('checkmate ')
        moves = lines[-1].split()[1:]
        if not moves or moves[0] in ('none', 'nomate', 'timeout'):
            raise AssertionError(f'21-ply search unresolved: {lines[-5:]}')
        board = shogi.Board(POSITION)
        for token in HISTORY:
            move = shogi.Move.from_usi(token)
            if not board.is_legal(move): raise AssertionError(f'illegal history: {token}')
            board.push(move)
        for index, token in enumerate(moves):
            move = shogi.Move.from_usi(token)
            if not board.is_legal(move): raise AssertionError(f'illegal returned move: {token}')
            board.push(move)
            if index % 2 == 0 and not board.is_check(): raise AssertionError(f'missing check: {token}')
        if not board.is_checkmate(): raise AssertionError('returned line does not end in mate')
        print(f'21-ply search: legal {len(moves)}-move mate line ({threads} threads)')
        send('quit')
        if proc.wait(timeout=10): raise RuntimeError('engine failed')
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


if __name__ == '__main__':
    main()
