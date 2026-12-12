"""Validate public GPS USI one-king mates with python-shogi.

Usage: python3 tools/tests/mate/gps_public_one_king_usi.py MATE_ENGINE [THREADS]
Requires python-shogi 1.1.1 and a YANEURAOU_MATE_ENGINE build.
"""
import queue
from pathlib import Path
import subprocess
import sys
import threading

import shogi

sys.path.insert(0, str(Path(__file__).parent / 'certificate'))
from gps_compare_one_king_history import IndependentSearch
from gps_verify_history_mate import UNKNOWN


POSITIONS = (
    '4k4/9/3LGL3/9/9/9/9/9/9 b G 1',
    '9/9/9/9/9/9/3lgl3/9/4K4 w g 1',
)
THREE_PLY = (
    'l5+R1l/4kS3/p4pnpp/2Pppb3/6p1P/P2s5/NP2+nPPR1/2+bS2G2/L6NL b 3GSP4p 93',
    'l+SR3Gnl/5+BGSk/3p2np1/p1p1ppp1p/9/3+b2P1P/PP3PN2/5gS2/L4G1RL b SN2P3p 101',
)


def main():
    engine = sys.argv[1]
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    if threads < 1:
        raise ValueError("threads must be positive")
    process = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    output = queue.Queue()

    def reader():
        for line in process.stdout:
            output.put(line.rstrip())
        output.put(None)

    threading.Thread(target=reader, daemon=True).start()

    def send(command):
        process.stdin.write(command + '\n')
        process.stdin.flush()

    def until(prefix):
        lines = []
        while True:
            line = output.get(timeout=60)
            if line is None:
                raise RuntimeError(f'engine exited: {lines[-10:]}')
            lines.append(line)
            if line.startswith(prefix):
                return lines

    try:
        send('usi')
        until('usiok')
        send('setoption name USI_Hash value 8')
        send(f'setoption name Threads value {threads}')
        send('setoption name SolverType value GPSHistoryExperimental')
        send('isready')
        until('readyok')
        for sfen in POSITIONS:
            board = shogi.Board(sfen)
            send('position sfen ' + sfen)
            send('go mate 10000 depth 1')
            result = until('checkmate ')[-1].split()[1:]
            if len(result) != 1 or result[0] in ('none', 'nomate', 'timeout'):
                raise AssertionError(f'expected one-ply mate: {sfen}: {result}')
            move = shogi.Move.from_usi(result[0])
            if not board.is_legal(move):
                raise AssertionError(f'illegal result: {sfen}: {result}')
            board.push(move)
            if not board.is_checkmate():
                raise AssertionError(f'not mate: {sfen}: {result}')
        for sfen in THREE_PLY:
            board = shogi.Board(sfen)
            send('position sfen ' + sfen)
            send('go mate 10000 depth 3')
            result = until('checkmate ')[-1].split()[1:]
            if len(result) != 3 or result[0] in ('none', 'nomate', 'timeout'):
                raise AssertionError(f'expected three-ply mate: {sfen}: {result}')
            for index, token in enumerate(result):
                move = shogi.Move.from_usi(token)
                if not board.is_legal(move):
                    raise AssertionError(f'illegal result: {sfen}: {result}')
                board.push(move)
                if index % 2 == 0 and not board.is_check():
                    raise AssertionError(f'non-checking attack: {sfen}: {result}')
            if not board.is_checkmate():
                raise AssertionError(f'not mate: {sfen}: {result}')
            verifier = IndependentSearch(sfen, [])
            verifier.push(shogi.Move.from_usi(result[0]))
            proof = verifier.search(2)
            if proof is UNKNOWN or proof is None:
                raise AssertionError(f'first move not independently proved: {sfen}: {result}')
        send('quit')
        if process.wait(timeout=10):
            raise RuntimeError('engine exited with an error')
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
    print('public GPS one-king mates and all defenses: passed')


if __name__ == '__main__':
    main()
