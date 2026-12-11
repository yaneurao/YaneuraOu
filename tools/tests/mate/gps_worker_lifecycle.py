"""Exercise repeated public mate searches, solver switching, stop and timeouts.

Usage: python3 tools/tests/mate/gps_worker_lifecycle.py MATE_ENGINE
Requires a YANEURAOU_MATE_ENGINE build.
"""
import queue
import subprocess
import sys
import threading
import time


EASY = '4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1'
HARD = 'l4pk1l/1r7/p3N1+N2/2p5p/1N1p5/2n2PK2/P2P4P/1P7/L2s5 b R2B4G3SL4P4p 151'
HARD_GPS = 'lnk4n1/2s1g4/2ppp2+B1/1p4Bp1/p8/1PPK4p/P2PP4/2+p4r1/LN7 w RG2SNLP2gsl4p 116'


def main():
    engine, = sys.argv[1:]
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
            line = output.get(timeout=20)
            if line is None:
                raise AssertionError(f'engine exited: {lines[-10:]}')
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def easy_mate():
        send('position sfen ' + EASY)
        send('go mate 1000 depth 1')
        lines = until('checkmate ')
        tokens = lines[-1].split()
        if len(tokens) != 2 or tokens[1] in ('none', 'nomate', 'timeout'):
            raise AssertionError(f'expected one-ply mate: {lines}')

    try:
        send('usi')
        until('usiok')
        send('setoption name USI_Hash value 8')
        for threads in (1, 4):
            send('setoption name Threads value ' + str(threads))
            for solver in ('32bitNodeSolver', 'GPSHistoryExperimental',
                           '64bitNodeSolver', 'GPSHistoryExperimental'):
                send('setoption name SolverType value ' + solver)
                send('isready')
                until('readyok')
                for _ in range(20):
                    easy_mate()
                hard = HARD_GPS if solver == 'GPSHistoryExperimental' else HARD
                send('position sfen ' + hard)
                send('go mate 10000')
                time.sleep(0.02)
                send('stop')
                lines = until('checkmate ')
                if lines[-1] != 'checkmate none':
                    raise AssertionError(f'{solver}: expected stopped search: {lines}')
                send('position sfen ' + hard)
                send('go mate 1')
                lines = until('checkmate ')
                if lines[-1] != 'checkmate timeout':
                    raise AssertionError(f'{solver}: expected timeout: {lines}')
                easy_mate()
                print(f'{solver}, Threads={threads}: passed', flush=True)
        send('quit')
        if process.wait(timeout=10):
            raise AssertionError('engine exited with an error')
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


if __name__ == '__main__':
    main()
