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
# 図巧第1番。旧局面はGPSdfpnでstop送信前に解ける。
HARD_GPS = '1pG1B4/Gs+P6/pP7/n1ls5/3k5/nL4+r1b/1+p1p+R4/1S7/2N6 b SP2g1n2l11p 1'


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
            if line.startswith('checkmate ') and prefix != 'checkmate ':
                raise AssertionError(f'unexpected extra reply: {line}')
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def easy_mate(command='go mate 1000 depth 1'):
        send('position sfen ' + EASY)
        send(command)
        lines = until('checkmate ')
        tokens = lines[-1].split()
        if len(tokens) != 2 or tokens[1] in ('none', 'nomate', 'timeout', 'notimplemented'):
            raise AssertionError(f'expected one-ply mate: {lines}')

    try:
        send('usi')
        until('usiok')
        send('setoption name USI_Hash value 8')
        for threads in (1, 4):
            send('setoption name Threads value ' + str(threads))
            for solver in ('32bitNodeSolver', 'GPSdfpn',
                           '64bitNodeSolver', 'GPSdfpn'):
                send('setoption name SolverType value ' + solver)
                send('setoption name USI_Hash value ' + ('256' if solver == 'GPSdfpn' else '8'))
                send('isready')
                until('readyok')
                if solver == 'GPSdfpn':
                    send('setoption name PvInterval value 0')
                    # Stop both immediately after dispatch and during direct search.
                    for delay in (0, 0.02):
                        send('position sfen ' + HARD_GPS)
                        send('go mate infinite')
                        if delay:
                            time.sleep(delay)
                        send('stop')
                        lines = until('checkmate ')
                        if lines[-1] != 'checkmate none':
                            raise AssertionError(f'direct search did not stop: {lines}')
                        easy_mate('go mate infinite')
                    # A finite deadline still needs monitoring with PV disabled.
                    send('position sfen ' + HARD_GPS)
                    send('go mate 1')
                    lines = until('checkmate ')
                    if lines[-1] != 'checkmate timeout':
                        raise AssertionError(f'expected timeout with PV disabled: {lines}')
                    easy_mate()
                    # Replacing a long pending interval must wake the PV thread.
                    send('setoption name PvInterval value 100000')
                    easy_mate('go mate infinite')
                    send('setoption name PvInterval value 10')
                    send('position sfen ' + HARD_GPS)
                    send('go mate infinite')
                    for _ in range(2):
                        lines = until('info time ')
                        if any(line.startswith('checkmate ') for line in lines):
                            raise AssertionError(f'expected periodic PV during search: {lines}')
                    send('stop')
                    lines = until('checkmate ')
                    if lines[-1] != 'checkmate none':
                        raise AssertionError(f'expected stop after periodic PV: {lines}')
                    # No periodic output may escape into the idle interval.
                    time.sleep(0.04)
                    send('isready')
                    lines = until('readyok')
                    if any(line.startswith('info time ') for line in lines):
                        raise AssertionError(f'PV after search completion: {lines}')
                    send('setoption name PvInterval value 1000')
                for _ in range(20):
                    easy_mate()
                hard = HARD_GPS if solver == 'GPSdfpn' else HARD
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
        # Combo values are case-insensitive. Exercise all public solvers after switching.
        for name in ('32bitnodesolver', 'gpsdfpn', '64bitnodesolver'):
            send('setoption name SolverType value ' + name)
            send('isready')
            until('readyok')
            easy_mate()
        send('quit')
        if process.wait(timeout=10):
            raise AssertionError('engine exited with an error')
        while (line := output.get(timeout=10)) is not None:
            if line.startswith('checkmate '):
                raise AssertionError(f'unexpected extra reply: {line}')
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


if __name__ == '__main__':
    main()
