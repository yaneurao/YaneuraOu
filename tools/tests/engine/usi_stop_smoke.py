#!/usr/bin/env python3
"""Check immediate stop and terminal-position infinite/ponder USI behavior.

Usage: python3 tools/tests/engine/usi_stop_smoke.py path/to/engine
"""
import queue
import subprocess
import sys
import threading
import time


def main():
    process = subprocess.Popen([sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = queue.Queue()
    def read_output():
        for line in process.stdout:
            lines.put(line.rstrip())
    threading.Thread(target=read_output, daemon=True).start()

    def send(command):
        process.stdin.write(command + '\n')
        process.stdin.flush()

    def wait_for(prefix, timeout=20):
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f'timed out waiting for {prefix}')
            line = lines.get(timeout=remaining)
            if line.startswith('info ') and ' pv' in line:
                pv = line.split(' pv', 1)[1].strip()
                if not pv:
                    raise AssertionError('empty PV: ' + line)
            if line.startswith(prefix):
                return line

    try:
        send('usi')
        wait_for('usiok')
        send('setoption name USI_Hash value 16')
        send('setoption name Threads value 1')
        send('setoption name BookFile value no_book')
        send('setoption name MultiPV value 20')
        send('isready')
        wait_for('readyok')
        send('position startpos')
        for _ in range(10):
            send('go infinite')
            send('stop')
            wait_for('bestmove ')
        # White is checkmated and has no legal moves.
        send('position sfen 4k4/3GGG3/3GRG3/9/9/9/9/9/4K4 w - 1')
        for command, release in [('go infinite', 'stop'), ('go ponder', 'ponderhit')]:
            send(command)
            try:
                line = wait_for('bestmove ', timeout=0.3)
            except queue.Empty:
                pass
            except AssertionError as exc:
                if not str(exc).startswith('timed out waiting'):
                    raise
            else:
                raise AssertionError(f'{command} returned prematurely: {line}')
            send(release)
            if wait_for('bestmove ') != 'bestmove resign':
                raise AssertionError('terminal position did not resign')
        print('USI stop and ponder smoke test passed')
    finally:
        if process.poll() is None:
            send('quit')
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == '__main__':
    main()
