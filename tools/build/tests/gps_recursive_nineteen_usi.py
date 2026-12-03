#!/usr/bin/env python3
"""Verify the experimental recursive solver's 19-ply USI goals."""
import argparse
from pathlib import Path
import subprocess
import threading

from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    args = parser.parse_args()
    sfen = Path(__file__).with_name('data').joinpath('gps_nineteen_okamoto.sfen').read_text().strip()
    proc = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(60, proc.kill)
    watchdog.start()

    def send(command):
        proc.stdin.write(command + '\n')
        proc.stdin.flush()

    def read_until(prefix):
        lines = []
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f'engine exited: {lines[-8:]}')
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines

    def search(command):
        send('position sfen ' + sfen)
        send(command)
        return read_until('checkmate ')

    try:
        send('usi')
        read_until('usiok')
        for option in ('Threads value 1', 'NumaPolicy value none',
                       'SolverType value RecursiveWitnessSfenExperimental'):
            send('setoption name ' + option)
        send('isready')
        read_until('readyok')
        for goal in ('AnyMate', 'PreferShort', 'OptimalLine'):
            send('setoption name RecursiveWitnessGoal value ' + goal)
            limited = search('go mate 30000 nodes 1 depth 19')
            if limited[-1] != 'checkmate none':
                raise RuntimeError(f'{goal} exceeded node limit: {limited}')
            result = search('go mate 30000 nodes 100000 depth 19')
            moves = result[-1].split()[1:]
            verifier = HistoryVerifier(sfen, [], 1000000, prune_longer_attacks=True)
            if len(moves) != 19 or verifier.verify(moves) != 'exact':
                raise RuntimeError(f'{goal} did not produce independently verified 19-ply line: {result}')
        send('setoption name RecursiveWitnessGoal value AnyMate')
        if search('go mate 30000 nodes 100000 depth 17')[-1] != 'checkmate none':
            raise RuntimeError('17-ply limit unexpectedly solved the 19-ply problem')
        default = search('go mate 30000 nodes 100000')
        if len(default[-1].split()) != 20:
            raise RuntimeError(f'default depth did not allow the 19-ply line: {default}')
        send('quit')
        if proc.wait(timeout=5):
            raise RuntimeError('engine exited with error')
        print('19-ply USI goals, 17-ply limit, default depth and node limit independently verified')
    finally:
        watchdog.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()


if __name__ == '__main__':
    main()
