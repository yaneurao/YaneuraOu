"""Check the 17-ply experimental history solvers through USI."""

import argparse
import os
from pathlib import Path
import subprocess
import threading


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('reference')
    args = parser.parse_args()
    data = Path(__file__).with_name('data')
    process = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(180, process.kill)
    watchdog.start()

    def send(command):
        process.stdin.write(command + '\n')
        process.stdin.flush()

    def read_until(prefix):
        lines = []
        while True:
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f'engine exited: {lines[-8:]}')
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines

    try:
        send('usi')
        read_until('usiok')
        for mode, solver, fixture in (
            ('historydfpn17optimal', 'HistoryDfpnFrontierExperimental', 'gps_seventeen_history.tsv'),
            ('historydfpn17optimal', 'HistoryDfpnFrontierSfenExperimental', 'gps_seventeen_problem_history.tsv'),
        ):
            row = (data / fixture).read_text().strip()
            sfen, history = row.split('\t')
            position = ('startpos' if fixture == 'gps_seventeen_history.tsv' else 'sfen ' + sfen)
            reference = subprocess.run([args.reference, mode, '10000000'], input=row + '\n',
                                       text=True, capture_output=True, check=True, timeout=120, env=dict(os.environ, GPS_CORPUS_HASH_MB="128"))
            fields = reference.stdout.strip().split('\t')
            if len(fields) != 4 or fields[2] != '1' or len(fields[3].split()) != 17:
                raise RuntimeError(f'{mode}: {reference.stdout} {reference.stderr}')
            send('setoption name SolverType value ' + solver)
            send('setoption name Threads value 1')
            send('setoption name USI_Hash value 128')
            send('setoption name HistoryDfpnTreeNodes value 2000000')
            send('isready')
            read_until('readyok')
            send('setoption name HistoryDfpnTreeNodes value 1')
            send('isready')
            read_until('readyok')
            send('position ' + position + ' moves ' + history)
            send('go mate 30000 nodes 10000000 depth 17')
            limited = read_until('checkmate ')
            if (limited[-1] != 'checkmate none'
                    or 'info string history dfpn tree limit reached' not in limited):
                raise RuntimeError(f'{solver}: tree limit: {limited}')
            send('setoption name HistoryDfpnTreeNodes value 2000000')
            send('isready')
            read_until('readyok')
            for command, expected in (('go mate 30000 nodes 1 depth 17', 'checkmate none'),
                                      ('go mate 30000 nodes 10000000 depth 15', 'checkmate none'),
                                      ('go mate 30000 nodes 10000000 depth 17', 'checkmate ' + fields[3].strip())):
                send('position ' + position + ' moves ' + history)
                send(command)
                output = read_until('checkmate ')
                if output[-1] != expected:
                    raise RuntimeError(f'{solver} {command}: {output}')
                if 'nodes 1 depth' in command and 'info string history dfpn node limit reached' not in output:
                    raise RuntimeError(f'{solver}: missing node-limit reason: {output}')
                if 'depth 15' in command and 'info string history dfpn not resolved within depth limit' not in output:
                    raise RuntimeError(f'{solver}: missing depth-limit reason: {output}')
            print(f'{solver}: tree and node limits, depth 15 and 17 passed', flush=True)
        send('quit')
        if process.wait(timeout=5):
            raise RuntimeError('engine exited with error')
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()


if __name__ == '__main__':
    main()
