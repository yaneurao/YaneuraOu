"""Exercise the 19-ply experimental history df-pn through USI."""

import argparse
from pathlib import Path
import subprocess
import threading

from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', help='mate engine built with GPS_DFPN_NINETEEN_STUDY')
    args = parser.parse_args()
    position = (Path(__file__).with_name('data') / 'gps_nineteen_okamoto.sfen').read_text().strip()
    process = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(120, process.kill)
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
        send('setoption name SolverType value HistoryDfpnFrontierSfenExperimental')
        send('setoption name Threads value 1')
        send('setoption name USI_Hash value 8')
        send('isready')
        read_until('readyok')
        for command, reason in (('go mate 30000 nodes 1 depth 19', 'node limit'),
                                ('go mate 30000 nodes 100000 depth 17', 'depth limit')):
            send('position sfen ' + position)
            send(command)
            lines = read_until('checkmate ')
            if lines[-1] != 'checkmate none' or not any(reason in line for line in lines):
                raise RuntimeError(f'{command}: {lines}')
        send('position sfen ' + position)
        send('go mate 30000 nodes 100000 depth 19')
        lines = read_until('checkmate ')
        line = lines[-1].split()[1:]
        verifier = HistoryVerifier(position, [], 1000000)
        if len(line) != 19 or verifier.verify(line) != 'exact':
            raise RuntimeError(f'19-ply result is not optimal: {lines}')
        send('quit')
        if process.wait(timeout=5):
            raise RuntimeError('engine exited with error')
        print(f'19-ply optimal line, node and 17-ply limits passed through USI ({verifier.nodes} independent nodes)',
              flush=True)
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()


if __name__ == '__main__':
    main()
