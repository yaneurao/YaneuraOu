"""Verify 17-ply iterative history solver USI results and shared limits."""

import argparse
from pathlib import Path
import re
import subprocess
import threading

from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('--verify-nodes', type=int, default=10000000)
    args = parser.parse_args()
    if args.verify_nodes < 1:
        parser.error('verify-nodes must be positive')
    process = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(300, process.kill)
    watchdog.start()

    def send(line):
        process.stdin.write(line + '\n')
        process.stdin.flush()

    def read_until(prefix):
        lines = []
        for line in process.stdout:
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines
        raise RuntimeError(f'engine exited while waiting for {prefix}: {lines[-5:]}')

    def search(position, goal, nodes, depth):
        send('setoption name HistoryDfpnGoal value ' + goal)
        send('position ' + position)
        send(f'go mate 30000 nodes {nodes} depth {depth}')
        out = read_until('checkmate ')
        counts = [int(match.group(1)) for line in out if (match := re.match(r'info time \d+ nodes (\d+)', line))]
        if not counts or counts[-1] > nodes:
            raise RuntimeError(f'bad node count: {out}')
        return counts[-1], out[-1][len('checkmate '):]

    try:
        send('usi')
        read_until('usiok')
        for option in ('USI_Hash value 128', 'Threads value 1', 'HistoryDfpnTreeNodes value 2000000'):
            send('setoption name ' + option)
        data = Path(__file__).parent.parent / 'data'
        for fixture, solver in (('gps_seventeen_history.tsv', 'HistoryDfpnIterativeExperimental'),
                                ('gps_seventeen_problem_history.tsv', 'HistoryDfpnIterativeSfenExperimental'),
                                ('gps_seventeen_problem_history_alt.tsv', 'HistoryDfpnIterativeSfenExperimental')):
            sfen, moves = (data / fixture).read_text().strip().split('\t')
            position = ('startpos' if fixture == 'gps_seventeen_history.tsv' else 'sfen ' + sfen) + ' moves ' + moves
            send('setoption name SolverType value ' + solver)
            send('isready')
            read_until('readyok')
            any_nodes, witness = search(position, 'AnyMate', 10000000, 17)
            if witness in ('none', 'timeout', 'nomate') or any_nodes < 2:
                raise RuntimeError(f'{fixture}: initial witness unavailable')
            _, preferred = search(position, 'PreferShort', any_nodes, 17)
            if preferred != witness:
                raise RuntimeError(f'{fixture}: witness lost at shared limit')
            _, incomplete = search(position, 'OptimalLine', any_nodes, 17)
            if incomplete != 'none':
                raise RuntimeError(f'{fixture}: unverified line at shared limit: {incomplete}')
            _, shallow = search(position, 'OptimalLine', 10000000, 15)
            if shallow != 'none':
                raise RuntimeError(f'{fixture}: unexpected shorter line: {shallow}')
            nodes, result = search(position, 'OptimalLine', 10000000, 17)
            line = result.split()
            if len(line) != 17:
                raise RuntimeError(f'{fixture}: 17-ply line missing: {result}')
            verifier = HistoryVerifier(sfen, moves.split(), args.verify_nodes, prune_longer_attacks=True)
            verdict = verifier.verify(line)
            if verdict != 'exact':
                raise RuntimeError(f'{fixture}: verification {verdict} at {verifier.nodes} nodes')
            print(f'{fixture}: first proof={any_nodes}, optimal={nodes}, verification={verifier.nodes}', flush=True)
        send('quit')
        if process.wait(timeout=5):
            raise RuntimeError('engine exited with an error')
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdin.close()
        process.stdout.close()


if __name__ == '__main__':
    main()
