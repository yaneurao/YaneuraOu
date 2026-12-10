"""Verify iterative history solver USI searches on 15-ply history fixtures."""

import argparse
from pathlib import Path
import subprocess
import threading

import cshogi
from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('--verify-nodes', type=int, default=10000000)
    args = parser.parse_args()
    if args.verify_nodes < 1:
        parser.error('verify-nodes must be positive')
    rows = (Path(__file__).parent.parent / 'data' / 'gps_fifteen_history.tsv').read_text().splitlines()
    process = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(180, process.kill)
    watchdog.start()

    def send(line):
        process.stdin.write(line + '\n')
        process.stdin.flush()

    def wait(prefix):
        lines = []
        for line in process.stdout:
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines
        raise RuntimeError(f'engine exited waiting for {prefix}: {lines[-5:]}')

    def ready(solver):
        send('setoption name SolverType value ' + solver)
        send('isready')
        wait('readyok')

    def search(position, command):
        send('position ' + position)
        send(command)
        return wait('checkmate ')

    try:
        send('usi')
        wait('usiok')
        for option in ('USI_Hash value 32', 'Threads value 1', 'HistoryDfpnTreeNodes value 500000',
                       'HistoryDfpnGoal value OptimalLine'):
            send('setoption name ' + option)
        for index, solver in ((2, 'HistoryDfpnIterativeExperimental'),
                              (0, 'HistoryDfpnIterativeSfenExperimental')):
            sfen, moves = rows[index].split('\t')
            history = moves.split()
            if index == 2 and (sfen != cshogi.STARTING_SFEN or len(history) != 102):
                raise RuntimeError('unexpected startpos fixture')
            position = ('startpos' if index == 2 else 'sfen ' + sfen) + ' moves ' + moves
            if index == 0:
                rejected = search(position, 'go mate 30000 nodes 1000000 depth 15')
                if rejected[-1] != 'checkmate none':
                    raise RuntimeError(f'startpos-only solver accepted SFEN origin: {rejected}')
            ready(solver)
            for command in ('go mate 30000 nodes 1 depth 15', 'go mate 30000 nodes 1000000 depth 13'):
                output = search(position, command)
                if output[-1] != 'checkmate none':
                    raise RuntimeError(f'limit not respected: {command}: {output}')
            output = search(position, 'go mate 30000 nodes 1000000 depth 15')
            line = output[-1].split()[1:]
            if len(line) != 15:
                raise RuntimeError(f'15-ply line missing: {output}')
            verifier = HistoryVerifier(sfen, history, args.verify_nodes, prune_longer_attacks=True)
            verdict = verifier.verify(line)
            if verdict != 'exact':
                raise RuntimeError(f'independent verification: {verdict}, nodes={verifier.nodes}')
            send('position ' + position)
            send('go mate infinite depth 15')
            send('stop')
            stopped = wait('checkmate ')[-1]
            if stopped == 'checkmate nomate':
                raise RuntimeError('stopped search claimed no mate')
            if search(position, 'go mate 30000 nodes 1000000 depth 15')[-1] != output[-1]:
                raise RuntimeError('search did not recover after stop')
            print(f'{solver}: 15-ply line independently verified, {verifier.nodes} verification nodes', flush=True)
        long_history = (Path(__file__).parent.parent / 'data' / 'gps_startpos_513.moves').read_text().split()
        ready('HistoryDfpnIterativeExperimental')
        for length, message in ((512, 'history dfpn not resolved within depth limit'),
                                (513, 'history dfpn could not validate input history')):
            position = 'startpos moves ' + ' '.join(long_history[:length])
            output = search(position, 'go mate 30000 nodes 1000 depth 15')
            if output[-1] != 'checkmate none' or 'info string ' + message not in output:
                raise RuntimeError(f'{length}-ply history handling: {output}')
        print('512/513-ply history boundary verified', flush=True)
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
