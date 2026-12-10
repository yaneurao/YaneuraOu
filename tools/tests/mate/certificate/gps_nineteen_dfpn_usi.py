"""Exercise the 19-ply experimental history df-pn through USI."""

import argparse
from pathlib import Path
import subprocess
import threading

import cshogi
from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', help='mate engine with the experimental history df-pn solver')
    parser.add_argument('--iterative', action='store_true', help='use the experimental iterative solver')
    args = parser.parse_args()
    position = (Path(__file__).parent.parent / 'data' / 'gps_nineteen_okamoto.sfen').read_text().strip()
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
        solver = 'HistoryDfpnIterativeSfenExperimental' if args.iterative else 'HistoryDfpnFrontierSfenExperimental'
        send('setoption name SolverType value ' + solver)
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
        info = [item.split() for item in lines if item.startswith('info time ') and 'nodes' in item]
        exact_nodes = int(info[-1][info[-1].index('nodes') + 1])
        for limit, expected in ((exact_nodes, 'mate'), (exact_nodes - 1, 'none')):
            send('position sfen ' + position)
            send(f'go mate 30000 nodes {limit} depth 19')
            result = read_until('checkmate ')
            if (result[-1] == 'checkmate none') != (expected == 'none'):
                raise RuntimeError(f'optimal boundary {limit}: {result}')
        for goal in ('AnyMate', 'PreferShort'):
            send('setoption name HistoryDfpnGoal value ' + goal)
            send('position sfen ' + position)
            send('go mate 30000 nodes 100000 depth 19')
            result = read_until('checkmate ')
            moves = result[-1].split()[1:]
            if not moves or moves[0] in ('none', 'nomate', 'timeout'):
                raise RuntimeError(f'{goal} did not find a mate: {result}')
            board = cshogi.Board(position)
            attacker = board.turn
            for token in moves:
                move = board.move_from_usi(token)
                if not move or not board.is_legal(move):
                    raise RuntimeError(f'{goal}: illegal move {token}')
                attacking = board.turn == attacker
                board.push(move)
                if attacking and not board.is_check():
                    raise RuntimeError(f'{goal}: non-checking attack')
            if not board.is_check() or list(board.legal_moves):
                raise RuntimeError(f'{goal}: witness does not end in mate')
            first = HistoryVerifier(position, moves[:1], 1000000, prune_longer_attacks=True)
            first.attacker = attacker
            length = first.search(18)
            if not isinstance(length, int):
                raise RuntimeError(f'{goal}: first move not independently verified')
        # AnyMate with no explicit depth retains the previous 17-ply default.
        send('setoption name HistoryDfpnGoal value AnyMate')
        send('position sfen ' + position)
        send('go mate 30000 nodes 100000')
        if read_until('checkmate ')[-1] != 'checkmate none':
            raise RuntimeError('unspecified depth no longer uses the 17-ply frontier default')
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
