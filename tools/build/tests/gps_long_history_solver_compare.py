#!/usr/bin/env python3
"""Compare AnyMate solvers on two history-dependent 17-ply fixtures."""
import argparse
from pathlib import Path
import subprocess
import threading

import cshogi
from gps_verify_history_mate import HistoryVerifier, UNKNOWN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('--nodes', type=int, default=2000000)
    parser.add_argument('--verify-nodes', type=int, default=1000000)
    args = parser.parse_args()
    if args.nodes <= 0 or args.verify_nodes <= 0:
        parser.error('node limits must be positive')
    fixtures = Path(__file__).with_name('data')
    proc = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(120, proc.kill)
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

    try:
        send('usi')
        read_until('usiok')
        for option in ('Threads value 1', 'NumaPolicy value none', 'USI_Hash value 128',
                       'RecursiveWitnessGoal value AnyMate', 'HistoryDfpnGoal value AnyMate'):
            send('setoption name ' + option)
        for fixture, startpos in (('gps_seventeen_history.tsv', True),
                                  ('gps_seventeen_problem_history_alt.tsv', False)):
            sfen, history = fixtures.joinpath(fixture).read_text().strip().split('\t')
            prior = history.split()
            for family in ('RecursiveWitness', 'HistoryDfpnFrontier'):
                solver = family + ('Experimental' if startpos else 'SfenExperimental')
                send('setoption name SolverType value ' + solver)
                send('isready')
                read_until('readyok')
                send('position ' + ('startpos' if startpos else 'sfen ' + sfen) + ' moves ' + history)
                send(f'go mate 30000 nodes {args.nodes} depth 17')
                output = read_until('checkmate ')
                reports = [line.split() for line in output if line.startswith('info time ') and 'nodes' in line]
                if not reports:
                    raise RuntimeError(f'missing node count: {output}')
                nodes = int(reports[-1][reports[-1].index('nodes') + 1])
                if nodes > args.nodes:
                    raise RuntimeError(f'node limit exceeded: {output}')
                moves = output[-1].split()[1:]
                if moves == ['none']:
                    print(f'{fixture} {family}: unresolved nodes={nodes}', flush=True)
                    continue
                if not moves or moves[0] in ('nomate', 'timeout'):
                    raise RuntimeError(f'unexpected outcome: {output}')
                board = cshogi.Board(sfen)
                for token in prior:
                    move = board.move_from_usi(token)
                    if not move or not board.is_legal(move):
                        raise RuntimeError(f'illegal history move: {token}')
                    board.push(move)
                attacker = board.turn
                for token in moves:
                    move = board.move_from_usi(token)
                    if not move or not board.is_legal(move):
                        raise RuntimeError(f'illegal witness move: {token}')
                    attack = board.turn == attacker
                    board.push(move)
                    if attack and not board.is_check():
                        raise RuntimeError('witness attack is not check')
                if not board.is_check() or list(board.legal_moves):
                    raise RuntimeError('witness is not mate')
                verifier = HistoryVerifier(sfen, prior + moves[:1], args.verify_nodes, prune_longer_attacks=True)
                verifier.attacker = attacker
                proof = verifier.search(16)
                if proof is UNKNOWN:
                    verification = 'unconfirmed'
                elif isinstance(proof, int):
                    verification = 'verified'
                else:
                    raise RuntimeError(f'first move was refuted by independent search: {output}')
                print(f'{fixture} {family}: mate nodes={nodes} first_move={verification} '
                      f'verify_nodes={verifier.nodes}', flush=True)
        send('quit')
        if proc.wait(timeout=5):
            raise RuntimeError('engine exited with error')
    finally:
        watchdog.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()


if __name__ == '__main__':
    main()
