#!/usr/bin/env python3
"""Compare experimental USI solvers on history-sensitive positions and node budgets."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess
import threading

import cshogi
from gps_verify_history_mate import HistoryVerifier, UNKNOWN


def run(engine, rows, depth, limit):
    proc = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(90, proc.kill)
    watchdog.start()

    def send(line):
        proc.stdin.write(line + '\n')
        proc.stdin.flush()

    def read(prefix):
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
        read('usiok')
        for option in ('Threads value 1', 'NumaPolicy value none',
                       'SolverType value RecursiveWitnessSfenExperimental'):
            send('setoption name ' + option)
        send('isready')
        read('readyok')
        results = []
        for row in rows:
            fields = row.split('\t')
            sfen = fields[0]
            history = fields[1] if len(fields) > 1 else ''
            send('position sfen ' + sfen + (' moves ' + history if history else ''))
            send(f'go mate 30000 nodes {limit} depth {depth}')
            output = read('checkmate ')
            reports = [line.split() for line in output if line.startswith('info time ') and 'nodes' in line]
            if not reports:
                raise RuntimeError(f'no node count: {output}')
            nodes = int(reports[-1][reports[-1].index('nodes') + 1])
            line = output[-1].split()[1:]
            if not line or line[0] in ('nomate', 'timeout') or nodes > limit:
                raise RuntimeError(f'unexpected result: {output}')
            results.append((line, nodes))
        send('quit')
        if proc.wait(timeout=5):
            raise RuntimeError('engine exited with error')
        return results
    finally:
        watchdog.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before')
    parser.add_argument('after')
    parser.add_argument('positions', type=Path)
    parser.add_argument('--depth', type=int, default=7)
    parser.add_argument('--nodes', type=int, default=200000)
    args = parser.parse_args()
    if not 1 <= args.depth <= 17 or args.nodes <= 0:
        parser.error('depth must be 1..17 and nodes must be positive')
    rows = args.positions.read_text().splitlines()
    before = run(args.before, rows, args.depth, args.nodes)
    after = run(args.after, rows, args.depth, args.nodes)
    counts = Counter()
    node_delta = 0
    for index, ((a, an), (b, bn)) in enumerate(zip(before, after), 1):
        a_status, b_status = ('unknown' if a == ['none'] else 'mate'), ('unknown' if b == ['none'] else 'mate')
        counts[f'{a_status}->{b_status}'] += 1
        node_delta += bn - an
        counts['nodes_increased' if bn > an else 'nodes_decreased' if bn < an else 'nodes_unchanged'] += 1
        fields = rows[index - 1].split('\t')
        sfen = fields[0]
        history = fields[1].split() if len(fields) > 1 else []
        for label, line in (('before', a), ('after', b)):
            if line == ['none']:
                continue
            board = cshogi.Board(sfen)
            for token in history:
                move = board.move_from_usi(token)
                if not move or not board.is_legal(move):
                    raise RuntimeError(f'illegal history row {index}: {token}')
                board.push(move)
            attacker = board.turn
            for token in line:
                move = board.move_from_usi(token)
                if not move or not board.is_legal(move):
                    raise RuntimeError(f'illegal line row {index}: {token}')
                attack = board.turn == attacker
                board.push(move)
                if attack and not board.is_check():
                    raise RuntimeError(f'non-checking attack row {index}')
            if not board.is_check() or list(board.legal_moves):
                raise RuntimeError(f'line is not mate row {index}')
            verifier = HistoryVerifier(sfen, history + line[:1], 200000, prune_longer_attacks=True)
            verifier.attacker = attacker
            proof = verifier.search(args.depth - 1)
            if proof is UNKNOWN:
                counts[label + '_verification_unconfirmed'] += 1
            elif proof is None or proof + 1 != len(line):
                raise RuntimeError(f'fixed first move not verified row {index}')
            else:
                counts[label + '_verified'] += 1
        print(f'row={index} before={a_status} nodes={an} after={b_status} nodes={bn}')
    print(' '.join(f'{key}={value}' for key, value in sorted(counts.items())))
    print(f'total_node_delta={node_delta:+d}')


if __name__ == '__main__':
    main()
