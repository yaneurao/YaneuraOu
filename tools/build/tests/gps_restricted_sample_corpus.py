#!/usr/bin/env python3
"""Check sampled proof paths without treating them as optimal PVs."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess

import cshogi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('positions', type=Path)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--depth', type=int, default=5)
    parser.add_argument('--nodes', type=int, default=100000)
    args = parser.parse_args()
    if args.count <= 0 or args.nodes <= 0 or args.depth < 3 or args.depth % 2 != 1:
        parser.error('invalid count, depth or node limit')
    rows = args.positions.read_text().splitlines()[:args.count]
    data = '\n'.join(rows) + '\n'

    def run(sample):
        cmd = [args.engine, '--gps-restricted-root-bound', str(args.depth), str(args.nodes)]
        if sample:
            cmd.append('sample')
        return subprocess.run(cmd, input=data, text=True, capture_output=True,
                              check=True, timeout=120).stdout.splitlines()

    plain, sampled = run(False), run(True)
    if len(plain) != len(rows) or len(sampled) != len(rows):
        raise RuntimeError('unexpected number of outputs')
    counts = Counter()
    for row, (sfen, raw, traced) in enumerate(zip(rows, plain, sampled), 1):
        a, b = raw.split('\t'), traced.split('\t')
        if len(a) != 3 or a != b[:3] or a[0] not in ('established', 'unknown'):
            raise RuntimeError(f'proof changed row {row}: {raw} / {traced}')
        counts[a[0]] += 1
        if a[0] == 'unknown':
            if len(b) != 3:
                raise RuntimeError(f'partial sample row {row}')
            continue
        if len(b) != 5 or b[3] not in ('ordinary', 'recursive'):
            raise RuntimeError(f'invalid sample row {row}: {traced}')
        moves = b[4].split()
        if not moves or moves[0] != a[1] or len(moves) > args.depth:
            raise RuntimeError(f'invalid sample length or first move row {row}')
        board = cshogi.Board(sfen)
        attacker = board.turn
        for token in moves:
            move = board.move_from_usi(token)
            if not move or not board.is_legal(move):
                raise RuntimeError(f'illegal sample move row {row}: {token}')
            attack = board.turn == attacker
            board.push(move)
            if attack and not board.is_check():
                raise RuntimeError(f'non-checking attack row {row}')
        if board.turn == attacker or not board.is_check():
            raise RuntimeError(f'sample did not reach a checked defender row {row}')
        is_mated = not list(board.legal_moves)
        if is_mated != (b[3] == 'ordinary'):
            raise RuntimeError(f'wrong terminal kind row {row}')
        counts[b[3] + '_terminal'] += 1
    print(f'positions={len(rows)} ' + ' '.join(f'{key}={value}' for key, value in sorted(counts.items())))


if __name__ == '__main__':
    main()
