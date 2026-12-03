#!/usr/bin/env python3
"""Independently check both components of restricted root mate bounds."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess

import cshogi
from gps_meaningful_root_lower_verify import MeaningfulLower
from gps_verify_history_mate import HistoryVerifier, UNKNOWN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('positions', type=Path)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--depth', type=int, default=5)
    parser.add_argument('--nodes', type=int, default=100000)
    parser.add_argument('--verify-nodes', type=int, default=200000)
    args = parser.parse_args()
    if args.count <= 0 or args.nodes <= 0 or args.verify_nodes <= 0 or args.depth < 3 or args.depth % 2 != 1:
        parser.error('invalid count, depth or node limit')
    rows = args.positions.read_text().splitlines()[:args.count]
    output = subprocess.run([args.engine, '--gps-restricted-root-bound', str(args.depth), str(args.nodes)],
                            input='\n'.join(rows) + '\n', capture_output=True, text=True,
                            check=True, timeout=120).stdout.splitlines()
    if len(rows) != len(output):
        raise RuntimeError('unexpected output count')
    counts = Counter()
    for row, (sfen, result) in enumerate(zip(rows, output), 1):
        fields = result.split('\t')
        if len(fields) != 3 or fields[0] not in ('established', 'unknown') or int(fields[2]) > args.nodes:
            raise RuntimeError(f'invalid output row {row}: {result}')
        status, first, _ = fields
        counts[status] += 1
        if status == 'unknown':
            if first != '-':
                raise RuntimeError(f'unproven first move row {row}')
            continue
        board = cshogi.Board(sfen)
        move = board.move_from_usi(first)
        if not move or not board.is_legal(move):
            raise RuntimeError(f'illegal first move row {row}')
        attacker = board.turn
        board.push(move)
        if not board.is_check():
            raise RuntimeError(f'first move is not check row {row}')
        lower = MeaningfulLower(sfen, args.verify_nodes).attack(args.depth - 2)
        if lower is True:
            counts['lower_verified'] += 1
        else:
            counts['lower_unconfirmed'] += 1
        upper = HistoryVerifier(sfen, [first], args.verify_nodes, prune_longer_attacks=True)
        upper.attacker = attacker
        length = upper.search(args.depth - 1)
        if isinstance(length, int):
            counts['ordinary_upper_verified'] += 1
        elif length is UNKNOWN:
            counts['ordinary_upper_unconfirmed'] += 1
        elif length is None:
            # A restricted zero-terminal bound may omit interpositions.
            counts['ordinary_upper_too_short'] += 1
        else:
            raise RuntimeError(f'unexpected upper verification result row {row}')
    print(f'positions={len(rows)} ' + ' '.join(f'{k}={v}' for k, v in sorted(counts.items())))


if __name__ == '__main__':
    main()
