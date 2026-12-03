#!/usr/bin/env python3
"""Check restricted bounds and separate ordinary witnesses with cshogi."""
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
    parser.add_argument('--bound', type=int, default=5)
    parser.add_argument('--witness-depth', type=int, default=9)
    parser.add_argument('--nodes', type=int, default=200000)
    parser.add_argument('--verify-nodes', type=int, default=200000)
    parser.add_argument('--compare-sample', action='store_true')
    args = parser.parse_args()
    if (args.count <= 0 or args.nodes <= 0 or args.verify_nodes <= 0 or args.bound < 3
            or args.bound % 2 != 1 or args.witness_depth < 1):
        parser.error('invalid count, depth or node limit')
    rows = args.positions.read_text().splitlines()[:args.count]
    output = subprocess.run([args.engine, '--gps-restricted-root-witness', str(args.bound),
                             str(args.witness_depth), str(args.nodes)], input='\n'.join(rows) + '\n',
                            capture_output=True, text=True, check=True, timeout=120).stdout.splitlines()
    if len(rows) != len(output):
        raise RuntimeError('unexpected output count')
    samples = None
    if args.compare_sample:
        samples = subprocess.run([args.engine, '--gps-restricted-root-witness', str(args.bound),
                                  str(args.witness_depth), str(args.nodes), 'sample'],
                                 input='\n'.join(rows) + '\n', capture_output=True, text=True,
                                 check=True, timeout=120).stdout.splitlines()
        if len(samples) != len(rows):
            raise RuntimeError('unexpected sample count')
    counts = Counter()
    for row, (sfen, text) in enumerate(zip(rows, output), 1):
        fields = text.split('\t')
        if len(fields) != 4 or fields[0] not in ('complete', 'incomplete', 'unknown') or int(fields[3]) > args.nodes:
            raise RuntimeError(f'invalid row {row}: {text}')
        status, first, line, _ = fields
        counts[status] += 1
        if samples is not None:
            extra = samples[row - 1].split('\t')
            if extra[:4] != fields or len(extra) != (4 if status == 'unknown' else 6):
                raise RuntimeError(f'sampling changed result row {row}: {text} / {samples[row - 1]}')
            if status != 'unknown':
                kind, path = extra[4], extra[5].split()
                if kind not in ('ordinary', 'recursive') or not path or path[0] != first or len(path) > args.bound:
                    raise RuntimeError(f'invalid proof sample row {row}')
                sample_board = cshogi.Board(sfen)
                sample_attacker = sample_board.turn
                for token in path:
                    move = sample_board.move_from_usi(token)
                    if not move or not sample_board.is_legal(move):
                        raise RuntimeError(f'illegal proof sample row {row}: {token}')
                    attack = sample_board.turn == sample_attacker
                    sample_board.push(move)
                    if attack and not sample_board.is_check():
                        raise RuntimeError(f'non-checking proof sample row {row}')
                if (sample_board.turn == sample_attacker or not sample_board.is_check()
                        or (not list(sample_board.legal_moves)) != (kind == 'ordinary')):
                    raise RuntimeError(f'invalid proof sample terminal row {row}')
                counts['proof_sample_checked'] += 1
        if status == 'unknown':
            if first != '-' or line != '-':
                raise RuntimeError(f'unproven output row {row}')
            continue
        lower = MeaningfulLower(sfen, args.verify_nodes).attack(args.bound - 2)
        counts['lower_verified' if lower is True else 'lower_unconfirmed'] += 1
        board = cshogi.Board(sfen)
        attacker = board.turn
        move = board.move_from_usi(first)
        if not move or not board.is_legal(move):
            raise RuntimeError(f'illegal first move row {row}')
        if status == 'incomplete':
            if line != '-':
                raise RuntimeError(f'partial witness row {row}')
            continue
        moves = line.split()
        if not moves or moves[0] != first:
            raise RuntimeError(f'wrong first move row {row}')
        for token in moves:
            move = board.move_from_usi(token)
            if not move or not board.is_legal(move):
                raise RuntimeError(f'illegal move row {row}: {token}')
            attacking = board.turn == attacker
            board.push(move)
            if attacking and not board.is_check():
                raise RuntimeError(f'non-checking attack row {row}')
        if not board.is_check() or list(board.legal_moves):
            raise RuntimeError(f'line is not mate row {row}')
        if len(moves) > args.bound:
            counts['ordinary_longer_than_bound'] += 1
        verifier = HistoryVerifier(sfen, [first], args.verify_nodes, prune_longer_attacks=True)
        verifier.attacker = attacker
        length = verifier.search(args.witness_depth - 1)
        if isinstance(length, int):
            if length + 1 != len(moves):
                raise RuntimeError(f'wrong fixed-first-move length row {row}')
            counts['ordinary_witness_verified'] += 1
        elif length is UNKNOWN:
            counts['ordinary_witness_unconfirmed'] += 1
        else:
            raise RuntimeError(f'fixed first move not proven row {row}')
    print(f'positions={len(rows)} ' + ' '.join(f'{key}={value}' for key, value in sorted(counts.items())))


if __name__ == '__main__':
    main()
