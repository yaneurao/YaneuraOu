#!/usr/bin/env python3
"""Independently check ordinary witnesses returned after recursive root proofs."""

import argparse
from collections import Counter
from pathlib import Path
import subprocess

import cshogi
from gps_verify_history_mate import HistoryVerifier, UNKNOWN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('engine')
    parser.add_argument('positions', type=Path)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--study-depth', type=int, default=3)
    parser.add_argument('--witness-depth', type=int, default=9)
    parser.add_argument('--node-limit', type=int, default=20000)
    parser.add_argument('--verify-nodes', type=int, default=200000)
    parser.add_argument('--solver', action='store_true', help='exercise the reusable solver API')
    parser.add_argument('--goal', choices=('any', 'short', 'optimal'), default='any')
    parser.add_argument('--exclude-zero', action='store_true', help='enable the zero-terminal study')
    args = parser.parse_args()
    if args.count <= 0 or args.node_limit <= 0 or args.verify_nodes <= 0:
        parser.error('count and node limits must be positive')
    positions = args.positions.read_text(encoding='utf-8').splitlines()[:args.count]
    if args.solver and args.study_depth != args.witness_depth:
        parser.error('solver uses the same depth for the proof and the witness')
    if args.solver and args.exclude_zero:
        parser.error('zero-terminal exclusion is only available in the study')
    if not args.solver and args.goal != 'any':
        parser.error('goal selection requires --solver')
    command = ([args.engine, '--gps-recursive-solver-corpus', str(args.study_depth), str(args.node_limit), args.goal]
               if args.solver else [args.engine, '--gps-root-witness-corpus', str(args.study_depth),
                                    str(args.witness_depth), str(args.node_limit)])
    if args.exclude_zero:
        command.append('exclude-zero')
    result = subprocess.run(command,
                            input='\n'.join(positions) + '\n', text=True, capture_output=True,
                            check=True, timeout=120)
    lines = result.stdout.splitlines()
    if len(lines) != len(positions):
        raise RuntimeError('unexpected number of results')
    counts = Counter()
    for row, (position, line) in enumerate(zip(positions, lines), 1):
        parts = position.split('\t', 1)
        sfen = parts[0]
        history = parts[1].split() if len(parts) == 2 else []
        if history and not args.solver:
            raise RuntimeError('histories require --solver')
        fields = line.split('\t')
        if len(fields) != 3 or fields[0] not in ('unknown', 'incomplete', 'complete'):
            raise RuntimeError(f'invalid result row {row}: {line}')
        status, first, text = fields
        counts[status] += 1
        if status == 'unknown':
            if (first, text) != ('-', '-'):
                raise RuntimeError(f'unexpected unproven output row {row}')
            continue
        board = cshogi.Board(sfen)
        for token in history:
            move = board.move_from_usi(token)
            if not move or not board.is_legal(move):
                raise RuntimeError(f'illegal history move row {row}: {token}')
            board.push(move)
        attacker = board.turn
        first_move = board.move_from_usi(first)
        if not first_move or not board.is_legal(first_move):
            raise RuntimeError(f'illegal first move row {row}')
        if status == 'incomplete':
            if text != '-':
                raise RuntimeError(f'partial witness row {row}')
            continue
        moves = text.split()
        if not moves or moves[0] != first:
            raise RuntimeError(f'different first move row {row}')
        for token in moves:
            move = board.move_from_usi(token)
            if not move or not board.is_legal(move):
                raise RuntimeError(f'illegal move row {row}: {token}')
            attacking = board.turn == attacker
            board.push(move)
            if attacking and not board.is_check():
                raise RuntimeError(f'non-checking attack row {row}')
        if not board.is_check() or list(board.legal_moves):
            raise RuntimeError(f'witness is not mate row {row}')
        verifier = HistoryVerifier(sfen, history + [first], args.verify_nodes, prune_longer_attacks=True)
        verifier.attacker = attacker
        outcome = verifier.search(args.witness_depth - 1)
        if isinstance(outcome, int):
            if len(moves) != outcome + 1:
                raise RuntimeError(f'witness length does not match optimal play for fixed first move row {row}')
            counts['independently_verified'] += 1
        elif outcome is UNKNOWN:
            counts['verification_unconfirmed'] += 1
        else:
            raise RuntimeError(f'fixed first move is not mate within witness bound row {row}')
        if args.goal == 'optimal':
            exact = HistoryVerifier(sfen, history, args.verify_nodes, prune_longer_attacks=True).verify(moves)
            if exact == 'exact':
                counts['globally_optimal_verified'] += 1
            elif exact == 'unresolved':
                counts['optimal_verification_unconfirmed'] += 1
            else:
                raise RuntimeError(f'global optimality not verified row {row}: {exact}')
    print(f'positions={len(positions)} ' + ' '.join(f'{key}={value}' for key, value in sorted(counts.items())))


if __name__ == '__main__':
    main()
