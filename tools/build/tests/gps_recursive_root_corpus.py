#!/usr/bin/env python3
"""Check study-proven first moves against ordinary legal defenses with cshogi."""

import argparse
from collections import Counter
import subprocess
from pathlib import Path

import cshogi

from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('engine', help='MATE_ENGINE_INSTANCE_SMOKE executable')
    parser.add_argument('positions', type=Path, help='SFEN problem sample')
    parser.add_argument('--count', type=int, default=400)
    parser.add_argument('--node-limit', type=int, default=200000)
    parser.add_argument('--remaining-plies', type=int, default=8)
    parser.add_argument('--study-depth', type=int, default=1)
    parser.add_argument('--study-nodes', type=int, default=20000)
    parser.add_argument('--interpositions', choices=('none', 'zero', 'bounded', 'recursive'), default='none')
    parser.add_argument('--compare-interpositions', choices=('none', 'zero', 'bounded', 'recursive'))
    args = parser.parse_args()
    if (args.count <= 0 or args.node_limit <= 0 or args.remaining_plies < 0
            or not 1 <= args.study_depth <= 17 or args.study_nodes <= 0):
        parser.error('invalid count, node limit or study depth')
    positions = args.positions.read_text(encoding='utf-8').splitlines()[:args.count]
    def check_mode(name):
        mode = ('none', 'zero', 'bounded', 'recursive').index(name)
        result = subprocess.run([args.engine, '--gps-root-corpus', str(args.study_depth), str(args.study_nodes), str(mode)],
                                input='\n'.join(positions) + '\n',
                                text=True, capture_output=True, check=True, timeout=120)
        lines = result.stdout.splitlines()
        if len(lines) != len(positions):
            raise RuntimeError('unexpected number of corpus results')
        proven = verified = unconfirmed = limits = 0
        records = []
        for number, (position, output) in enumerate(zip(positions, lines), 1):
            parts = position.split('\t', 1)
            sfen = parts[0]
            history = parts[1].split() if len(parts) == 2 else []
            fields = output.split('\t')
            if len(fields) != 3 or fields[0] not in ('mate', 'unknown', 'limit'):
                raise RuntimeError(f'bad result on row {number}: {output}')
            records.append(fields)
            if fields[0] in ('unknown', 'limit'):
                if fields[1] != '-':
                    raise RuntimeError(f'unproven first move on row {number}')
                limits += fields[0] == 'limit'
                continue
            proven += 1
            board = cshogi.Board(sfen)
            for token in history:
                prior = board.move_from_usi(token)
                if not prior or not board.is_legal(prior):
                    raise RuntimeError(f'illegal history on row {number}: {token}')
                board.push(prior)
            attacker = board.turn
            move = board.move_from_usi(fields[1])
            if not move or not board.is_legal(move):
                raise RuntimeError(f'illegal proven first move on row {number}: {fields[1]}')
            board.push(move)
            if not board.is_check():
                raise RuntimeError(f'proven first move is not check on row {number}')
            verifier = HistoryVerifier(sfen, history + [fields[1]], args.node_limit, prune_longer_attacks=True)
            verifier.attacker = attacker
            length = verifier.search(args.remaining_plies)
            if isinstance(length, int):
                verified += 1
            else:
                unconfirmed += 1
                print(f'unconfirmed mode={name} row={number} move={fields[1]} nodes={verifier.nodes}')
        print(f'mode={name} positions={len(positions)} proven={proven} verified={verified} '
              f'unconfirmed={unconfirmed} limits={limits}')
        return records

    primary = check_mode(args.interpositions)
    if args.compare_interpositions:
        comparison = check_mode(args.compare_interpositions)
        pairs = Counter((a[0], b[0]) for a, b in zip(primary, comparison))
        changed = sum(a[0] == b[0] == 'mate' and a[1] != b[1] for a, b in zip(primary, comparison))
        print(f'status_pairs={dict(pairs)} changed_first_moves={changed}')


if __name__ == '__main__':
    main()
