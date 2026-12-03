#!/usr/bin/env python3
"""Independently check a full ordinary-mate witness for a fixed first move."""

import argparse
import subprocess

import cshogi

from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('engine', help='MATE_ENGINE_INSTANCE_SMOKE executable')
    args = parser.parse_args()
    sfen = ('l3p1Bnl/8k/p4R1p1/1p+B2Lp1p/2p1P1P2/3P3sP/'
            'PP3PN2/3S1GK2/3G4L b 2G2NPr2s3p 135')
    first = '4c4b+'

    def run(depth):
        result = subprocess.run([args.engine, '--gps-ordinary-witness', str(depth), '100000'],
                                input=sfen + '\t' + first + '\n', text=True,
                                capture_output=True, check=True)
        fields = result.stdout.strip().split('\t')
        if len(fields) != 3:
            raise RuntimeError('bad witness result')
        return fields

    if run(3)[:2] != ['unknown', '-']:
        raise RuntimeError('a different three-ply first move was substituted')
    status, text, _ = run(5)
    moves = text.split()
    if status != 'complete' or len(moves) != 5 or moves[0] != first:
        raise RuntimeError(f'unexpected full witness: {text}')
    board = cshogi.Board(sfen)
    attacker = board.turn
    for token in moves:
        move = board.move_from_usi(token)
        if not move or not board.is_legal(move):
            raise RuntimeError(f'illegal witness move: {token}')
        attacking = board.turn == attacker
        board.push(move)
        if attacking and not board.is_check():
            raise RuntimeError('witness attack is not check')
    if not board.is_check() or list(board.legal_moves):
        raise RuntimeError('witness does not end in ordinary checkmate')
    verifier = HistoryVerifier(sfen, [first], 100000, prune_longer_attacks=True)
    verifier.attacker = attacker
    if verifier.search(4) != 4:
        raise RuntimeError('fixed first move does not have the expected ordinary mate bound')
    combined = subprocess.run([args.engine, '--gps-root-witness-corpus', '3', '5', '100000', 'exclude-zero'],
                              input=sfen + '\t' + first + '\n', text=True,
                              capture_output=True, check=True).stdout.strip().split('\t')
    if len(combined) != 3 or combined[0] != 'complete' or combined[1] != first:
        raise RuntimeError(f'excluded-interposition proof has no full witness: {combined}')
    combined_moves = combined[2].split()
    if combined_moves != moves or '*' not in combined_moves[1]:
        raise RuntimeError(f'ordinary witness lost the interposition: {combined_moves}')
    print(f'fixed first move has a legal five-ply witness; all defenses independently verified: {text.strip()}')


if __name__ == '__main__':
    main()
