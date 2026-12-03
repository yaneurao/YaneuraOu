#!/usr/bin/env python3
"""Check that a bounded proof sample is not mistaken for a best defense."""
import argparse
import subprocess

import cshogi
from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    args = parser.parse_args()
    sfen = ('+R4g2l/6s2/p1+P1pp3/2RP2k2/PN1SP3p/B4SnpP/'
            '3+p+pP1PK/9/L+p3L1NL w 2GSN2Pbgp 158')
    output = subprocess.run([args.engine, '--gps-restricted-root-bound', '5', '100000', 'sample'],
                            input=sfen + '\n', text=True, capture_output=True, check=True).stdout.strip().split('\t')
    if len(output) != 5 or output[0] != 'established' or output[1] != '1e1f' or output[3] != 'ordinary':
        raise RuntimeError(f'unexpected proof sample: {output}')
    moves = output[4].split()
    if len(moves) != 5 or moves[0] != output[1]:
        raise RuntimeError(f'unexpected sample length: {moves}')
    board = cshogi.Board(sfen)
    attacker = board.turn
    for token in moves:
        move = board.move_from_usi(token)
        if not move or not board.is_legal(move):
            raise RuntimeError(f'illegal sample move: {token}')
        attacking = board.turn == attacker
        board.push(move)
        if attacking and not board.is_check():
            raise RuntimeError('sample attack is not check')
    if not board.is_check() or list(board.legal_moves):
        raise RuntimeError('ordinary sample does not end in mate')
    verifier = HistoryVerifier(sfen, moves[:1], 200000, prune_longer_attacks=True)
    verifier.attacker = attacker
    if verifier.search(6) != 6:
        raise RuntimeError('fixed first move did not require 7 ordinary plies')
    print('legal 5-ply proof sample is shorter than the 7-ply ordinary best-defense witness')


if __name__ == '__main__':
    main()
