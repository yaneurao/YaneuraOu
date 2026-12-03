#!/usr/bin/env python3
"""Cross-check independent checking-piece effects on deterministic legal playouts."""
import argparse
import random

import cshogi
from gps_meaningful_root_lower_verify import MeaningfulLower


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=20261203)
    parser.add_argument('--games', type=int, default=100)
    parser.add_argument('--plies', type=int, default=100)
    args = parser.parse_args()
    if args.games <= 0 or args.plies <= 0:
        parser.error('games and plies must be positive')
    # Capturing this checker is meaningful even though removing it without
    # moving the defender would reveal a slider behind it.
    fixtures = (
        ('l+B5+RS/2p3grl/5gpk1/p2s1n1pn/1p1pp2N1/P3P3L/1PGP5/5GS2/L1BK5 b SN7P 113', '1a2b+', '2b'),
        ('l2g2k1l/1+B4g2/3p1psP1/p1PNG1p1p/1B7/2+p1PPP2/1+r1LKS1RP/4G4/5+n1NL w N3P2s3p 124', '7f6g', '6g'),
        ('lr6l/2k2g3/2ns1P2n/p1p1s2G1/1p2p1+B2/PPnP2P2/SK2P3P/1G1+r5/LN6L w BG6Psp 118', '8e8f', '8f'),
    )
    for sfen, attack, expected in fixtures:
        checker = MeaningfulLower(sfen, 1)
        move = checker.board.move_from_usi(attack)
        if not move or not checker.board.is_legal(move):
            raise RuntimeError(f'illegal checking fixture: {attack}')
        checker.enter(move)
        if checker.sole_checker() != cshogi.SQUARE_NAMES.index(expected):
            raise RuntimeError(f'wrong sole checker after {attack}')
    rng = random.Random(args.seed)
    positions = checks = 0
    for _ in range(args.games):
        board = cshogi.Board()
        for _ in range(args.plies):
            verifier = MeaningfulLower(board.sfen(), 1)
            verifier.sole_checker()  # Also checks against cshogi's is_check().
            positions += 1
            checks += bool(board.is_check())
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
    print(f'positions={positions} checked={checks} seed={args.seed}')


if __name__ == '__main__':
    main()
