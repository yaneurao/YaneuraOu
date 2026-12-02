"""Generate positions by random legal play from the standard initial position."""

import argparse
import random

import cshogi


def positive(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", type=positive)
    parser.add_argument("max_plies", type=positive)
    parser.add_argument("interval", type=positive)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    for _ in range(args.games):
        board = cshogi.Board()
        for ply in range(args.max_plies):
            moves = list(board.legal_moves)
            if not moves:
                break
            if ply % args.interval == 0:
                print(board.sfen())
            board.push(rng.choice(moves))


if __name__ == "__main__":
    main()
