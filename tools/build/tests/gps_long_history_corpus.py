"""Select positions with a legal 20-ply reversible history for mate experiments."""

import argparse
from collections import Counter
from pathlib import Path
import random

import cshogi


def position_identity(board):
    return board.sfen().rsplit(" ", 1)[0]


def find_history(sfen, rng, attempts):
    for _ in range(attempts):
        board = cshogi.Board(sfen)
        if not board.is_ok():
            raise ValueError("invalid position")
        initial = position_identity(board)
        counts = Counter([initial])
        forward = []
        for _ in range(10):
            choices = sorted((cshogi.move_to_usi(move), move) for move in board.legal_moves
                             if len(cshogi.move_to_usi(move)) == 4
                             and "*" not in cshogi.move_to_usi(move)
                             and board.piece(cshogi.move_to(move)) == cshogi.NONE)
            if not choices:
                break
            token, move = rng.choice(choices)
            board.push(move)
            forward.append(token)
            state = position_identity(board)
            counts[state] += 1
            if counts[state] > 1:
                break
        if len(forward) != 10 or counts[position_identity(board)] > 1:
            continue
        # 手番を保つため、最後の2手組から各組を元の順に戻す。
        reverse = [forward[index + offset][2:] + forward[index + offset][:2]
                   for index in reversed(range(0, 10, 2)) for offset in (0, 1)]
        valid = True
        for token in reverse:
            move = next((move for move in board.legal_moves if cshogi.move_to_usi(move) == token), None)
            if move is None:
                valid = False
                break
            board.push(move)
            state = position_identity(board)
            counts[state] += 1
            if counts[state] >= 4:
                valid = False
                break
        if valid and position_identity(board) == initial:
            return forward + reverse
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output_prefix", type=Path)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--attempts", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    if args.limit < 1 or args.attempts < 1:
        parser.error("limit and attempts must be positive")
    outputs = [Path(str(args.output_prefix) + extension) for extension in (".sfen", ".tsv", ".indices")]
    if any(path.exists() for path in outputs):
        parser.error("an output already exists")
    rng = random.Random(args.seed)
    selected = []
    for index, sfen in enumerate(args.corpus.read_text(encoding="utf-8").splitlines(), 1):
        history = find_history(sfen, rng, args.attempts)
        if history is not None:
            selected.append((index, sfen, history))
            if len(selected) == args.limit:
                break
    if not selected:
        raise ValueError("no reversible positions found")
    outputs[0].write_text("".join(sfen + "\n" for _, sfen, _ in selected), encoding="utf-8")
    outputs[1].write_text("".join(sfen + "\t" + " ".join(history) + "\n" for _, sfen, history in selected), encoding="utf-8")
    outputs[2].write_text("".join(str(index) + "\n" for index, _, _ in selected), encoding="utf-8")
    print(f"selected={len(selected)}")


if __name__ == "__main__":
    main()
