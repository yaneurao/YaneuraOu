"""Select positions with a legal reversible four-ply history for GPS experiments."""

import argparse
from pathlib import Path

import cshogi


def legal_moves(board):
    return sorted((cshogi.move_to_usi(move), move) for move in board.legal_moves)


def reversible(token):
    return len(token) == 4 and "*" not in token


def find_cycle(sfen, checking=False):
    board = cshogi.Board(sfen)
    if not board.is_ok():
        raise ValueError("invalid position")
    original = board.sfen().rsplit(" ", 1)[0]
    for first_text, first in legal_moves(board):
        if not reversible(first_text):
            continue
        board.push(first)
        if checking and not board.is_check():
            board.pop()
            continue
        for second_text, second in legal_moves(board):
            if not reversible(second_text):
                continue
            board.push(second)
            third_text = first_text[2:] + first_text[:2]
            fourth_text = second_text[2:] + second_text[:2]
            third = next((move for text, move in legal_moves(board) if text == third_text), None)
            if third is not None:
                board.push(third)
                fourth = (next((move for text, move in legal_moves(board) if text == fourth_text), None)
                          if not checking or board.is_check() else None)
                if fourth is not None:
                    board.push(fourth)
                    matches = board.sfen().rsplit(" ", 1)[0] == original
                    board.pop()
                    if matches:
                        board.pop()
                        board.pop()
                        board.pop()
                        return [first_text, second_text, third_text, fourth_text]
                board.pop()
            board.pop()
        board.pop()
    return None


def checking_history_input(sfen, cycle):
    board = cshogi.Board(sfen)
    board.push_usi(cycle[0])
    first_state = board.sfen()
    tail = cycle[1:]
    return first_state, (tail + cycle[:1]) * 2 + tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output_prefix", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--checking-history", action="store_true",
                        help="generate 11-ply histories where the next check repeats for the fourth time")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("limit must be positive")
    outputs = [Path(str(args.output_prefix) + extension) for extension in (".sfen", ".tsv", ".indices")]
    if any(path.exists() for path in outputs):
        parser.error("an output already exists")
    selected = []
    for index, sfen in enumerate(args.corpus.read_text(encoding="utf-8").splitlines(), 1):
        cycle = find_cycle(sfen, checking=args.checking_history)
        if cycle is not None:
            selected.append((index, sfen, cycle))
            if len(selected) == args.limit:
                break
    if not selected:
        raise ValueError("no reversible positions found")
    outputs[0].write_text("".join(sfen + "\n" for _, sfen, _ in selected), encoding="utf-8")
    inputs = [checking_history_input(sfen, cycle) if args.checking_history else (sfen, cycle)
              for _, sfen, cycle in selected]
    outputs[1].write_text("".join(sfen + "\t" + " ".join(history) + "\n" for sfen, history in inputs), encoding="utf-8")
    outputs[2].write_text("".join(str(index) + "\n" for index, _, _ in selected), encoding="utf-8")
    print(f"selected={len(selected)}")


if __name__ == "__main__":
    main()
