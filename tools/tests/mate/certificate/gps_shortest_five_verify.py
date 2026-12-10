"""Independently verify shortest mate lines of at most five plies with cshogi."""

import argparse
from collections import Counter
from pathlib import Path

import cshogi


def legal_move(board, token):
    return next((move for move in board.legal_moves if cshogi.move_to_usi(move) == token), None)


def mate_in_one(board):
    # The fast helper can miss mates, so fall back to complete legal-move enumeration.
    fast = board.mate_move_in_1ply()
    moves = [fast] if fast and board.is_legal(fast) else []
    moves.extend(move for move in board.legal_moves if move != fast)
    for move in moves:
        board.push(move)
        mate = board.is_check() and not list(board.legal_moves)
        board.pop()
        if mate:
            return True
    return False


def mate_in_three(board):
    if mate_in_one(board):
        return True
    for check in list(board.legal_moves):
        board.push(check)
        if not board.is_check():
            board.pop()
            continue
        escapes = list(board.legal_moves)
        all_mated = True
        for escape in escapes:
            board.push(escape)
            result = mate_in_one(board)
            board.pop()
            if not result:
                all_mated = False
                break
        board.pop()
        if all_mated:
            return True
    return False


def verify_forced_line(sfen, tokens):
    board = cshogi.Board(sfen)
    if not board.is_ok() or not tokens or len(tokens) % 2 == 0 or len(tokens) > 5:
        return "invalid"
    # Confirm the emitted line reaches mate and the attacker checks on every move.
    for index, token in enumerate(tokens):
        move = legal_move(board, token)
        if move is None:
            return "invalid"
        board.push(move)
        if index % 2 == 0 and not board.is_check():
            return "invalid"
    if not board.is_check() or list(board.legal_moves):
        return "invalid"

    # Confirm the first check mates within the stated line length against every defense.
    board = cshogi.Board(sfen)
    board.push(legal_move(board, tokens[0]))
    for defense in list(board.legal_moves):
        board.push(defense)
        forced = mate_in_one(board) if len(tokens) == 3 else mate_in_three(board)
        board.pop()
        if not forced:
            return "defense-not-proven"

    # The line is shortest only if no shorter forced mate exists from the root.
    root = cshogi.Board(sfen)
    if len(tokens) >= 3 and mate_in_one(root):
        return "shorter-exists"
    if len(tokens) == 5 and mate_in_three(root):
        return "shorter-exists"
    return "exact"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    positions = args.corpus.read_text(encoding="utf-8").splitlines()
    rows = args.results.read_text(encoding="utf-8").splitlines()
    if not positions or len(positions) != len(rows):
        raise ValueError("corpus and results must have the same nonzero number of lines")
    counts = Counter()
    for index, (sfen, row) in enumerate(zip(positions, rows)):
        fields = row.split("\t")
        if len(fields) != 4 or fields[0] != str(index) or fields[2] != "1":
            raise ValueError(f"line {index + 1}: invalid result format or unrestored position")
        result = fields[3].strip()
        if result == "none":
            counts["unknown"] += 1
            continue
        if result == "nomate":
            counts["nomate"] += 1
            continue
        tokens = result.split()
        status = verify_forced_line(sfen, tokens)
        counts[f"{status}-{len(tokens)}"] += 1
        if status != "exact":
            print(f"line {index + 1}: {status}: {sfen} :: {result}", flush=True)
    print(" ".join(f"{key}={value}" for key, value in sorted(counts.items())), flush=True)
    if any(key.startswith(("invalid-", "defense-not-proven-", "shorter-exists-")) or key == "nomate" for key in counts):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
