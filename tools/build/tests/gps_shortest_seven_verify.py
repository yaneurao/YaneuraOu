"""Verify each move of a shortest mate line of at most seven plies with cshogi."""

import argparse
from collections import Counter
from pathlib import Path

import cshogi

try:
    from .gps_shortest_five_verify import legal_move, mate_in_one, mate_in_three
except ImportError:
    from gps_shortest_five_verify import legal_move, mate_in_one, mate_in_three


def mate_in_five(board):
    if mate_in_three(board):
        return True
    for check in list(board.legal_moves):
        board.push(check)
        if not board.is_check():
            board.pop()
            continue
        all_mated = True
        for escape in list(board.legal_moves):
            board.push(escape)
            forced = mate_in_three(board)
            board.pop()
            if not forced:
                all_mated = False
                break
        board.pop()
        if all_mated:
            return True
    return False


def verify(sfen, tokens):
    board = cshogi.Board(sfen)
    if not board.is_ok() or not tokens or len(tokens) % 2 == 0 or len(tokens) > 7:
        return "invalid"
    # Every attack must be shortest at that position, and every legal defense
    # must lead to mate within the length of the displayed continuation.
    for index in range(0, len(tokens), 2):
        remaining = len(tokens) - index
        shorter = {3: mate_in_one, 5: mate_in_three, 7: mate_in_five}.get(remaining)
        if shorter and shorter(board):
            return "shorter-exists"
        check = legal_move(board, tokens[index])
        if check is None:
            return "invalid"
        board.push(check)
        if not board.is_check():
            return "invalid"
        escapes = list(board.legal_moves)
        if remaining == 1:
            return "exact" if not escapes else "invalid"
        if not escapes:
            return "invalid"
        verify_reply = {3: mate_in_one, 5: mate_in_three, 7: mate_in_five}[remaining]
        for escape in escapes:
            board.push(escape)
            forced = verify_reply(board)
            board.pop()
            if not forced:
                return "defense-not-proven"
        played = legal_move(board, tokens[index + 1])
        if played is None:
            return "invalid"
        board.push(played)
    return "invalid"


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
        if result in ("none", "nomate"):
            counts[result] += 1
            continue
        tokens = result.split()
        status = verify(sfen, tokens)
        counts[f"{status}-{len(tokens)}"] += 1
        if status != "exact":
            print(f"line {index + 1}: {status}: {sfen} :: {result}", flush=True)
    print(" ".join(f"{key}={value}" for key, value in sorted(counts.items())), flush=True)
    if any(key.startswith(("invalid-", "defense-not-proven-", "shorter-exists-")) or key == "nomate" for key in counts):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
