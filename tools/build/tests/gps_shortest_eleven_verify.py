"""Independently verify shortest mate lines of at most eleven plies."""

import argparse
from collections import Counter
from pathlib import Path

import cshogi

try:
    from .gps_shortest_nine_verify import legal_move, mate_in_seven, verify as verify_nine
except ImportError:
    from gps_shortest_nine_verify import legal_move, mate_in_seven, verify as verify_nine


def mate_in_nine(board):
    if mate_in_seven(board):
        return True
    for check in list(board.legal_moves):
        board.push(check)
        if not board.is_check():
            board.pop()
            continue
        all_mated = True
        for escape in list(board.legal_moves):
            board.push(escape)
            forced = mate_in_seven(board)
            board.pop()
            if not forced:
                all_mated = False
                break
        board.pop()
        if all_mated:
            return True
    return False


def verify(sfen, tokens):
    if len(tokens) <= 9:
        return verify_nine(sfen, tokens)
    if len(tokens) != 11:
        return "invalid"
    board = cshogi.Board(sfen)
    if not board.is_ok():
        return "invalid"
    if mate_in_nine(board):
        return "shorter-exists"
    check = legal_move(board, tokens[0])
    if check is None:
        return "invalid"
    board.push(check)
    if not board.is_check():
        return "invalid"
    escapes = list(board.legal_moves)
    if not escapes:
        return "invalid"
    for escape in escapes:
        board.push(escape)
        forced = mate_in_nine(board)
        board.pop()
        if not forced:
            return "defense-not-proven"
    played = legal_move(board, tokens[1])
    if played is None:
        return "invalid"
    board.push(played)
    return verify_nine(board.sfen(), tokens[2:])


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
