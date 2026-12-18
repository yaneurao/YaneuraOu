#!/usr/bin/env python3
"""Compare direct front-square board checks with the original OSL generator."""

import argparse
from itertools import zip_longest

import shogi


def rows(path, columns):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != columns or fields[1] not in ("0", "1"):
                raise ValueError(f"{path}: invalid row {line!r}")
            yield fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sfens")
    parser.add_argument("reference")
    parser.add_argument("actual")
    args = parser.parse_args()
    compared = unsupported = errors = 0
    with open(args.sfens, encoding="utf-8") as positions:
        for i, (sfen, ref, actual) in enumerate(zip_longest(
                positions, rows(args.reference, 4), rows(args.actual, 3))):
            if sfen is None or ref is None or actual is None:
                raise ValueError("different numbers of rows")
            if ref[0] != str(i) or actual[0] != str(i):
                raise ValueError(f"invalid row index at line {i + 1}")
            if actual[1] == "0":
                unsupported += 1
                continue
            if ref[1] != "1":
                print(f"{i}: reference unsupported, candidate supported")
                errors += 1
                continue
            board = shogi.Board(sfen.strip())
            king = board.king_squares[1 - board.turn]
            if king is None:
                raise ValueError(f"{i}: missing defender king")
            front = king + (9 if board.turn == shogi.BLACK else -9)
            square = shogi.SQUARE_NAMES[front] if 0 <= front < 81 else None
            expected = [m for m in ref[2].split() if "*" not in m and m[2:4] == square]
            compared += 1
            if expected != actual[2].split():
                print(f"{i}: expected {expected}, got {actual[2].split()}")
                errors += 1
    if not compared:
        raise ValueError("no supported positions compared")
    print(f"compared={compared} unsupported={unsupported} mismatches={errors}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
