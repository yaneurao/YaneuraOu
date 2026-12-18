#!/usr/bin/env python3
"""Compare direct adjacent-square board checks with the original OSL generator."""

import argparse
from itertools import zip_longest

import shogi


DIRECTIONS = ((0, -1), (1, -1), (-1, -1), (1, 0), (-1, 0), (0, 1), (1, 1), (-1, 1))


def rows(path, columns):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != columns:
                raise ValueError(f"{path}: invalid row {line!r}")
            yield fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sfens")
    parser.add_argument("reference")
    parser.add_argument("actual")
    parser.add_argument("--knight", action="store_true", help="compare the two knight stages")
    args = parser.parse_args()
    directions = ((1, -2), (-1, -2)) if args.knight else DIRECTIONS
    compared = unsupported = errors = 0
    with open(args.sfens, encoding="utf-8") as positions:
        for i, (sfen, ref, actual) in enumerate(zip_longest(
                positions, rows(args.reference, 4), rows(args.actual, 1 + 2 * len(directions)))):
            if sfen is None or ref is None or actual is None:
                raise ValueError("different numbers of rows")
            if ref[0] != str(i) or actual[0] != str(i) or ref[1] not in ("0", "1"):
                raise ValueError(f"invalid row at line {i + 1}")
            board = shogi.Board(sfen.strip())
            king = board.king_squares[1 - board.turn]
            for phase, (df, dr) in enumerate(directions):
                supported, moves = actual[1 + phase * 2:3 + phase * 2]
                if supported not in ("0", "1"):
                    raise ValueError(f"{i}: invalid support flag")
                if supported == "0":
                    unsupported += 1
                    continue
                if ref[1] != "1" or king is None:
                    print(f"{i}/{phase}: reference unsupported, candidate supported")
                    errors += 1
                    continue
                king_square = shogi.SQUARE_NAMES[king]
                sign = 1 if board.turn == shogi.BLACK else -1
                file = int(king_square[0]) - sign * df
                rank = ord(king_square[1]) - ord("a") - sign * dr
                square = f"{file}{chr(ord('a') + rank)}" if 1 <= file <= 9 and 0 <= rank < 9 else None
                expected = [m for m in ref[2].split() if "*" not in m and m[2:4] == square]
                compared += 1
                if expected != moves.split():
                    print(f"{i}/{phase}: expected {expected}, got {moves.split()}")
                    errors += 1
    if not compared:
        raise ValueError("no supported stages compared")
    print(f"compared={compared} unsupported={unsupported} mismatches={errors}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
