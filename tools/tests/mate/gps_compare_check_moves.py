#!/usr/bin/env python3
"""Compare OSL Dfpn check order with the generated-segment corpus mode."""

import argparse
from itertools import zip_longest


def rows(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 4 or fields[1] not in ("0", "1"):
                raise ValueError(f"{path}: invalid row {line!r}")
            yield fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("actual")
    parser.add_argument("--canonical", action="store_true", help="compare checks and direct-canonical-checks outputs")
    args = parser.parse_args()
    compared = unsupported = errors = 0
    for i, (ref, actual) in enumerate(zip_longest(rows(args.reference), rows(args.actual))):
        if ref is None or actual is None:
            raise ValueError("different numbers of rows")
        if ref[0] != str(i) or actual[0] != str(i):
            raise ValueError(f"invalid row index at line {i + 1}")
        if args.canonical:
            if actual[1] == "0":
                unsupported += 1
                continue
            compared += 1
            if ref[2] != "1" or ref[3].split() != actual[2].split() or ref[1] != actual[3]:
                print(f"{i}: canonical mismatch: expected {ref!r}, got {actual!r}")
                errors += 1
            continue
        if ref[1] == "0":
            unsupported += 1
            continue
        compared += 1
        if actual[1] != "1" or actual[2] != "1" or ref[2].split() != actual[3].split():
            print(f"{i}: expected {ref[2]!r}; got {actual[3]!r}; "
                  f"supported={actual[1]} restored={actual[2]}")
            errors += 1
    if not compared:
        raise ValueError("no supported positions compared")
    print(f"compared={compared} unsupported={unsupported} mismatches={errors}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
