"""Compare direct GPS solver results with an independent df-pn reference."""

import re
import sys
from collections import Counter
from pathlib import Path


def main(corpus_path, engine_path, reference_path):
    positions = Path(corpus_path).read_text(encoding="utf-8").splitlines()
    engine = [line.split("\t") for line in Path(engine_path).read_text(encoding="utf-8").splitlines()]
    reference = [line.split() for line in Path(reference_path).read_text(encoding="utf-8").splitlines()]
    if not positions or len(positions) != len(engine) or len(positions) != len(reference):
        raise ValueError("corpus and both result files must have the same nonzero number of lines")
    counts = Counter()
    mismatches = []
    for index, (sfen, actual, expected) in enumerate(zip(positions, engine, reference)):
        if (not sfen.strip() or len(actual) != 4 or actual[0] != str(index)
                or actual[2] != "1" or len(expected) != 2 or expected[0] not in ("0", "1", "2")):
            raise ValueError(f"invalid result on line {index + 1}")
        if int(actual[1]) < 0 or int(expected[1]) < 0:
            raise ValueError(f"negative node count on line {index + 1}")
        result = actual[3].strip()
        if (not result or (result not in ("none", "nomate")
                           and not all(re.fullmatch(r"(?:[1-9][a-i][1-9][a-i]\+?|[PLNSGBR]\*[1-9][a-i])", move)
                                       for move in result.split()))):
            raise ValueError(f"invalid engine result on line {index + 1}")
        actual_kind = "unknown" if result == "none" else "nomate" if result == "nomate" else "mate"
        reference_kind = {"0": "unknown", "1": "mate", "2": "nomate"}[expected[0]]
        counts[(reference_kind, actual_kind)] += 1
        if reference_kind != "unknown" and actual_kind != "unknown" and reference_kind != actual_kind:
            mismatches.append((index + 1, reference_kind, actual_kind, sfen))
    for (reference_kind, actual_kind), count in sorted(counts.items()):
        print(f"reference={reference_kind} gps={actual_kind}: {count}")
    for line, reference_kind, actual_kind, sfen in mismatches:
        print(f"line {line}: reference={reference_kind} gps={actual_kind}: {sfen}")
    print(f"{len(positions)} positions, {len(mismatches)} conflicting confirmed results")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: python gps_mate_reference_compare.py CORPUS GPS_RESULTS REFERENCE_RESULTS")
    main(*sys.argv[1:])
