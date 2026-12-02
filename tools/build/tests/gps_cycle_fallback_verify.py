"""Verify each newly proved GPS cycle fallback result and its witness."""

import argparse
from pathlib import Path

if __package__:
    from .gps_cycle_verify_certificate import verify_witness_rows
else:
    from gps_cycle_verify_certificate import verify_witness_rows


def verify_fallback(positions, baseline, combined, witnesses, yaneuraou_reference=None):
    if not positions or not (len(positions) == len(baseline) == len(combined) == len(witnesses)):
        raise ValueError("input and output counts differ or are empty")
    newly_proved = 0
    for index, (before_line, after_line, witness_line) in enumerate(zip(baseline, combined, witnesses)):
        before, after, witness = (line.split("\t") for line in (before_line, after_line, witness_line))
        if (len(before) != 4 or len(after) != 4 or len(witness) != 4
                or before[0] != str(index) or after[0] != str(index) or witness[0] != str(index)
                or not before[1].isdigit() or before[1] != after[1]
                or before[2] != "1" or after[2] != "1"):
            raise ValueError(f"invalid result, changed nodes or unrestored position on line {index + 1}")
        old, new = before[3].strip(), after[3].strip()
        if not old or not new:
            raise ValueError(f"empty result on line {index + 1}")
        if old != new and (old != "none" or new != "nomate"):
            raise ValueError(f"unexpected search result change on line {index + 1}")
        changed = old == "none" and new == "nomate"
        if (witness[1] == "nomate") != changed:
            raise ValueError(f"missing or unexpected fallback witness on line {index + 1}")
        newly_proved += changed
    verified, unknown, early, states = verify_witness_rows(witnesses, yaneuraou_reference, positions)
    if verified != newly_proved:
        raise ValueError("verified witness count differs from changed results")
    return newly_proved, unknown, early, states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positions", help="input corpus, one SFEN per line")
    parser.add_argument("baseline", help="partialdagoracle TSV results")
    parser.add_argument("combined", help="partialdagoracleshared TSV results")
    parser.add_argument("witnesses", help="partialdagoraclesharedwitness TSV results")
    parser.add_argument("--yaneuraou-reference", help="GPS corpus reference executable")
    args = parser.parse_args()
    contents = [Path(path).read_text(encoding="utf-8").splitlines()
                for path in (args.positions, args.baseline, args.combined, args.witnesses)]
    changed, unknown, early, states = verify_fallback(*contents, yaneuraou_reference=args.yaneuraou_reference)
    print(f"verified changes={changed} without-witness={unknown} early={early} positions={states}")


if __name__ == "__main__":
    main()
