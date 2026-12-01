"""Compare independently generated GPS and cshogi OSL checking-move order."""

from collections import Counter
from pathlib import Path
import subprocess
import sys


def main(corpus_path, gps, reference, numbered=False, raw_segment=False, generated_segment=False):
    positions = Path(corpus_path).read_text(encoding="utf-8").splitlines()
    if not positions or any(not s.strip() for s in positions):
        raise ValueError("corpus must contain nonempty SFEN lines")
    data = "\n".join(positions) + "\n"

    def run(command):
        result = subprocess.run(command, input=data, text=True, capture_output=True, check=True, timeout=120)
        rows = result.stdout.splitlines()
        if len(rows) != len(positions):
            raise ValueError("unexpected number of result lines")
        return [row.split("\t") for row in rows]

    raw = run([gps, "checks"])
    ordered = run([gps, "generated-segment" if generated_segment else "raw-segment" if raw_segment else "oslsort"])
    raw_segment = raw_segment or generated_segment
    expected = run([reference, "checks-numbered" if numbered or raw_segment else "checks"])
    counts = Counter()
    mismatches = []
    for index, (before, actual, ref) in enumerate(zip(raw, ordered, expected)):
        if (numbered or raw_segment) and ref == ["unsupported", ""]:
            counts["unsupported"] += 1
            continue
        if (len(before) != 4 or len(actual) != 4 or len(ref) != 2
                or before[0] != str(index) or actual[0] != str(index)
                or before[2] != "1" or actual[2] != "1"
                or before[1] not in ("0", "1") or actual[1] not in ("0", "1") or ref[0] not in ("0", "1")):
            raise ValueError(f"invalid result on line {index + 1}")
        before_moves, actual_moves, ref_moves = before[3].split(), actual[3].split(), ref[1].split()
        if raw_segment and actual[1] == "0":
            if before_moves != actual_moves:
                raise ValueError(f"unsupported position changed on line {index + 1}")
            counts["unsupported"] += 1
            continue
        if ((not raw_segment and before[1] != actual[1]) or before[1] != ref[0]
                or sorted(before_moves) != sorted(ref_moves) or sorted(actual_moves) != sorted(ref_moves)):
            mismatches.append(index + 1)
            continue
        counts[(before_moves == ref_moves, actual_moves == ref_moves)] += 1
        if len(ref_moves) >= 2:
            counts[("multiple", actual_moves == ref_moves)] += 1
        if actual_moves != ref_moves:
            first = next(i for i, (actual_move, ref_move) in enumerate(zip(actual_moves, ref_moves))
                         if actual_move != ref_move)
            if ref_moves[first].startswith("P*"):
                counts["reference_pawn_first_difference"] += 1
    if mismatches:
        print("move-set or pawn-candidate differences on lines:", *mismatches)
    print(f"positions={len(positions)} unsupported={counts['unsupported']} set_conflicts={len(mismatches)}")
    print(f"raw_equal={counts[(True, True)] + counts[(True, False)]} "
          f"sorted_equal={counts[(True, True)] + counts[(False, True)]} "
          f"still_different={counts[(True, False)] + counts[(False, False)]}")
    print(f"multiple_moves_equal={counts[('multiple', True)]} "
          f"multiple_moves_different={counts[('multiple', False)]}")
    print(f"reference_pawn_first_difference={counts['reference_pawn_first_difference']}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5) or (len(sys.argv) == 5 and sys.argv[4] not in ("--numbered", "--raw-segment", "--generated-segment")):
        raise SystemExit("usage: python gps_osl_generation_compare.py POSITIONS.sfen GPS_REFERENCE CSHOGI_REFERENCE [--numbered|--raw-segment|--generated-segment]")
    main(*sys.argv[1:4], numbered=sys.argv[4:] == ["--numbered"], raw_segment=sys.argv[4:] == ["--raw-segment"], generated_segment=sys.argv[4:] == ["--generated-segment"])
