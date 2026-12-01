"""Compare segment ordering on the same moves with a separate OSL-compatible sorter."""

import subprocess
import sys
from pathlib import Path


def main(corpus_path, gps, reference, escapes=False, raw_sort=False):
    positions = Path(corpus_path).read_text(encoding="utf-8").splitlines()
    if not positions or any(not s.strip() for s in positions):
        raise ValueError("corpus must contain nonempty SFEN lines")
    data = "\n".join(positions) + "\n"

    def run(mode):
        result = subprocess.run([gps, mode], input=data, text=True, capture_output=True, check=True, timeout=120)
        rows = [line.split("\t") for line in result.stdout.splitlines()]
        if len(rows) != len(positions):
            raise ValueError("GPS returned the wrong number of rows")
        for i, row in enumerate(rows):
            if len(row) != 4 or row[0] != str(i) or row[1] not in ("0", "1") or row[2] != "1":
                raise ValueError(f"invalid GPS result on line {i + 1}")
        return rows

    raw = run("escapes" if escapes else "checks")
    ordered = run("raw-sort" if raw_sort else "oslescapes" if escapes else "oslsort")
    ref_input = "".join(sfen + "\t" + row[3] + "\n" for sfen, row in zip(positions, raw))
    command = [reference, "raw-sort"] if raw_sort else [reference]
    result = subprocess.run(command, input=ref_input, text=True, capture_output=True, check=True, timeout=120)
    reference_rows = result.stdout.splitlines()
    if len(reference_rows) != len(positions):
        raise ValueError("reference returned the wrong number of rows")
    failures = []
    moves = unsupported = 0
    for i, (before, actual, expected) in enumerate(zip(raw, ordered, reference_rows)):
        moves += len(before[3].split())
        if raw_sort and (actual[1] == "0" or expected == "unsupported"):
            if actual[1] != "0" or expected != "unsupported" or before[3].split() != actual[3].split():
                failures.append(i + 1)
            else:
                unsupported += 1
            continue
        if (not raw_sort and before[1:3] != actual[1:3]) or actual[3].split() != expected.split():
            failures.append(i + 1)
    if failures:
        print("mismatching lines:", *failures)
    print(f"positions={len(positions)} moves={moves} unsupported={unsupported} conflicts={len(failures)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5) or (len(sys.argv) == 5 and sys.argv[4] not in ("--escapes", "--raw")):
        raise SystemExit("usage: python gps_osl_sort_compare.py POSITIONS.sfen GPS_REFERENCE OSL_SORTER [--escapes|--raw]")
    main(*sys.argv[1:4], escapes=len(sys.argv) == 5 and sys.argv[4] == "--escapes",
         raw_sort=len(sys.argv) == 5 and sys.argv[4] == "--raw")
