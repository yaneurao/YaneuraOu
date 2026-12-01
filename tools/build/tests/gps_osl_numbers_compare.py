"""Compare root piece numbers with the independent cshogi OSL implementation."""

from pathlib import Path
import subprocess
import sys


def main(corpus_path, gps, reference, trace=False):
    positions = Path(corpus_path).read_text(encoding="utf-8").splitlines()
    if not positions or any(not s.strip() for s in positions):
        raise ValueError("corpus must contain nonempty SFEN lines")
    data = "\n".join(positions) + "\n"
    outputs = []
    for executable in (gps, reference):
        result = subprocess.run([executable, "numbertrace" if trace else "numbers"], input=data, text=True,
                                capture_output=True, check=True, timeout=120)
        rows = result.stdout.splitlines()
        if len(rows) != len(positions):
            raise ValueError("unexpected number of result lines")
        if trace:
            for i, (position, row) in enumerate(zip(positions, rows)):
                if row == "unsupported":
                    continue
                if "\t" not in position:
                    raise ValueError(f"missing trace separator on line {i + 1}")
                parts = row.split("|")
                moves = len(position.split("\t", 1)[1].split())
                if (len(parts) != 2 * moves + 2 or parts[-1] != "1"
                        or any(parts[j].split() != parts[-2 - j].split() for j in range(moves + 1))):
                    raise ValueError(f"invalid or unrestored trace on line {i + 1}")
        outputs.append(rows)
    mismatches = [i + 1 for i, (a, b) in enumerate(zip(*outputs)) if a.split() != b.split()]
    if mismatches:
        print("mismatching lines:", *mismatches)
    unsupported = sum(row == "unsupported" for row in outputs[0])
    print(f"positions={len(positions)} unsupported={unsupported} conflicts={len(mismatches)}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5) or (len(sys.argv) == 5 and sys.argv[4] != "--trace"):
        raise SystemExit("usage: python gps_osl_numbers_compare.py POSITIONS GPS_REFERENCE CSHOGI_REFERENCE [--trace]")
    main(*sys.argv[1:4], trace=len(sys.argv) == 5)
