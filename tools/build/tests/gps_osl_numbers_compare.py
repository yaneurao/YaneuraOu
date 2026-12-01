"""Compare root piece numbers with the independent cshogi OSL implementation."""

from pathlib import Path
import subprocess
import sys


def main(corpus_path, gps, reference):
    positions = Path(corpus_path).read_text(encoding="utf-8").splitlines()
    if not positions or any(not s.strip() for s in positions):
        raise ValueError("corpus must contain nonempty SFEN lines")
    data = "\n".join(positions) + "\n"
    outputs = []
    for executable in (gps, reference):
        result = subprocess.run([executable, "numbers"], input=data, text=True,
                                capture_output=True, check=True, timeout=120)
        rows = [line.split() for line in result.stdout.splitlines()]
        if len(rows) != len(positions):
            raise ValueError("unexpected number of result lines")
        outputs.append(rows)
    mismatches = [i + 1 for i, (a, b) in enumerate(zip(*outputs)) if a != b]
    if mismatches:
        print("mismatching lines:", *mismatches)
    unsupported = sum(row == ["unsupported"] for row in outputs[0])
    print(f"positions={len(positions)} unsupported={unsupported} conflicts={len(mismatches)}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: python gps_osl_numbers_compare.py POSITIONS.sfen GPS_REFERENCE CSHOGI_REFERENCE")
    main(*sys.argv[1:])
