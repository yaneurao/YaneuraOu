"""Compare classifications of the same legal evasions with cshogi's OSL adapter."""

from collections import Counter
from pathlib import Path
import subprocess
import sys


def main(path, gps, reference):
    positions = Path(path).read_text(encoding="utf-8").splitlines()
    if not positions or any(not line.strip() for line in positions):
        raise ValueError("expected nonempty SFEN lines")
    result = subprocess.run([gps, "escape-phases"], input="\n".join(positions) + "\n",
                            text=True, capture_output=True, check=True, timeout=120)
    rows = result.stdout.splitlines()
    if len(rows) != len(positions):
        raise ValueError("unexpected GPS result count")
    moves = [row.split() for row in rows]
    data = "".join(position + "\t" + " ".join(token.rsplit(":", 1)[0] for token in row) + "\n"
                   for position, row in zip(positions, moves))
    result = subprocess.run([reference, "escape-phases"], input=data, text=True,
                            capture_output=True, check=True, timeout=120)
    reference_rows = [line.split() for line in result.stdout.splitlines()]
    if len(reference_rows) != len(positions):
        raise ValueError("unexpected reference result count")
    counts = Counter()
    mismatches = []
    for index, (actual, expected) in enumerate(zip(moves, reference_rows)):
        if actual != expected or any(token.endswith(":-1") for token in actual):
            mismatches.append(index + 1)
        counts.update(token.rsplit(":", 1)[1].split(",", 1)[0] for token in actual)
    if mismatches:
        print("mismatching lines:", *mismatches)
    print(f"positions={len(positions)} moves={sum(counts.values())} phases={dict(sorted(counts.items()))} "
          f"conflicts={len(mismatches)}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: python gps_osl_escape_phase_compare.py POSITIONS.sfen GPS_REFERENCE CSHOGI_REFERENCE")
    main(*sys.argv[1:])
