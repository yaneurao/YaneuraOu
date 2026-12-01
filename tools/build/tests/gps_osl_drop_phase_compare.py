"""Compare checking-drop generation phases with cshogi's OSL port."""

from collections import Counter
from pathlib import Path
import subprocess
import sys


def main(corpus_path, gps, reference):
    positions = Path(corpus_path).read_text(encoding="utf-8").splitlines()
    if not positions or any(not position.strip() for position in positions):
        raise ValueError("corpus must contain nonempty SFEN lines")
    data = "\n".join(positions) + "\n"
    outputs = []
    for executable in (gps, reference):
        result = subprocess.run([executable, "drop-phases"], input=data, text=True,
                                capture_output=True, check=True, timeout=120)
        rows = [line.split() for line in result.stdout.splitlines()]
        if len(rows) != len(positions):
            raise ValueError("unexpected number of result lines")
        outputs.append(rows)
    failures = [i + 1 for i, (a, b) in enumerate(zip(*outputs)) if sorted(a) != sorted(b)]
    if failures:
        print("mismatching lines:", *failures)
    counts = Counter(token.split(":", 1)[0][0] for row in outputs[0] for token in row)
    print(f"positions={len(positions)} drops={sum(counts.values())} types={dict(sorted(counts.items()))} "
          f"conflicts={len(failures)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: python gps_osl_drop_phase_compare.py POSITIONS.sfen GPS_REFERENCE CSHOGI_REFERENCE")
    main(*sys.argv[1:])
