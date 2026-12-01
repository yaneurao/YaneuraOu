"""Compare supported checking-move generation phases with cshogi's OSL port."""

from collections import Counter
from pathlib import Path
import subprocess
import sys


def main(corpus_path, gps, reference, mode="drop-phases"):
    positions = Path(corpus_path).read_text(encoding="utf-8").splitlines()
    if not positions or any(not position.strip() for position in positions):
        raise ValueError("corpus must contain nonempty SFEN lines")
    data = "\n".join(positions) + "\n"
    outputs = []
    for executable in (gps, reference):
        result = subprocess.run([executable, mode], input=data, text=True,
                                capture_output=True, check=True, timeout=120)
        rows = [line.split() for line in result.stdout.splitlines()]
        if len(rows) != len(positions):
            raise ValueError("unexpected number of result lines")
        outputs.append(rows)
    failures = []
    excluded = 0
    expected_unavailable = 0
    counts = Counter()
    for i, (actual, expected) in enumerate(zip(*outputs)):
        a = dict(token.rsplit(":", 1) for token in actual)
        b = dict(token.rsplit(":", 1) for token in expected)
        if len(a) != len(actual) or len(b) != len(expected) or a.keys() != b.keys():
            failures.append(i + 1)
            continue
        excluded += sum(phase == "-1" for phase in a.values())
        if mode == "generators":
            expected_unavailable += sum(phase == "-1" and b[move] != "-1" for move, phase in a.items())
        if any(phase != "-1" and b[move] != phase for move, phase in a.items()):
            failures.append(i + 1)
        counts.update(move[0] if mode == "drop-phases" else phase.split(",", 1)[0]
                      for move, phase in a.items() if phase != "-1")
    if failures:
        print("mismatching lines:", *failures)
    print(f"positions={len(positions)} classified={sum(counts.values())} excluded={excluded} "
          f"counts={dict(sorted(counts.items()))} conflicts={len(failures)}")
    if mode == "generators":
        print(f"reference_generator_unavailable={expected_unavailable}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5) or (len(sys.argv) == 5 and sys.argv[4] not in ("--board", "--subphases", "--generators", "--raw-keys")):
        raise SystemExit("usage: python gps_osl_drop_phase_compare.py POSITIONS.sfen GPS_REFERENCE CSHOGI_REFERENCE [--board|--subphases|--generators|--raw-keys]")
    mode = {"--board": "board-phases", "--subphases": "subphases", "--generators": "generators", "--raw-keys": "raw-keys"}.get(sys.argv[4], "drop-phases") if len(sys.argv) == 5 else "drop-phases"
    main(*sys.argv[1:4], mode=mode)
