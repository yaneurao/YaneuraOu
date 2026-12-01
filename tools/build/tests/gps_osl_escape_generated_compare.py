"""Compare independently generated full-width OSL escape order."""

from collections import Counter
from pathlib import Path
import subprocess
import sys


def main(path, gps, reference, mode="escape-generated"):
    positions = Path(path).read_text(encoding="utf-8").splitlines()
    if not positions or any(not line.strip() for line in positions):
        raise ValueError("expected nonempty SFEN lines")
    data = "\n".join(positions) + "\n"
    outputs = []
    for executable in (gps, reference):
        result = subprocess.run([executable, mode], input=data, text=True,
                                capture_output=True, check=True, timeout=120)
        rows = result.stdout.splitlines()
        if len(rows) != len(positions):
            raise ValueError("unexpected result count")
        outputs.append(rows)
    counts = Counter()
    for index, (actual, expected) in enumerate(zip(*outputs)):
        fields = actual.split("\t")
        if len(fields) != 4 or fields[0] != str(index) or fields[1] not in ("0", "1") or fields[2] != "1":
            raise ValueError(f"invalid GPS result on line {index + 1}")
        if fields[1] == "0" or expected == "unsupported":
            counts["unsupported"] += 1
            continue
        a, b = fields[3].split(), expected.split()
        counts["moves"] += len(a)
        if sorted(a) != sorted(b):
            counts["set_conflicts"] += 1
            print(f"move-set difference: line={index + 1}")
        elif a != b:
            counts["order_conflicts"] += 1
        else:
            counts["equal"] += 1
    print(f"positions={len(positions)} moves={counts['moves']} equal={counts['equal']} "
          f"unsupported={counts['unsupported']} set_conflicts={counts['set_conflicts']} "
          f"order_conflicts={counts['order_conflicts']}")
    if counts["set_conflicts"] or counts["order_conflicts"]:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5) or (len(sys.argv) == 5 and sys.argv[4] not in ("--cheap", "--dfpn")):
        raise SystemExit("usage: python gps_osl_escape_generated_compare.py POSITIONS.sfen GPS_REFERENCE CSHOGI_REFERENCE [--cheap|--dfpn]")
    mode = {"--cheap": "escape-cheap", "--dfpn": "escape-dfpn"}.get(sys.argv[4], "escape-generated") if len(sys.argv) == 5 else "escape-generated"
    main(*sys.argv[1:4], mode=mode)
