"""Compare YaneuraOu and cshogi conservative no-mate graph analyses."""

import argparse
from collections import Counter
from pathlib import Path
import subprocess

from gps_cycle_certificate import check_position


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", help="one SFEN per line")
    parser.add_argument("reference", help="YaneuraOu GPS corpus reference executable")
    parser.add_argument("--max-states", type=int, default=20000)
    parser.add_argument("--require-equal", action="store_true", help="fail if bounded results differ")
    args = parser.parse_args()
    positions = Path(args.corpus).read_text(encoding="utf-8").splitlines()
    if not positions or any(not line.strip() for line in positions) or args.max_states < 1:
        raise ValueError("invalid corpus or state limit")
    result = subprocess.run([args.reference, "cyclegraph", str(args.max_states)],
                            input="\n".join(positions) + "\n", text=True, capture_output=True,
                            check=True, timeout=120)
    rows = result.stdout.splitlines()
    if len(rows) != len(positions):
        raise ValueError("unexpected YaneuraOu result count")
    counts = Counter()
    for index, (sfen, row) in enumerate(zip(positions, rows)):
        fields = row.split("\t")
        if (len(fields) != 6 or fields[0] != str(index) or fields[4] not in ("nomate", "unknown")
                or fields[5] != "1" or not all(value.isdigit() for value in fields[1:4])
                or not 1 <= int(fields[1]) <= args.max_states):
            raise ValueError(f"invalid YaneuraOu result on line {index + 1}")
        python_result = check_position(sfen, args.max_states)[0]
        counts[(python_result, fields[4])] += 1
    for (python_result, cpp_result), count in sorted(counts.items()):
        print(f"cshogi={python_result} YaneuraOu={cpp_result}: {count}")
    differences = sum(count for (a, b), count in counts.items() if a != b)
    print(f"positions={len(positions)} differing_bounded_results={differences}")
    if differences and args.require_equal:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
