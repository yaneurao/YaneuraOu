"""Alternate two single-thread GPS corpus searches and report whole-corpus time."""

import argparse
import hashlib
import subprocess
import time
from collections import Counter
from pathlib import Path


def positive(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="GPS corpus reference executable")
    parser.add_argument("corpus", help="SFEN positions, one per line")
    parser.add_argument("--baseline-nodes", type=positive, default=5000)
    parser.add_argument("--three-nodes", type=positive, default=7500)
    parser.add_argument("--per-move", type=positive, default=8)
    parser.add_argument("--per-position", type=positive, default=32)
    parser.add_argument("--rounds", type=int, choices=range(2, 5), default=2)
    args = parser.parse_args()

    positions = Path(args.corpus).read_text(encoding="utf-8").splitlines()
    if not positions or any(not line.strip() for line in positions):
        parser.error("corpus must contain nonempty SFEN lines")
    data = ("\n".join(positions) + "\n").encode()
    commands = {
        "A": ([args.reference, "partialdagoracle", str(args.baseline_nodes)], args.baseline_nodes),
        "B": ([args.reference, "partialdagoracle3", str(args.three_nodes),
               str(args.per_move), str(args.per_position)], args.three_nodes),
    }
    digests = {}
    for label in "ABBA" * args.rounds:
        command, limit = commands[label]
        start = time.monotonic()
        run = subprocess.run(command, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             check=True, timeout=300)
        elapsed = time.monotonic() - start
        rows = run.stdout.splitlines()
        if len(rows) != len(positions):
            raise ValueError(f"{label}: unexpected number of results")
        counts = Counter()
        for index, row in enumerate(rows):
            fields = row.split(b"\t")
            if (len(fields) != 4 or fields[0] != str(index).encode() or fields[2] != b"1"
                    or not fields[1].isdigit() or int(fields[1]) > limit):
                raise ValueError(f"{label}: invalid result on line {index + 1}")
            result = fields[3].strip()
            if not result:
                raise ValueError(f"{label}: empty result on line {index + 1}")
            counts[result.decode() if result in (b"none", b"nomate") else "mate"] += 1
        digest = hashlib.sha256(run.stdout).hexdigest()
        if label in digests and digests[label] != digest:
            raise ValueError(f"{label}: results changed between runs")
        digests[label] = digest
        print(f"{label} {elapsed:.3f}s mate={counts['mate']} nomate={counts['nomate']} "
              f"none={counts['none']} sha256={digest}", flush=True)


if __name__ == "__main__":
    main()
