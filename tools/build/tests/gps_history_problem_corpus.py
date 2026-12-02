"""Check bounded history proof on the sampled tsume corpus with fresh SFEN roots."""

import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess

try:
    from .gps_verify_history_mate import HistoryVerifier
except ImportError:
    from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--nodes", type=int, default=50000)
    parser.add_argument("--verify-nodes", type=int, default=1000000)
    args = parser.parse_args()
    if min(args.count, args.nodes, args.verify_nodes) < 1:
        parser.error("limits must be positive")

    for plies in (3, 5, 7, 9, 11):
        positions = (args.corpus / f"mate{plies}.sfen").read_text(encoding="utf-8").splitlines()[:args.count]
        if len(positions) != args.count:
            raise ValueError(f"not enough {plies}-ply positions")
        result = subprocess.run([args.binary, f"historybounded{plies}full", str(args.nodes)],
                                input="".join(position + "\t\n" for position in positions),
                                text=True, capture_output=True, check=True, timeout=300)
        rows = result.stdout.splitlines()
        statuses = re.findall(r"^line=\d+ history=\d+ status=([\w-]+)", result.stderr, re.MULTILINE)
        if len(rows) != len(positions) or len(statuses) != len(positions):
            raise ValueError(f"unexpected result count for {plies}-ply corpus")
        counts = Counter(statuses)
        checks = Counter()
        for index, (position, row, status) in enumerate(zip(positions, rows, statuses)):
            fields = row.split("\t")
            if len(fields) != 4 or fields[0] != str(index) or fields[2] != "1":
                raise ValueError(f"invalid result at {plies}-ply line {index + 1}")
            moves = fields[3].split()
            if status != "complete":
                if moves != ["none"]:
                    raise ValueError(f"unresolved result returned a line at {plies}-ply line {index + 1}")
                continue
            verifier = HistoryVerifier(position, [], args.verify_nodes)
            verification = verifier.verify(moves)
            checks[verification] += 1
            if verification not in ("exact", "unresolved"):
                raise ValueError(f"{verification} proof at {plies}-ply line {index + 1}: {fields[3]}")
            if len(moves) != plies:
                checks[f"length-{len(moves)}"] += 1
                print(f"mate{plies} line={index + 1} expected={plies} returned={len(moves)} "
                      f"sfen={position} moves={fields[3].strip()}", flush=True)
        print(f"mate{plies} count={len(positions)} "
              f"search={dict(sorted(counts.items()))} verification={dict(sorted(checks.items()))}", flush=True)


if __name__ == "__main__":
    main()
