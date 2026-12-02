"""Compare GPS root hints against history proof without hints on fresh SFENs."""

import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess

from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("corpus", type=Path)
    parser.add_argument("plies", type=int, choices=(3, 5, 7, 9, 11, 13))
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--nodes", type=int, default=50000)
    parser.add_argument("--verify-nodes", type=int, default=1000000)
    parser.add_argument("--shared-budget", action="store_true", help="count GPS nodes against the proof limit")
    args = parser.parse_args()
    if min(args.count, args.nodes, args.verify_nodes) < 1:
        parser.error("limits must be positive")
    positions = (args.corpus / f"mate{args.plies}.sfen").read_text().splitlines()[:args.count]
    if len(positions) != args.count:
        raise ValueError("not enough positions")
    results = []
    verified = set()
    for mode in ("full", "gpsbudget" if args.shared_budget else "gpshint"):
        run = subprocess.run([args.binary, f"historybounded{args.plies}{mode}", str(args.nodes)],
                             input="".join(p + "\t\n" for p in positions),
                             text=True, capture_output=True, check=True, timeout=300)
        lines, logs = run.stdout.splitlines(), run.stderr.splitlines()
        if len(lines) != len(positions) or len(logs) != len(positions):
            raise ValueError(f"unexpected output count for {mode}")
        rows, statuses, hints, gps_nodes = [], Counter(), Counter(), 0
        for i, (position, line, log) in enumerate(zip(positions, lines, logs)):
            fields = line.split("\t")
            match = re.match(r"line=(\d+) history=\d+ status=([\w-]+)", log)
            if len(fields) != 4 or fields[0] != str(i) or fields[2] != "1" or not match or int(match[1]) != i + 1:
                raise ValueError(f"invalid {mode} output: {line!r} {log!r}")
            status, moves = match[2], fields[3].split()
            statuses[status] += 1
            if status == "complete":
                proof = (position, tuple(moves))
                if proof not in verified:
                    if HistoryVerifier(position, [], args.verify_nodes).verify(moves) != "exact":
                        raise ValueError(f"unverified {mode} line {i + 1}: {fields[3]}")
                    verified.add(proof)
            elif moves != ["none"]:
                raise ValueError(f"unresolved {mode} line returned moves: {line}")
            if mode != "full":
                hint = re.search(r"gps-hint=(\S+) gps-nodes=(\d+) hint-used=([01])", log)
                if not hint or int(hint[2]) > 4096:
                    raise ValueError(f"invalid GPS result: {log}")
                if args.shared_budget and int(fields[1]) + int(hint[2]) > args.nodes:
                    raise ValueError(f"shared node budget exceeded: {line} {log}")
                hints["used" if hint[3] == "1" else "not-used"] += 1
                hints["no-move"] += hint[1] == "none"
                gps_nodes += int(hint[2])
            rows.append((int(fields[1]), status, moves))
        results.append(rows)
        print(f"{mode}: statuses={dict(statuses)} proof_nodes={sum(r[0] for r in rows)} "
              f"gps_nodes={gps_nodes} hints={dict(hints)}", flush=True)
    comparison = Counter("decreased" if b[0] < a[0] else "increased" if b[0] > a[0] else "equal"
                         for a, b in zip(*results))
    print(f"proof node comparison: {dict(comparison)}", flush=True)


if __name__ == "__main__":
    main()
