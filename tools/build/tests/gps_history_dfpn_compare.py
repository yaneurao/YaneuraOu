"""Compare the short history-dfpn prototype against bounded full-width proofs."""

import argparse
from collections import Counter
from pathlib import Path
import re
import random
import subprocess

import cshogi

from gps_verify_history_mate import HistoryVerifier, UNKNOWN


def run(binary, mode, positions, nodes):
    result = subprocess.run([binary, mode, str(nodes)], input="".join(p + "\t\n" for p in positions),
                            text=True, capture_output=True, check=True, timeout=300)
    rows = result.stdout.splitlines()
    logs = result.stderr.splitlines()
    if len(rows) != len(positions) or len(logs) != len(positions):
        raise ValueError(f"unexpected output count for {mode}")
    parsed = []
    for index, (row, log) in enumerate(zip(rows, logs)):
        fields = row.split("\t")
        status = re.match(r"line=(\d+).*?status=([\w-]+)", log)
        if (len(fields) != 4 or fields[0] != str(index) or fields[2] != "1" or not status
                or int(status[1]) != index + 1 or int(fields[1]) > nodes):
            raise ValueError(f"invalid {mode} result: {row!r} {log!r}")
        parsed.append((status[2], fields[3].split()))
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--nodes", type=int, default=50000)
    parser.add_argument("--verify-nodes", type=int, default=1000000)
    parser.add_argument("--playout-count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    if min(args.count, args.nodes, args.verify_nodes) < 1 or args.playout_count < 0:
        parser.error("limits must be positive")
    for plies in (3, 5):
        positions = (args.corpus / f"mate{plies}.sfen").read_text(encoding="utf-8").splitlines()[:args.count]
        if len(positions) != args.count:
            raise ValueError("not enough positions")
        reference = run(args.binary, f"historybounded{plies}full", positions, args.nodes)
        prototype = run(args.binary, f"historydfpn{plies}", positions, args.nodes)
        counts, verified = Counter(), 0
        for index, (position, (ref_status, moves), (status, prototype_moves)) in enumerate(zip(positions, reference, prototype)):
            if prototype_moves != ["none"]:
                raise ValueError(f"prototype unexpectedly returned a PV at line {index + 1}")
            if ref_status == "complete":
                if HistoryVerifier(position, [], args.verify_nodes).verify(moves) != "exact":
                    raise ValueError(f"reference line {index + 1} is not independently verified")
                verified += 1
                if status == "refuted-within-depth":
                    raise ValueError(f"prototype refuted a verified mate at line {index + 1}")
            elif ref_status == "missing-proof":
                if status == "mate":
                    raise ValueError(f"prototype found a mate absent from full-width search at line {index + 1}")
            elif status in ("mate", "refuted-within-depth"):
                raise ValueError(f"reference unresolved for prototype result at line {index + 1}")
            if status not in ("mate", "refuted-within-depth", "unknown", "node-limit", "tree-limit"):
                raise ValueError(f"unexpected prototype status {status} at line {index + 1}")
            counts[status] += 1
        print(f"mate{plies}: reference verified={verified}/{len(positions)} prototype={dict(sorted(counts.items()))}", flush=True)
    rng = random.Random(args.seed)
    positions = []
    while len(positions) < args.playout_count:
        board = cshogi.Board()
        for _ in range(rng.randrange(8, 61)):
            moves = list(board.legal_moves)
            if not moves or board.is_game_over():
                break
            board.push(rng.choice(moves))
        if not board.is_game_over():
            positions.append(board.sfen())
    if positions:
        reference = run(args.binary, "historybounded3full", positions, args.nodes)
        prototype = run(args.binary, "historydfpn3", positions, args.nodes)
        counts = Counter()
        for index, (position, (ref_status, moves), (status, prototype_moves)) in enumerate(zip(positions, reference, prototype)):
            if prototype_moves != ["none"]:
                raise ValueError(f"playout prototype returned a PV at line {index + 1}")
            verifier = HistoryVerifier(position, [], args.verify_nodes)
            if ref_status == "complete":
                if verifier.verify(moves) != "exact" or status == "refuted-within-depth":
                    raise ValueError(f"playout mate disagreement at line {index + 1}")
            elif ref_status == "missing-proof":
                independent = verifier.search(3)
                if independent is UNKNOWN or independent is not None or status == "mate":
                    raise ValueError(f"playout bounded result disagreement at line {index + 1}")
            elif status in ("mate", "refuted-within-depth"):
                raise ValueError(f"playout reference unresolved at line {index + 1}")
            if status not in ("mate", "refuted-within-depth", "unknown", "node-limit", "tree-limit"):
                raise ValueError(f"unexpected playout status {status} at line {index + 1}")
            counts[status] += 1
        print(f"legal playouts depth3 count={len(positions)} seed={args.seed} "
              f"prototype={dict(sorted(counts.items()))}", flush=True)


if __name__ == "__main__":
    main()
