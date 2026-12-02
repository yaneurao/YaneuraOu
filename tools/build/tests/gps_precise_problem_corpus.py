"""Audit experimental USI mate solvers against sampled tsume problems."""

import argparse
from collections import Counter
from pathlib import Path
import subprocess
import threading

try:
    from .gps_compare_mate_lines import classify
except ImportError:
    from gps_compare_mate_lines import classify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--nodes", type=int, default=100000)
    parser.add_argument("--hash-mb", type=int, default=8)
    parser.add_argument("--tree-nodes", type=int, help="history df-pn tree node limit")
    parser.add_argument("--mate-ms", type=int, default=30000)
    parser.add_argument("--watchdog-seconds", type=int, default=300)
    parser.add_argument("--plies", type=int, nargs="+", choices=(3, 5, 7, 9, 11), default=(3, 5, 7, 9, 11))
    parser.add_argument("--solver", choices=("GPSPreciseExperimental", "HistoryProofSfenExperimental",
                                             "HistoryDfpnSfenExperimental"),
                        default="GPSPreciseExperimental")
    parser.add_argument("--match-depth", action="store_true", help="limit depth to the problem file's length")
    args = parser.parse_args()
    if min(args.count, args.nodes, args.hash_mb, args.mate_ms, args.watchdog_seconds) < 1 or (args.tree_nodes is not None and args.tree_nodes < 1):
        parser.error("limits must be positive")
    process = subprocess.Popen([str(args.engine)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(args.watchdog_seconds, process.kill)
    watchdog.start()

    def send(command):
        process.stdin.write(command + "\n")
        process.stdin.flush()

    def read_until(prefix):
        lines = []
        for line in process.stdout:
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines
        raise RuntimeError(f"engine exited while waiting for {prefix}: {lines[-8:]}")

    try:
        send("usi")
        read_until("usiok")
        for option in ("NumaPolicy value none", "Threads value 1", f"USI_Hash value {args.hash_mb}",
                       "SolverType value " + args.solver):
            send("setoption name " + option)
        if args.tree_nodes is not None:
            send(f"setoption name HistoryDfpnTreeNodes value {args.tree_nodes}")
        send("isready")
        read_until("readyok")
        for plies in args.plies:
            positions = (args.corpus / f"mate{plies}.sfen").read_text(encoding="utf-8").splitlines()[:args.count]
            if len(positions) != args.count:
                raise ValueError(f"not enough {plies}-ply positions")
            counts, reasons = Counter(), Counter()
            for index, sfen in enumerate(positions):
                send("position sfen " + sfen)
                depth = f" depth {plies}" if args.match_depth else ""
                send(f"go mate {args.mate_ms} nodes {args.nodes}{depth}")
                lines = read_until("checkmate ")
                result = lines[-1][len("checkmate "):]
                status = classify(sfen, result)
                counts[status] += 1
                if status == "exact" and len(result.split()) != plies:
                    counts[f"length-{len(result.split())}"] += 1
                    print(f"mate{plies} line={index + 1} expected={plies} returned={len(result.split())} "
                          f"sfen={sfen} moves={result}", flush=True)
                for line in lines:
                    if line.startswith(("info string GPS ", "info string history proof ", "info string history dfpn ")):
                        reasons[line[len("info string "):]] += 1
                if status in ("none", "timeout"):
                    explanation = [line[len("info string "):] for line in lines
                                   if line.startswith(("info string GPS ", "info string history proof ", "info string history dfpn "))]
                    print(f"mate{plies} line={index + 1} status={status} reasons={explanation}", flush=True)
                if status not in ("exact", "none", "timeout"):
                    raise RuntimeError(f"mate{plies} line {index + 1}: {status}: {result}")
                if (index + 1) % 100 == 0:
                    print(f"mate{plies} progress={index + 1}/{len(positions)}", flush=True)
            print(f"mate{plies} count={len(positions)} results={dict(sorted(counts.items()))} "
                  f"reasons={dict(sorted(reasons.items()))}", flush=True)
        send("quit")
        if process.wait(timeout=5):
            raise RuntimeError("engine exited with error")
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()


if __name__ == "__main__":
    main()
