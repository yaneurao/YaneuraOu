"""Collect USI mate results for one SFEN per line in the GPS comparison TSV format."""

import argparse
import json
import subprocess
import threading
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--solver", help="optional SolverType value")
    parser.add_argument("--history-goal", choices=("AnyMate", "PreferShort", "OptimalLine"),
                        help="HistoryDfpnGoal value for the experimental history solver")
    parser.add_argument("--depth", type=int, help="optional root depth limit")
    parser.add_argument("--history-tree-nodes", type=int, help="experimental history tree capacity")
    parser.add_argument("--hash-mb", type=int, default=8)
    parser.add_argument("--nodes", type=int, default=100000)
    parser.add_argument("--mate-ms", type=int, default=30000)
    parser.add_argument("--watchdog-seconds", type=int, default=300)
    parser.add_argument("--diagnostics", type=Path, help="optional JSONL search output")
    args = parser.parse_args()
    if min(args.hash_mb, args.nodes, args.mate_ms, args.watchdog_seconds) < 1 or any(
        value is not None and value < 1 for value in (args.depth, args.history_tree_nodes)
    ):
        parser.error("hash, nodes, mate time, watchdog, depth and tree capacity must be positive")
    positions = args.corpus.read_text(encoding="utf-8").splitlines()
    if not positions or any(not line.strip() for line in positions):
        parser.error("corpus must contain nonempty SFEN lines")
    if args.output.exists() or (args.diagnostics and (args.diagnostics == args.output or args.diagnostics.exists())):
        parser.error("output or diagnostics already exists, or both paths are the same")
    process = subprocess.Popen([str(args.engine)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(args.watchdog_seconds, process.kill)
    watchdog.start()

    def send(command):
        process.stdin.write(command + "\n")
        process.stdin.flush()

    def read_until(prefix, transcript=None):
        for line in process.stdout:
            if transcript is not None:
                transcript.append(line.rstrip())
            if line.startswith(prefix):
                return line.strip()
        raise RuntimeError(f"engine exited while waiting for {prefix}")

    try:
        send("usi")
        advertised = set()
        for line in process.stdout:
            if line.startswith("option name ") and " type " in line:
                advertised.add(line[len("option name "):].split(" type ", 1)[0])
            if line.startswith("usiok"):
                break
        else:
            raise RuntimeError("engine exited before usiok")
        if args.solver and "SolverType" not in advertised:
            raise ValueError("engine does not advertise SolverType")
        if args.history_goal and "HistoryDfpnGoal" not in advertised:
            raise ValueError("engine does not advertise HistoryDfpnGoal")
        if args.history_tree_nodes is not None and "HistoryDfpnTreeNodes" not in advertised:
            raise ValueError("engine does not advertise HistoryDfpnTreeNodes")
        for option in (f"USI_Hash value {args.hash_mb}", "Threads value 1"):
            send("setoption name " + option)
        if args.solver:
            send("setoption name SolverType value " + args.solver)
        if args.history_goal:
            send("setoption name HistoryDfpnGoal value " + args.history_goal)
        if args.history_tree_nodes is not None:
            send(f"setoption name HistoryDfpnTreeNodes value {args.history_tree_nodes}")
        send("isready")
        read_until("readyok")
        rows = []
        diagnostics = []
        for index, sfen in enumerate(positions):
            send("position sfen " + sfen)
            command = f"go mate {args.mate_ms} nodes {args.nodes}"
            if args.depth is not None:
                command += f" depth {args.depth}"
            send(command)
            transcript = [] if args.diagnostics else None
            result = read_until("checkmate ", transcript)[len("checkmate "):]
            if transcript is not None:
                diagnostics.append(json.dumps({"line": index + 1, "output": transcript}, ensure_ascii=False))
            if not result:
                raise RuntimeError(f"line {index + 1}: empty checkmate result")
            # USI does not expose the engine's internal Position for restoration checking.
            rows.append(f"{index}\t-\t-\t{result}\n")
        send("quit")
        if process.wait(timeout=5) != 0:
            raise RuntimeError(f"engine exited with code {process.returncode}")
        args.output.write_text("".join(rows), encoding="utf-8")
        if args.diagnostics:
            args.diagnostics.write_text("\n".join(diagnostics) + "\n", encoding="utf-8")
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()


if __name__ == "__main__":
    main()
