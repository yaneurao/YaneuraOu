"""Collect USI mate results for one SFEN per line in the GPS comparison TSV format."""

import argparse
import subprocess
import threading
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--solver", help="optional SolverType value")
    parser.add_argument("--hash-mb", type=int, default=8)
    parser.add_argument("--nodes", type=int, default=100000)
    parser.add_argument("--mate-ms", type=int, default=30000)
    parser.add_argument("--watchdog-seconds", type=int, default=300)
    args = parser.parse_args()
    if min(args.hash_mb, args.nodes, args.mate_ms, args.watchdog_seconds) < 1:
        parser.error("hash, nodes, mate time and watchdog must be positive")
    positions = args.corpus.read_text(encoding="utf-8").splitlines()
    if not positions or any(not line.strip() for line in positions):
        parser.error("corpus must contain nonempty SFEN lines")
    if args.output.exists():
        parser.error("output already exists")
    process = subprocess.Popen([str(args.engine)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(args.watchdog_seconds, process.kill)
    watchdog.start()

    def send(command):
        process.stdin.write(command + "\n")
        process.stdin.flush()

    def read_until(prefix):
        for line in process.stdout:
            if line.startswith(prefix):
                return line.strip()
        raise RuntimeError(f"engine exited while waiting for {prefix}")

    try:
        send("usi")
        read_until("usiok")
        for option in (f"USI_Hash value {args.hash_mb}", "Threads value 1"):
            send("setoption name " + option)
        if args.solver:
            send("setoption name SolverType value " + args.solver)
        send("isready")
        read_until("readyok")
        rows = []
        for index, sfen in enumerate(positions):
            send("position sfen " + sfen)
            send(f"go mate {args.mate_ms} nodes {args.nodes}")
            result = read_until("checkmate ")[len("checkmate "):]
            if not result:
                raise RuntimeError(f"line {index + 1}: empty checkmate result")
            # USI does not expose the engine's internal Position for restoration checking.
            rows.append(f"{index}\t-\t-\t{result}\n")
        send("quit")
        if process.wait(timeout=5) != 0:
            raise RuntimeError(f"engine exited with code {process.returncode}")
        args.output.write_text("".join(rows), encoding="utf-8")
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()


if __name__ == "__main__":
    main()
