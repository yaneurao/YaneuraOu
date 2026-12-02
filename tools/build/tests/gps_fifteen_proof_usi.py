"""Verify 15-ply mate lines through the bounded and GPS-guided USI solvers."""

import argparse
from pathlib import Path
import subprocess
import threading

import cshogi

from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    args = parser.parse_args()
    rows = (Path(__file__).with_name("data") / "gps_fifteen_history.tsv").read_text(encoding="utf-8").splitlines()
    if len(rows) != 3:
        raise ValueError("unexpected fixture count")
    cases = [row.split("\t") for row in rows]
    if cases[2][0] != cshogi.STARTING_SFEN or len(cases[2][1].split()) != 102:
        raise ValueError("unexpected startpos history")
    process = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(240, process.kill)
    watchdog.start()

    def send(command):
        process.stdin.write(command + "\n")
        process.stdin.flush()

    def read_until(prefix):
        lines = []
        while True:
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited waiting for {prefix}: {lines[-8:]}")
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines

    def search(command):
        send(command)
        return read_until("checkmate ")

    verified = set()
    try:
        send("usi")
        read_until("usiok")
        for option in ("NumaPolicy value none", "Threads value 1", "USI_Hash value 8"):
            send("setoption name " + option)
        for solver in ("HistoryProofExperimental", "HistoryGuidedExperimental",
                       "HistoryProofSfenExperimental", "HistoryGuidedSfenExperimental"):
            send("setoption name SolverType value " + solver)
            send("isready")
            read_until("readyok")
            indices = range(3) if "Sfen" in solver else (2,)
            for index in indices:
                sfen, moves = cases[index]
                pos = "startpos moves " + moves if index == 2 else "sfen " + sfen + " moves " + moves
                send("position " + pos)
                for command in ("go mate 30000 nodes 1000000", "go mate 30000 nodes 1000000 depth 13",
                                "go mate 30000 nodes 1 depth 15"):
                    if search(command)[-1] != "checkmate none":
                        raise RuntimeError(f"{solver} case {index}: limit ignored: {command}")
                result = search("go mate 30000 nodes 1000000 depth 15")
                line = result[-1].split()[1:]
                if len(line) != 15:
                    raise RuntimeError(f"{solver} case {index}: missing 15-ply proof: {result}")
                key = (index, tuple(line))
                if key not in verified:
                    verifier = HistoryVerifier(sfen, moves.split(), 10000000)
                    if verifier.verify(line) != "exact":
                        raise RuntimeError(f"{solver} case {index}: line not independently verified")
                    verified.add(key)
                info = [x.split() for x in result if x.startswith("info time ") and "nodes" in x]
                if not info:
                    raise RuntimeError(f"{solver} case {index}: missing node count")
                nodes = int(info[-1][info[-1].index("nodes") + 1])
                if search(f"go mate 30000 nodes {nodes} depth 15")[-1] != result[-1]:
                    raise RuntimeError(f"{solver} case {index}: exact node boundary failed")
                if search(f"go mate 30000 nodes {nodes - 1} depth 15")[-1] != "checkmate none":
                    raise RuntimeError(f"{solver} case {index}: incomplete proof was returned")
                if index == 2 and "Sfen" not in solver:
                    send("go mate infinite depth 15")
                    send("stop")
                    if read_until("checkmate ")[-1] == "checkmate nomate":
                        raise RuntimeError(f"{solver}: stopped search claimed no mate")
                    if search("go mate 30000 nodes 1000000 depth 15")[-1] != result[-1]:
                        raise RuntimeError(f"{solver}: 15-ply search failed after stop")
                print(f"{solver} case {index}: exact 15-ply proof, {nodes} nodes", flush=True)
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
