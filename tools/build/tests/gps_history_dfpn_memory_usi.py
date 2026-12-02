"""Exercise the bounded history-dfpn tree through USI_Hash."""

import argparse
from pathlib import Path
import subprocess
import threading

import cshogi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    args = parser.parse_args()
    sfen, text = (Path(__file__).with_name("data") / "gps_thirteen_history.tsv").read_text(encoding="utf-8").strip().split("\t")
    moves = text.split()[:98]
    if sfen != cshogi.STARTING_SFEN or len(moves) != 98:
        raise ValueError("unexpected history fixture")
    process = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(120, process.kill)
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

    def run(size_mb):
        send(f"setoption name USI_Hash value {size_mb}")
        send("isready")
        ready = read_until("readyok")
        if "info string USI_Hash limits history dfpn tree memory" not in ready:
            raise RuntimeError(f"tree memory use was not reported: {ready}")
        send("position startpos moves " + " ".join(moves))
        send("go mate 30000 nodes 10000000 depth 15")
        result = read_until("checkmate ")
        info = [line.split() for line in result if line.startswith("info time ") and "nodes" in line]
        if not info or result[-1] != "checkmate none":
            raise RuntimeError(f"unexpected result: {result}")
        return result, int(info[-1][info[-1].index("nodes") + 1])

    try:
        send("usi")
        read_until("usiok")
        for option in ("NumaPolicy value none", "Threads value 1", "SolverType value HistoryDfpnFrontierExperimental",
                       "HistoryDfpnTreeNodes value 2000000"):
            send("setoption name " + option)
        small, small_nodes = run(1)
        if "info string history dfpn tree memory limit reached" not in small or small_nodes <= 0:
            raise RuntimeError(f"tree memory cap was not reported: {small}")
        large, large_nodes = run(128)
        if ("info string history dfpn not resolved within depth limit" not in large
                or any("limit reached" in line for line in large) or large_nodes <= small_nodes):
            raise RuntimeError(f"larger tree did not complete its bounded search: {large}")
        again, again_nodes = run(1)
        if "info string history dfpn tree memory limit reached" not in again or again_nodes != small_nodes:
            raise RuntimeError(f"tree cap did not recover after resize: {again}")
        print(f"tree memory: 1 MiB stopped at {small_nodes} nodes; 128 MiB completed at {large_nodes}; resize passed", flush=True)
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
