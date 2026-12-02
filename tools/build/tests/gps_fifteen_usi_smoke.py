"""Exercise the experimental frontier solver with 15-ply history-aware USI searches."""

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
    sfen, moves = rows[2].split("\t")
    history = moves.split()
    if sfen != cshogi.STARTING_SFEN or len(history) != 102:
        raise ValueError("unexpected startpos history")
    process = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(180, process.kill)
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

    def option(name, value):
        send(f"setoption name {name} value {value}")

    def ready(solver):
        option("SolverType", solver)
        send("isready")
        return read_until("readyok")

    def search(command):
        send(command)
        return read_until("checkmate ")

    try:
        send("usi")
        options = read_until("usiok")
        if not any("HistoryDfpnFrontierExperimental" in line and
                   "HistoryDfpnFrontierSfenExperimental" in line for line in options):
            raise RuntimeError("frontier solver options missing")
        option("NumaPolicy", "none")
        option("Threads", "1")
        option("USI_Hash", "8")
        option("HistoryDfpnTreeNodes", "2000000")
        ready("HistoryDfpnFrontierExperimental")
        send("position startpos moves " + moves)
        for command in ("go mate 30000 nodes 1000000", "go mate 30000 nodes 1000000 depth 13",
                        "go mate 30000 nodes 1 depth 15"):
            if search(command)[-1] != "checkmate none":
                raise RuntimeError(f"limit ignored: {command}")
        result = search("go mate 30000 nodes 1000000 depth 15")
        line = result[-1].split()[1:]
        if len(line) != 15:
            raise RuntimeError(f"15-ply USI proof missing: {result[-1]}")
        info = [x.split() for x in result if x.startswith("info time ") and "nodes" in x]
        nodes = int(info[-1][info[-1].index("nodes") + 1])
        verifier = HistoryVerifier(sfen, history, 10000000)
        if verifier.verify(line) != "exact":
            raise RuntimeError("USI line not independently verified")
        print(f"startpos 15-ply line verified: {nodes} engine, {verifier.nodes} verifier nodes", flush=True)
        if search(f"go mate 30000 nodes {nodes} depth 15")[-1] != result[-1]:
            raise RuntimeError("exact node limit changed the proof")
        if search(f"go mate 30000 nodes {nodes - 1} depth 15")[-1] != "checkmate none":
            raise RuntimeError("unverified proof returned below the node limit")
        send("go mate infinite depth 15")
        send("stop")
        stopped = read_until("checkmate ")
        if stopped[-1] == "checkmate nomate":
            raise RuntimeError("stopped search claimed no mate")
        if search("go mate 30000 nodes 1000000 depth 15")[-1] != result[-1]:
            raise RuntimeError("search did not recover after stop")
        ready("HistoryDfpnExperimental")
        if search("go mate 30000 nodes 1000000 depth 15")[-1] != "checkmate none":
            raise RuntimeError("normal history df-pn exceeded its 13-ply limit")
        ready("HistoryDfpnFrontierExperimental")
        if search("go mate 30000 nodes 1000000 depth 15")[-1] != result[-1]:
            raise RuntimeError("switching back did not restore frontier search")

        long_history = (Path(__file__).with_name("data") / "gps_startpos_513.moves").read_text(encoding="utf-8").split()
        send("position startpos moves " + " ".join(long_history[:512]))
        boundary = search("go mate 30000 nodes 1000 depth 15")
        if (boundary[-1] != "checkmate none"
                or "info string history dfpn not resolved within depth limit" not in boundary):
            raise RuntimeError(f"512-ply history was not searched with 15 future states: {boundary}")
        send("position startpos moves " + " ".join(long_history))
        if search("go mate 30000 nodes 1000 depth 15")[-1] != "checkmate none":
            raise RuntimeError("513-ply history was accepted")

        other_sfen, other_moves = rows[0].split("\t")
        send("position sfen " + other_sfen + " moves " + other_moves)
        if search("go mate 30000 nodes 1000000 depth 15")[-1] != "checkmate none":
            raise RuntimeError("frontier startpos mode accepted a SFEN origin")
        ready("HistoryDfpnFrontierSfenExperimental")
        with_history = search("go mate 30000 nodes 1000000 depth 15")[-1].split()[1:]
        if len(with_history) != 15 or HistoryVerifier(other_sfen, other_moves.split(), 10000000).verify(with_history) != "exact":
            raise RuntimeError("frontier SFEN with moves was not independently verified")
        send("position sfen " + cshogi.STARTING_SFEN + " moves " + " ".join(long_history[:512]))
        boundary = search("go mate 30000 nodes 1000 depth 15")
        if (boundary[-1] != "checkmate none"
                or "info string history dfpn not resolved within depth limit" not in boundary):
            raise RuntimeError(f"512-ply SFEN history was not searched: {boundary}")
        send("position sfen " + cshogi.STARTING_SFEN + " moves " + " ".join(long_history))
        over_limit = search("go mate 30000 nodes 1000 depth 15")
        if (over_limit[-1] != "checkmate none"
                or "info string history dfpn could not validate input history" not in over_limit):
            raise RuntimeError(f"513-ply SFEN history was not rejected: {over_limit}")
        board = cshogi.Board(other_sfen)
        for move in other_moves.split():
            board.push_usi(move)
        send("position sfen " + board.sfen())
        sfen_line = search("go mate 30000 nodes 1000000 depth 15")[-1].split()[1:]
        if len(sfen_line) != 15 or HistoryVerifier(board.sfen(), [], 10000000).verify(sfen_line) != "exact":
            raise RuntimeError("frontier SFEN line not independently verified")
        print("SFEN-origin policy, solver switching, stop and node limits passed", flush=True)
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
