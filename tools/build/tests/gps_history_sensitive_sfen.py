"""Compare history-dependent results for identical SFEN root positions."""

import argparse
from pathlib import Path
import subprocess
import threading

from gps_shortest_five_verify import legal_move
from gps_verify_history_mate import HistoryVerifier


def verify_fixture(row):
    sfen, text, line = row.split("\t")
    history, known = text.split(), line.split()
    if len(history) != 11 or len(known) != 7:
        raise ValueError("unexpected history fixture")
    retained = HistoryVerifier(sfen, history, 1000000)
    fresh_sfen = retained.board.sfen()
    if retained.search(7) is not None:
        raise RuntimeError("history-aware search did not disprove mate within seven plies")
    move = legal_move(retained.board, known[0])
    if move is None:
        raise RuntimeError("candidate move is not legal with history")
    retained.push(move)
    if not retained.board.is_check() or retained.fourfold() != "not-mate":
        raise RuntimeError("checking repetition not recognized with history")
    fresh = HistoryVerifier(fresh_sfen, [], 1000000)
    move = legal_move(fresh.board, known[0])
    if move is None:
        raise RuntimeError("candidate move is not legal without history")
    fresh.push(move)
    if fresh.fourfold() is not None:
        raise RuntimeError("history-free root incorrectly repeats")
    fresh.pop()
    if fresh.verify(known) != "exact":
        raise RuntimeError("history-free seven-ply mate is not exact")
    return sfen, text, fresh_sfen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    args = parser.parse_args()
    rows = (Path(__file__).with_name("data") / "gps_history_sensitive_sfen.tsv").read_text(encoding="utf-8").splitlines()
    if len(rows) != 5:
        raise ValueError("unexpected fixture count")
    fixtures = [verify_fixture(row) for row in rows]
    print("five history-sensitive positions independently verified", flush=True)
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

    try:
        send("usi")
        read_until("usiok")
        for option in ("NumaPolicy value none", "Threads value 1", "USI_Hash value 8",
                       "HistoryDfpnTreeNodes value 1000000"):
            send("setoption name " + option)
        for solver in ("HistoryProofSfenExperimental", "HistoryGuidedSfenExperimental",
                       "HistoryDfpnSfenExperimental", "HistoryDfpnFrontierSfenExperimental",
                       "HistoryDfpnIterativeSfenExperimental"):
            send("setoption name SolverType value " + solver)
            send("isready")
            read_until("readyok")
            for index, (sfen, text, fresh_sfen) in enumerate(fixtures, 1):
                send("position sfen " + sfen + " moves " + text)
                send("go mate 30000 nodes 1000000 depth 7")
                with_history = read_until("checkmate ")
                if (with_history[-1] != "checkmate none"
                        or any("could not validate input history" in line or "limit reached" in line for line in with_history)):
                    raise RuntimeError(f"{solver} fixture {index}: history unresolved: {with_history}")
                send("position sfen " + fresh_sfen)
                send("go mate 30000 nodes 1000000 depth 7")
                without_history = read_until("checkmate ")
                actual = without_history[-1].split()[1:]
                verifier = HistoryVerifier(fresh_sfen, [], 1000000)
                if len(actual) != 7 or verifier.verify(actual) != "exact":
                    raise RuntimeError(f"{solver} fixture {index}: fresh line not verified: {without_history}")
            print(f"{solver}: all five history-dependent cases passed", flush=True)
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
