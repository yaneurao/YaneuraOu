"""Exercise the history proof experiment through USI and verify its mate line."""

import subprocess
import sys
import threading

import cshogi

try:
    from .gps_verify_history_mate import HistoryVerifier
except ImportError:
    from gps_verify_history_mate import HistoryVerifier


def main(engine_path, fixture_path):
    fixture = subprocess.run([fixture_path], check=True, text=True, capture_output=True, timeout=120)
    prefix = "GPS_HISTORY_FIVE_INPUT "
    histories = [line[len(prefix):] for line in fixture.stdout.splitlines() if line.startswith(prefix)]
    if len(histories) != 1:
        raise RuntimeError("missing or duplicate history fixture")
    history = histories[0].split()
    process = subprocess.Popen([engine_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(45, process.kill)
    watchdog.start()

    def send(command):
        process.stdin.write(command + "\n")
        process.stdin.flush()

    def read_until(prefix):
        lines = []
        while True:
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited while waiting for {prefix}: {lines[-8:]}")
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines

    def search(position, command="go mate 5000"):
        send("position " + position)
        send(command)
        return read_until("checkmate ")

    try:
        send("usi")
        if not any("HistoryProofExperimental" in line for line in read_until("usiok")):
            raise RuntimeError("history proof option missing")
        for option in ("NumaPolicy value none", "Threads value 1", "USI_Hash value 8",
                       "SolverType value HistoryProofExperimental"):
            send("setoption name " + option)
        send("isready")
        read_until("readyok")
        position = "startpos moves " + " ".join(history)
        result = search(position)
        moves = result[-1].split()[1:]
        verifier = HistoryVerifier(cshogi.STARTING_SFEN, history, 1000000)
        if len(moves) != 5 or verifier.verify(moves) != "exact":
            raise RuntimeError(f"invalid history proof: {result!r}")
        limited = search(position, "go mate 5000 nodes 1")
        if limited[-1] != "checkmate none" or "info string history proof node limit reached" not in limited:
            raise RuntimeError(f"node limit ignored: {limited!r}")
        shallow = search(position, "go mate 5000 depth 3")
        if shallow[-1] != "checkmate none":
            raise RuntimeError(f"depth limit ignored: {shallow!r}")
        unsupported = search("sfen " + cshogi.STARTING_SFEN)
        if (unsupported[-1] != "checkmate none"
                or "info string history proof could not validate startpos history" not in unsupported):
            raise RuntimeError(f"arbitrary SFEN accepted: {unsupported!r}")
        if search("startpos moves pass")[-1] != "checkmate none":
            raise RuntimeError("null move history accepted")
        send("position " + position)
        send("go mate infinite")
        send("stop")
        stopped = read_until("checkmate ")
        if stopped[-1] == "checkmate nomate":
            raise RuntimeError(f"stopped search claimed no mate: {stopped!r}")
        if len(search(position)[-1].split()) != 6:
            raise RuntimeError("search failed after stop")
        send("setoption name SolverType value GPSPreciseExperimental")
        send("isready")
        read_until("readyok")
        if search(position)[-1] != "checkmate none":
            raise RuntimeError("solver switch failed")
        send("setoption name SolverType value HistoryProofExperimental")
        send("setoption name Threads value 2")
        send("isready")
        read_until("readyok")
        resumed = search(position)[-1].split()[1:]
        if len(resumed) != 5 or HistoryVerifier(cshogi.STARTING_SFEN, history, 1000000).verify(resumed) != "exact":
            raise RuntimeError("history solver failed after switching back with two threads")
        send("quit")
        if process.wait(timeout=5):
            raise RuntimeError("engine exited with error")
        print("history USI proof, independent verification, limits, stop and solver switch passed")
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
