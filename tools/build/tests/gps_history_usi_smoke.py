"""Exercise the history proof experiment through USI and verify its mate line."""

import subprocess
import sys
import threading
from pathlib import Path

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
    cycle_prefix = "GPS_HISTORY_CYCLE_INPUT "
    cycle_histories = [line[len(cycle_prefix):] for line in fixture.stdout.splitlines()
                       if line.startswith(cycle_prefix)]
    if len(cycle_histories) != 1:
        raise RuntimeError("missing or duplicate repetition history fixture")
    sensitive_prefix = "GPS_HISTORY_SENSITIVE_INPUT "
    sensitive_histories = [line[len(sensitive_prefix):] for line in fixture.stdout.splitlines()
                           if line.startswith(sensitive_prefix)]
    if len(sensitive_histories) != 1:
        raise RuntimeError("missing or duplicate history-sensitive fixture")
    seven_prefix = "GPS_HISTORY_SEVEN_INPUT "
    seven_histories = [line[len(seven_prefix):] for line in fixture.stdout.splitlines()
                       if line.startswith(seven_prefix)]
    if len(seven_histories) != 1:
        raise RuntimeError("missing or duplicate seven-ply fixture")
    nine_prefix = "GPS_HISTORY_NINE_INPUT "
    nine_histories = [line[len(nine_prefix):] for line in fixture.stdout.splitlines()
                      if line.startswith(nine_prefix)]
    if len(nine_histories) != 1:
        raise RuntimeError("missing or duplicate nine-ply fixture")
    eleven_prefix = "GPS_HISTORY_ELEVEN_INPUT "
    eleven_histories = [line[len(eleven_prefix):] for line in fixture.stdout.splitlines()
                        if line.startswith(eleven_prefix)]
    if len(eleven_histories) != 1:
        raise RuntimeError("missing or duplicate eleven-ply fixture")
    process = subprocess.Popen([engine_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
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
        info = [line.split() for line in result if line.startswith("info time ") and "nodes" in line]
        if not info:
            raise RuntimeError(f"search node count missing: {result!r}")
        nodes = int(info[-1][info[-1].index("nodes") + 1])
        if nodes <= 1:
            raise RuntimeError(f"unexpected search node count: {nodes}")
        boundary = search(position, f"go mate 5000 nodes {nodes}")
        if boundary[-1] != result[-1]:
            raise RuntimeError(f"proof at node boundary changed: {boundary!r}")
        almost = search(position, f"go mate 5000 nodes {nodes - 1}")
        if almost[-1] != "checkmate none" or "info string history proof node limit reached" not in almost:
            raise RuntimeError(f"incomplete proof at node boundary was returned: {almost!r}")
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
        cycle_history = cycle_histories[0].split()
        cycle_verifier = HistoryVerifier(cshogi.STARTING_SFEN, cycle_history, 1000000)
        if cycle_verifier.search(5) is not None:
            raise RuntimeError("cycle fixture did not independently resolve as no mate in five plies")
        if search("startpos moves " + " ".join(cycle_history))[-1] != "checkmate none":
            raise RuntimeError("bounded checking repetition search was not unknown")
        sensitive_history = sensitive_histories[0].split()
        sensitive_result = search("startpos moves " + " ".join(sensitive_history))[-1].split()[1:]
        if (len(sensitive_result) != 1
                or HistoryVerifier(cshogi.STARTING_SFEN, sensitive_history, 1000000).verify(sensitive_result) != "exact"):
            raise RuntimeError("history-sensitive USI proof was not exact")
        seven_history = seven_histories[0].split()
        seven_position = "startpos moves " + " ".join(seven_history)
        if search(seven_position, "go mate 5000 depth 5")[-1] != "checkmate none":
            raise RuntimeError("seven-ply mate accepted with depth limit five")
        seven_result = search(seven_position)[-1].split()[1:]
        if (len(seven_result) != 7
                or HistoryVerifier(cshogi.STARTING_SFEN, seven_history, 1000000).verify(seven_result) != "exact"):
            raise RuntimeError("seven-ply USI proof was not exact")
        nine_history = nine_histories[0].split()
        nine_position = "startpos moves " + " ".join(nine_history)
        if search(nine_position, "go mate 5000 depth 7")[-1] != "checkmate none":
            raise RuntimeError("nine-ply mate accepted with depth limit seven")
        nine_result = search(nine_position)[-1].split()[1:]
        if (len(nine_result) != 9
                or HistoryVerifier(cshogi.STARTING_SFEN, nine_history, 1000000).verify(nine_result) != "exact"):
            raise RuntimeError("nine-ply USI proof was not exact")
        eleven_history = eleven_histories[0].split()
        eleven_position = "startpos moves " + " ".join(eleven_history)
        if search(eleven_position, "go mate 30000 nodes 10000000 depth 9")[-1] != "checkmate none":
            raise RuntimeError("eleven-ply mate accepted with depth limit nine")
        eleven_result = search(eleven_position, "go mate 30000 nodes 10000000")[-1].split()[1:]
        if (len(eleven_result) != 11
                or HistoryVerifier(cshogi.STARTING_SFEN, eleven_history, 1000000).verify(eleven_result) != "exact"):
            raise RuntimeError("eleven-ply USI proof was not exact")
        long_history = ["2g2f", "8c8d"] + ["2h2g", "8b8c", "2g2h", "8c8b"] * 32
        if search("startpos moves " + " ".join(long_history))[-1] != "checkmate none":
            raise RuntimeError("history exceeding the supported limit was accepted")
        send("position " + position)
        send("go mate infinite")
        send("stop")
        stopped = read_until("checkmate ")
        if stopped[-1] == "checkmate nomate":
            raise RuntimeError(f"stopped search claimed no mate: {stopped!r}")
        if len(search(position)[-1].split()) != 6:
            raise RuntimeError("search failed after stop")
        # 履歴付き証明数探索を同じUSI経路から試す。最善手順だけを出力する。
        send("setoption name SolverType value HistoryDfpnExperimental")
        send("isready")
        ready = read_until("readyok")
        if "info string USI_Hash limits history dfpn tree memory" not in ready:
            raise RuntimeError("history df-pn tree memory limit was not reported")
        send("setoption name HistoryDfpnTreeNodes value 1")
        send("isready")
        ready = read_until("readyok")
        if "info string HistoryDfpnTreeNodes = 1" not in ready:
            raise RuntimeError("history df-pn tree limit was not applied")
        tiny_tree = search(seven_position)
        if tiny_tree[-1] != "checkmate none" or "info string history dfpn tree limit reached" not in tiny_tree:
            raise RuntimeError(f"history df-pn tree limit ignored: {tiny_tree!r}")
        send("setoption name HistoryDfpnTreeNodes value 100000")
        send("isready")
        read_until("readyok")
        result = search(seven_position, "go mate 5000 nodes 1000000")
        moves = result[-1].split()[1:]
        if len(moves) != 7 or HistoryVerifier(cshogi.STARTING_SFEN, seven_history, 1000000).verify(moves) != "exact":
            raise RuntimeError(f"history df-pn returned an invalid optimal line: {result!r}")
        if search(seven_position, "go mate 5000 nodes 1")[-1] != "checkmate none":
            raise RuntimeError("history df-pn node limit ignored")
        if search(seven_position, "go mate 5000 depth 5")[-1] != "checkmate none":
            raise RuntimeError("history df-pn depth limit ignored")
        if search(nine_position, "go mate 5000 depth 7")[-1] != "checkmate none":
            raise RuntimeError("history df-pn depth limit ignored for nine-ply mate")
        nine_dfpn = search(nine_position, "go mate 5000 nodes 1000000 depth 9")[-1].split()[1:]
        if len(nine_dfpn) != 9 or HistoryVerifier(cshogi.STARTING_SFEN, nine_history, 1000000).verify(nine_dfpn) != "exact":
            raise RuntimeError("history df-pn nine-ply line was not exact")
        if search(eleven_position, "go mate 5000 depth 9")[-1] != "checkmate none":
            raise RuntimeError("history df-pn depth limit ignored for eleven-ply mate")
        eleven_dfpn = search(eleven_position, "go mate 30000 nodes 1000000 depth 11")[-1].split()[1:]
        if len(eleven_dfpn) != 11 or HistoryVerifier(cshogi.STARTING_SFEN, eleven_history, 1000000).verify(eleven_dfpn) != "exact":
            raise RuntimeError("history df-pn eleven-ply line was not exact")
        if search("sfen " + cshogi.STARTING_SFEN)[-1] != "checkmate none":
            raise RuntimeError("history df-pn accepted an unverified SFEN origin")
        if search("startpos moves pass")[-1] != "checkmate none":
            raise RuntimeError("history df-pn accepted a null move history")
        data = Path(__file__).resolve().parent / "data"
        long_mate = (data / "gps_startpos_259.moves").read_text(encoding="utf-8").split()
        if len(long_mate) != 259:
            raise RuntimeError("unexpected long-mate fixture length")
        long_result = search("startpos moves " + " ".join(long_mate), "go mate 5000 nodes 10000 depth 1")
        long_line = long_result[-1].split()[1:]
        if len(long_line) != 1 or HistoryVerifier(cshogi.STARTING_SFEN, long_mate, 1000000).verify(long_line) != "exact":
            raise RuntimeError(f"history df-pn did not prove the long-history mate: {long_result!r}")
        boundary_history = (data / "gps_startpos_513.moves").read_text(encoding="utf-8").split()
        if len(boundary_history) != 513:
            raise RuntimeError("unexpected history-boundary fixture length")
        # 4回目の同一局面がない合法履歴で、上限そのものと上限超過を確認する。
        HistoryVerifier(cshogi.STARTING_SFEN, boundary_history, 1000)
        at_limit = search("startpos moves " + " ".join(boundary_history[:512]), "go mate 5000 nodes 1 depth 1")
        at_limit_info = [line.split() for line in at_limit if line.startswith("info time ") and "nodes" in line]
        if (not at_limit_info or int(at_limit_info[-1][at_limit_info[-1].index("nodes") + 1]) != 1
                or any("could not validate input history" in line for line in at_limit)):
            raise RuntimeError(f"history df-pn rejected the 512-ply boundary: {at_limit!r}")
        over_limit = search("startpos moves " + " ".join(boundary_history), "go mate 5000 nodes 1 depth 1")
        if (over_limit[-1] != "checkmate none"
                or "info string history dfpn could not validate input history" not in over_limit):
            raise RuntimeError(f"history df-pn accepted history beyond its limit: {over_limit!r}")
        send("position " + seven_position)
        send("go mate infinite")
        send("stop")
        if read_until("checkmate ")[-1] == "checkmate nomate":
            raise RuntimeError("stopped history df-pn claimed no mate")
        resumed = search(seven_position)[-1].split()[1:]
        if len(resumed) != 7 or HistoryVerifier(cshogi.STARTING_SFEN, seven_history, 1000000).verify(resumed) != "exact":
            raise RuntimeError("history df-pn failed to resume after stop")
        send("setoption name SolverType value HistoryDfpnSfenExperimental")
        send("isready")
        ready = read_until("readyok")
        if not any("SFEN roots are treated as having no prior history" in line for line in ready):
            raise RuntimeError("history df-pn SFEN assumption was not reported")
        root = HistoryVerifier(cshogi.STARTING_SFEN, seven_history, 1000000).board.sfen()
        result = search("sfen " + root)[-1].split()[1:]
        if len(result) != 7 or HistoryVerifier(root, [], 1000000).verify(result) != "exact":
            raise RuntimeError("history df-pn SFEN root proof was not exact")
        history_sfen = "lnR4n1/4gkg+L1/p+L4pp1/4p4/3G3P1/4P1Pn1/PP1P1PN1+B/2+s2GS1p/L3K2Rb b 2S6P 87"
        history_moves = ["P*1d", "3b4c"]
        sfen_with_moves = search("sfen " + history_sfen + " moves " + " ".join(history_moves), "go mate 5000 depth 5")[-1].split()[1:]
        if len(sfen_with_moves) != 5 or HistoryVerifier(history_sfen, history_moves, 1000000).verify(sfen_with_moves) != "exact":
            raise RuntimeError("history df-pn SFEN with moves proof was not independently verified")
        sfen_cycle = search("sfen " + cshogi.STARTING_SFEN + " moves " + " ".join(long_history))
        if (sfen_cycle[-1] != "checkmate none"
                or "info string history dfpn could not validate input history" not in sfen_cycle):
            raise RuntimeError("history df-pn SFEN mode accepted a fourfold history")
        # 実際に5手詰めと確認済みの履歴でも、GPS df-pn側は未対応を明示する。
        for solver in ("GPSExperimental", "GPSStagedExperimental", "GPSStaged3Experimental",
                       "GPSDagExperimental", "GPSOracleExperimental", "GPSDagOracleExperimental",
                       "GPSDagOracleTreeExperimental", "GPSDagOracleCycleExperimental"):
            send("setoption name SolverType value " + solver)
            send("isready")
            read_until("readyok")
            unknown = search(position)
            if (unknown[-1] != "checkmate none"
                    or "info string GPS mate search with prior history is unsupported" not in unknown):
                raise RuntimeError(f"{solver} accepted unsupported mate history: {unknown!r}")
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
        send("setoption name SolverType value HistoryProofSfenExperimental")
        send("isready")
        ready = read_until("readyok")
        if "info string SFEN roots are treated as having no prior history" not in ready:
            raise RuntimeError("SFEN root history assumption was not announced")
        five_sfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
        sfen_moves = search("sfen " + five_sfen, "go mate 5000 depth 5")[-1].split()[1:]
        if len(sfen_moves) != 5 or HistoryVerifier(five_sfen, [], 1000000).verify(sfen_moves) != "exact":
            raise RuntimeError("SFEN-root proof was not exact")
        sfen_with_moves = search("sfen " + history_sfen + " moves " + " ".join(history_moves), "go mate 5000 depth 5")[-1].split()[1:]
        if len(sfen_with_moves) != 5 or HistoryVerifier(history_sfen, history_moves, 1000000).verify(sfen_with_moves) != "exact":
            raise RuntimeError("SFEN with moves proof was not independently verified")
        sfen_cycle = search("sfen " + cshogi.STARTING_SFEN + " moves " + " ".join(long_history))
        if (sfen_cycle[-1] != "checkmate none"
                or "info string history proof could not validate input history" not in sfen_cycle):
            raise RuntimeError("history proof SFEN mode accepted a fourfold history")
        resumed = search(position)[-1].split()[1:]
        if len(resumed) != 5 or HistoryVerifier(cshogi.STARTING_SFEN, history, 1000000).verify(resumed) != "exact":
            raise RuntimeError("startpos history failed in SFEN-root mode")
        send("setoption name SolverType value HistoryProofExperimental")
        send("isready")
        read_until("readyok")
        strict = search("sfen " + five_sfen, "go mate 5000 depth 5")
        if (strict[-1] != "checkmate none"
                or "info string history proof could not validate startpos history" not in strict):
            raise RuntimeError("strict mode did not reject SFEN root after switch")
        send("setoption name SolverType value HistoryGuidedExperimental")
        send("isready")
        ready = read_until("readyok")
        if "info string USI_Hash is used for GPS move ordering" not in ready:
            raise RuntimeError("guided hash use was not announced")
        guided_moves = search(position, "go mate 5000 depth 5")[-1].split()[1:]
        if len(guided_moves) != 5 or HistoryVerifier(cshogi.STARTING_SFEN, history, 1000000).verify(guided_moves) != "exact":
            raise RuntimeError("guided startpos proof was not exact")
        guided_cycle = search("startpos moves " + " ".join(cycle_history), "go mate 5000 depth 5")
        if guided_cycle[-1] != "checkmate none":
            raise RuntimeError(f"guided cycle was not unknown: {guided_cycle}")
        guided_sensitive = search("startpos moves " + " ".join(sensitive_history), "go mate 5000 depth 5")[-1].split()[1:]
        if (len(guided_sensitive) != 1
                or HistoryVerifier(cshogi.STARTING_SFEN, sensitive_history, 1000000).verify(guided_sensitive) != "exact"):
            raise RuntimeError("guided history-sensitive proof was not exact")
        if search("startpos moves " + " ".join(long_history), "go mate 5000 depth 5")[-1] != "checkmate none":
            raise RuntimeError("guided mode accepted a fourfold history")
        if search("sfen " + five_sfen, "go mate 5000 depth 5")[-1] != "checkmate none":
            raise RuntimeError("guided strict mode accepted an SFEN root")
        if search("startpos moves pass", "go mate 5000 depth 5")[-1] != "checkmate none":
            raise RuntimeError("guided mode accepted null history")
        send("setoption name SolverType value HistoryGuidedSfenExperimental")
        send("isready")
        ready = read_until("readyok")
        if "info string SFEN roots are treated as having no prior history" not in ready:
            raise RuntimeError("guided SFEN root assumption was not announced")
        sfen_moves = search("sfen " + five_sfen, "go mate 5000 depth 5")[-1].split()[1:]
        if len(sfen_moves) != 5 or HistoryVerifier(five_sfen, [], 1000000).verify(sfen_moves) != "exact":
            raise RuntimeError("guided SFEN proof was not exact")
        guided_sfen_moves = search("sfen " + history_sfen + " moves " + " ".join(history_moves), "go mate 5000 depth 5")[-1].split()[1:]
        if len(guided_sfen_moves) != 5 or HistoryVerifier(history_sfen, history_moves, 1000000).verify(guided_sfen_moves) != "exact":
            raise RuntimeError("guided SFEN with moves proof was not independently verified")
        sfen_cycle = search("sfen " + cshogi.STARTING_SFEN + " moves " + " ".join(long_history))
        if (sfen_cycle[-1] != "checkmate none"
                or "info string history proof could not validate input history" not in sfen_cycle):
            raise RuntimeError("guided SFEN mode accepted a fourfold history")
        # 問題集の11手局面。13手上限では、GPSの4096ノードの後も探索が続く。
        hard_sfen = "l+P2kgs1l/3g5/p1n1pp2p/2pp5/7nP/P3BS3/2PPPP+p2/1G3G3/LNS1K1P1L w RSPrbn2p 62"
        send("setoption name PvInterval value 1")
        send("position sfen " + hard_sfen)
        send("go mate infinite depth 13")
        live = read_until("info time ")[-1].split()
        live_nodes = int(live[live.index("nodes") + 1])
        if live_nodes <= 4096:
            raise RuntimeError(f"guided history-stage progress was not observed: {live}")
        send("stop")
        stopped = read_until("checkmate ")
        if stopped[-1] != "checkmate none":
            line = stopped[-1].split()[1:]
            if (stopped[-1] in ("checkmate nomate", "checkmate timeout")
                    or HistoryVerifier(hard_sfen, [], 10000000).verify(line) != "exact"):
                raise RuntimeError(f"invalid guided live-stop result: {stopped}")
        info = [line.split() for line in stopped if line.startswith("info time ") and "nodes" in line]
        final_nodes = int(info[-1][info[-1].index("nodes") + 1]) if info else -1
        if final_nodes < live_nodes:
            raise RuntimeError(f"guided progress decreased after stop: {live_nodes} -> {final_nodes}")
        after_stop = search("sfen " + five_sfen, "go mate 5000 depth 5")[-1].split()[1:]
        if len(after_stop) != 5 or HistoryVerifier(five_sfen, [], 1000000).verify(after_stop) != "exact":
            raise RuntimeError("guided SFEN search failed after live stop")
        timed = search("sfen " + hard_sfen, "go mate 1 depth 13")
        if timed[-1] not in ("checkmate timeout", "checkmate none"):
            if (timed[-1] == "checkmate nomate"
                    or HistoryVerifier(hard_sfen, [], 10000000).verify(timed[-1].split()[1:]) != "exact"):
                raise RuntimeError(f"invalid guided time-limited result: {timed}")
        for solver in ("HistoryProofExperimental", "HistoryGuidedExperimental"):
            send("setoption name SolverType value " + solver)
            send("isready")
            read_until("readyok")
            long_result = search("startpos moves " + " ".join(long_mate), "go mate 5000 nodes 10000 depth 1")
            long_line = long_result[-1].split()[1:]
            if (len(long_line) != 1
                    or HistoryVerifier(cshogi.STARTING_SFEN, long_mate, 1000000).verify(long_line) != "exact"):
                raise RuntimeError(f"{solver} did not prove the long-history mate: {long_result!r}")
            at_limit = search("startpos moves " + " ".join(boundary_history[:512]), "go mate 5000 nodes 1 depth 1")
            info = [line.split() for line in at_limit if line.startswith("info time ") and "nodes" in line]
            if (not info or int(info[-1][info[-1].index("nodes") + 1]) != 1
                    or any("could not validate" in line for line in at_limit)):
                raise RuntimeError(f"{solver} rejected the 512-ply boundary: {at_limit!r}")
            over_limit = search("startpos moves " + " ".join(boundary_history), "go mate 5000 nodes 1 depth 1")
            if (over_limit[-1] != "checkmate none"
                    or "info string history proof could not validate startpos history" not in over_limit):
                raise RuntimeError(f"{solver} accepted history beyond its limit: {over_limit!r}")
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
