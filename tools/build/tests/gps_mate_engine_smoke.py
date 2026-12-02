"""Exercise the experimental GPS solver: python gps_mate_engine_smoke.py ENGINE."""

import subprocess
import sys
import threading


def main(engine_path, solver="GPSExperimental"):
    process = subprocess.Popen(
        [engine_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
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

    def search(sfen):
        send("position sfen " + sfen)
        send("go mate 5000")
        return read_until("checkmate ")[-1]

    try:
        send("usi")
        usi = read_until("usiok")
        if not any(solver in line and "SolverType" in line for line in usi):
            raise RuntimeError("experimental solver option missing")
        for option in ("NumaPolicy value none", "Threads value 1", "USI_Hash value 8",
                       "SolverType value " + solver):
            send("setoption name " + option)
        send("isready")
        read_until("readyok")
        mate = "4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1"
        nomate = "4k4/9/9/9/9/9/9/9/4K4 b - 1"
        longer = "3sks3/9/4+P4/9/9/+B8/9/9/9 b S2rb4gs4n4l17p 1"
        result = search(mate)
        if not result.startswith("checkmate ") or result in ("checkmate none", "checkmate nomate", "checkmate timeout"):
            raise RuntimeError(f"expected a mate line, got {result!r}")
        if search(nomate) != "checkmate nomate":
            raise RuntimeError("expected proven no-mate")
        # 打歩詰め候補を持ち、他の合法王手も探索した上で不詰と確定する。
        # 先手・後手のどちらもcshogiのOSL版と結果を照合済み。
        pawn_fouls = (
            "9/9/9/g8/S8/1G7/k8/3L5/bK1N5 b P 1",
            "9/9/9/7n1/4k1l2/4l4/5K3/2S5l/6s2 w p 1",
        )
        for sfen in pawn_fouls:
            if search(sfen) != "checkmate nomate":
                raise RuntimeError(f"expected no-mate with a pawn-drop mate candidate: {sfen}")
        result = search(longer)
        if len(result.split()) != 4 or result in ("checkmate none", "checkmate nomate", "checkmate timeout"):
            raise RuntimeError(f"expected a three-ply mate line, got {result!r}")
        if solver in ("GPSDagOracleTreeExperimental", "GPSPreciseExperimental"):
            # 受方の合駒を考慮すると最善手順は5手。
            five = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
            five_line = search(five)
            if len(five_line.split()) != 6 or five_line in ("checkmate none", "checkmate nomate", "checkmate timeout"):
                raise RuntimeError(f"expected the five-ply defense, got {five_line!r}")
        if solver == "GPSPreciseExperimental":
            send("position startpos moves 7g7f")
            send("go mate 5000")
            history_result = read_until("checkmate ")
            if (history_result[-1] != "checkmate none"
                    or "info string GPS shortest mate search with prior history is unsupported" not in history_result):
                raise RuntimeError(f"prior history was not rejected: {history_result!r}")
            eleven = "lnR4n1/4gkg+L1/p+L4pp1/4p4/3G3P1/4P1Pn1/PP1P1PN1+B/2+s2GS1p/L3K2Rb b 2S6P 87"
            eleven_line = search(eleven)
            if len(eleven_line.split()) != 12 or eleven_line in ("checkmate none", "checkmate nomate", "checkmate timeout"):
                raise RuntimeError(f"expected an eleven-ply optimal line, got {eleven_line!r}")
            # 詰みの証明後に復元上限へ到達しても、未確認の手順を返さない。
            hard = "l2gk3l/5sg2/3p1pn2/p3n2pp/1+r7/PB2SP1gP/2KP2N2/5S3/L3P2+rL w Pbgsn7p 102"
            send("position sfen " + hard)
            send("go mate 30000 nodes 100000")
            hard_result = read_until("checkmate ")
            if hard_result[-1] != "checkmate none" or "info string GPS proof reconstruction node limit reached" not in hard_result:
                raise RuntimeError(f"unverified line was not withheld: {hard_result!r}")
        send("setoption name NodesLimit value 1")
        send("position sfen " + mate)
        send("go mate 5000")
        node_limited = read_until("checkmate ")
        if node_limited[-1] != "checkmate none":
            raise RuntimeError("node limit must return unknown")
        if "info string GPS node limit reached" not in node_limited:
            raise RuntimeError(f"node limit reason missing: {node_limited!r}")
        # goの指定は対応するオプションより優先される。
        send("position sfen " + mate)
        send("go mate 5000 nodes 100")
        overridden = read_until("checkmate ")
        if overridden[-1] in ("checkmate none", "checkmate nomate", "checkmate timeout"):
            raise RuntimeError(f"go nodes did not override NodesLimit: {overridden!r}")
        send("setoption name NodesLimit value 0")
        send("position sfen " + mate)
        send("go mate 5000 nodes 1")
        command_limited = read_until("checkmate ")
        if command_limited[-1] != "checkmate none" or "info string GPS node limit reached" not in command_limited:
            raise RuntimeError(f"go nodes limit was not applied: {command_limited!r}")
        send("setoption name DepthLimit value 1")
        send("position sfen " + longer)
        send("go mate 5000")
        limited = read_until("checkmate ")
        if limited[-1] != "checkmate none":
            raise RuntimeError("depth limit must return unknown")
        if "info string GPS depth limit reached" not in limited:
            raise RuntimeError(f"depth limit reason missing: {limited!r}")
        send("position sfen " + longer)
        send("go mate 5000 depth 50")
        depth_overridden = read_until("checkmate ")
        if depth_overridden[-1] in ("checkmate none", "checkmate nomate", "checkmate timeout"):
            raise RuntimeError(f"go depth did not override DepthLimit: {depth_overridden!r}")
        send("setoption name DepthLimit value 0")
        send("position sfen " + longer)
        send("go mate 5000 depth 1")
        depth_command_limited = read_until("checkmate ")
        if (depth_command_limited[-1] != "checkmate none"
                or "info string GPS depth limit reached" not in depth_command_limited):
            raise RuntimeError(f"go depth limit was not applied: {depth_command_limited!r}")
        send("position sfen " + mate)
        send("go mate 5000")
        resumed = read_until("checkmate ")
        if resumed[-1] in ("checkmate none", "checkmate nomate", "checkmate timeout"):
            raise RuntimeError(f"search after depth limit failed: {resumed[-1]!r}")
        if any(line.startswith("info string GPS ") for line in resumed):
            raise RuntimeError("stale incomplete reason after a successful search")
        send("position sfen 9/9/k8/9/K8/2b6/9/b8/9 w p 1")
        send("go mate 5000")
        repeated = read_until("checkmate ")
        if solver == "GPSDagOracleCycleExperimental":
            if repeated[-1] != "checkmate none" or "info string GPS cycle graph limit reached" not in repeated:
                raise RuntimeError(f"cycle graph limit reason missing: {repeated!r}")
            cycle = "k8/9/9/9/9/9/9/9/K8 b PLN 1"
            if search(cycle) != "checkmate nomate":
                raise RuntimeError("cycle graph should prove no mate")
            send("setoption name NodesLimit value 5000")
            send("position sfen " + cycle)
            send("go mate 5000")
            cycle_limited = read_until("checkmate ")
            infos = [line.split() for line in cycle_limited if line.startswith("info time ") and "nodes" in line]
            if (cycle_limited[-1] != "checkmate none" or "info string GPS node limit reached" not in cycle_limited
                    or not infos or int(infos[-1][infos[-1].index("nodes") + 1]) > 5000):
                raise RuntimeError(f"cycle node limit was not enforced: {cycle_limited!r}")
            # 上限ちょうどの最終判定で不詰を証明できる局面。
            send("position sfen 9/K8/9/G8/5B3/9/2k6/9/R8 b P 1")
            send("go mate 5000")
            boundary = read_until("checkmate ")
            infos = [line.split() for line in boundary if line.startswith("info time ") and "nodes" in line]
            if (boundary[-1] != "checkmate nomate" or not infos
                    or int(infos[-1][infos[-1].index("nodes") + 1]) != 5000
                    or any(line.startswith("info string GPS ") for line in boundary)):
                raise RuntimeError(f"cycle proof at node limit failed: {boundary!r}")
            send("setoption name NodesLimit value 0")
            invalid_cycle = "k8/9/9/9/9/4P4/4P4/9/K8 b PLN 1"
            send("position sfen " + invalid_cycle)
            send("go mate 5000")
            rejected = read_until("checkmate ")
            if rejected[-1] != "checkmate none" or "info string GPS cycle root structure unsupported" not in rejected:
                raise RuntimeError(f"cycle root structural check missing: {rejected!r}")
        elif (repeated[-1] != "checkmate none"
              or "info string GPS repetition requires further analysis" not in repeated):
            raise RuntimeError(f"repetition reason missing: {repeated!r}")
        send("position sfen " + longer)
        send("go mate infinite")
        send("stop")
        read_until("checkmate ")
        # 探索中のhashfullを読み、停止後の表解放まで確認する。
        send("setoption name PvInterval value 1")
        hard = "ln3+P1+PK/1rk4+B1/3p1+L1+S1/p1p2p1+B1/3+r3s1/7s1/4p1+n+pp/+p3+n2p+p/1+p3+p+p+p+p b 2GN2L2gsp 1"
        send("position sfen " + hard)
        send("go mate infinite")
        while True:
            line = process.stdout.readline()
            if not line:
                raise RuntimeError("engine exited before reporting hashfull and a search path")
            if line.startswith("checkmate "):
                raise RuntimeError("search completed before reporting hashfull and a search path")
            words = line.split()
            if ("hashfull" in words and int(words[words.index("hashfull") + 1]) > 0
                    and "pv" in words and words.index("pv") + 1 < len(words)):
                break
        send("stop")
        stopped = read_until("checkmate ")
        infos = [line.split() for line in stopped if line.startswith("info time ") and "hashfull" in line]
        if not infos or int(infos[-1][infos[-1].index("hashfull") + 1]) != 0:
            raise RuntimeError("hashfull did not reset after the search")
        # 時間切れと、その直後の再探索を確認する。
        send("position sfen " + hard)
        send("go mate 1")
        timed = read_until("checkmate ")
        if timed[-1] != "checkmate timeout":
            raise RuntimeError(f"expected a timeout, got {timed[-1]!r}")
        infos = [line.split() for line in timed if line.startswith("info time ") and "hashfull" in line]
        if not infos or int(infos[-1][infos[-1].index("hashfull") + 1]) != 0:
            raise RuntimeError("hashfull did not reset after the timeout")
        result = search(mate)
        if result in ("checkmate none", "checkmate nomate", "checkmate timeout"):
            raise RuntimeError(f"search after timeout failed: {result!r}")
        # 開始直後の停止を繰り返しても通知を取りこぼさず、次の探索を開始できる。
        for _ in range(8):
            send("position sfen " + hard)
            send("go mate infinite")
            send("stop")
            read_until("checkmate ")
        result = search(mate)
        if result in ("checkmate none", "checkmate nomate", "checkmate timeout"):
            raise RuntimeError(f"search after repeated stops failed: {result!r}")
        # 探索中のisreadyは既存の探索を止め、スレッドとSolverを再構築する。
        send("position sfen " + hard)
        send("go mate infinite")
        send("isready")
        reinitialized = read_until("readyok")
        if not any(line.startswith("checkmate ") for line in reinitialized):
            raise RuntimeError(f"search did not finish before isready: {reinitialized!r}")
        result = search(mate)
        if result in ("checkmate none", "checkmate nomate", "checkmate timeout"):
            raise RuntimeError(f"search after isready failed: {result!r}")
        # 小さい表を設定し直しても、同じSolverを再利用できる。
        send("setoption name USI_Hash value 1")
        send("isready")
        read_until("readyok")
        result = search(mate)
        if result in ("checkmate none", "checkmate nomate", "checkmate timeout"):
            raise RuntimeError(f"search after resizing hash failed: {result!r}")
        if solver == "GPSDagOracleCycleExperimental":
            # 小さいグラフ領域では未確定、大きくすると不詰を証明できる局面。
            capacity_case = "9/9/9/9/4r4/1K7/1B2l4/9/k8 w p 1"
            send("setoption name DepthLimit value 50")
            send("setoption name NodesLimit value 5000")
            send("position sfen " + capacity_case)
            send("go mate 5000")
            small = read_until("checkmate ")
            if small[-1] != "checkmate none" or "info string GPS cycle graph limit reached" not in small:
                raise RuntimeError(f"small cycle arena should leave this position unresolved: {small!r}")
            send("setoption name USI_Hash value 8")
            send("isready")
            read_until("readyok")
            if search(capacity_case) != "checkmate nomate":
                raise RuntimeError("cycle search after increasing hash should prove no mate")
            send("setoption name NodesLimit value 0")
            send("setoption name DepthLimit value 0")
            send("setoption name USI_Hash value 1")
            send("isready")
            read_until("readyok")
        # 各GPS設定を同じプロセスで切り替え、詰み・不詰の両方を確認する。
        for other_solver in ("GPSExperimental", "GPSStagedExperimental",
                             "GPSStaged3Experimental", "GPSDagExperimental", "GPSOracleExperimental",
                             "GPSDagOracleExperimental", "GPSDagOracleTreeExperimental", "GPSDagOracleCycleExperimental",
                             "GPSPreciseExperimental"):
            send("setoption name SolverType value " + other_solver)
            send("isready")
            read_until("readyok")
            send("position startpos moves 7g7f")
            send("go mate 5000")
            prior = read_until("checkmate ")
            reason = ("GPS shortest mate search with prior history is unsupported"
                      if other_solver == "GPSPreciseExperimental"
                      else "GPS mate search with prior history is unsupported")
            infos = [line.split() for line in prior if line.startswith("info time ") and "nodes" in line]
            if (prior[-1] != "checkmate none" or "info string " + reason not in prior
                    or not infos or int(infos[-1][infos[-1].index("nodes") + 1]) != 0):
                raise RuntimeError(f"prior history accepted by {other_solver}: {prior!r}")
            result = search(mate)
            if result in ("checkmate none", "checkmate nomate", "checkmate timeout"):
                raise RuntimeError(f"switching to {other_solver} failed: {result!r}")
            for position in ("startpos moves pass", "startpos moves pass 3c3d",
                             "sfen " + mate + " moves pass"):
                send("position " + position)
                send("go mate 5000")
                null_history = read_until("checkmate ")
                if (null_history[-1] != "checkmate none"
                        or "info string GPS mate search with null move history is unsupported" not in null_history
                        or "info time 1 nodes 0 nps 0 hashfull 0 pv" not in null_history):
                    raise RuntimeError(f"null move history accepted by {other_solver}: {null_history!r}")
            if search(mate) in ("checkmate none", "checkmate nomate", "checkmate timeout"):
                raise RuntimeError(f"{other_solver} failed to recover after null move history")
            if search(nomate) != "checkmate nomate":
                raise RuntimeError(f"no-mate after switching to {other_solver} failed")
        # 別のSolverへ戻し、isreadyで再構築できることも確認する。
        send("setoption name SolverType value 32bitNodeSolver")
        send("isready")
        read_until("readyok")
        if search(nomate) != "checkmate nomate":
            raise RuntimeError("switching back to the existing solver failed")
        send("setoption name NodesLimit value 1")
        send("position sfen " + longer)
        send("go mate 5000 nodes 1000")
        old_solver_overridden = read_until("checkmate ")
        if old_solver_overridden[-1] in ("checkmate none", "checkmate nomate", "checkmate timeout"):
            raise RuntimeError(f"existing solver ignored go nodes: {old_solver_overridden!r}")
        send("position sfen " + longer)
        send("go mate 5000 nodes 1")
        if read_until("checkmate ")[-1] != "checkmate none":
            raise RuntimeError("existing solver did not honor go nodes limit")
        send("quit")
        if process.wait(timeout=5) != 0:
            raise RuntimeError(f"engine exited with {process.returncode}")
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()
    print(f"{solver} USI mate, limits, timeout, stop and switching passed")


if __name__ == "__main__":
    choices = {"--staged": "GPSStagedExperimental", "--staged3": "GPSStaged3Experimental",
               "--dag": "GPSDagExperimental", "--oracle": "GPSOracleExperimental",
               "--dag-oracle": "GPSDagOracleExperimental", "--dag-oracle-tree": "GPSDagOracleTreeExperimental",
               "--dag-oracle-cycle": "GPSDagOracleCycleExperimental", "--precise": "GPSPreciseExperimental"}
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in choices):
        raise SystemExit("usage: python gps_mate_engine_smoke.py ENGINE [--staged|--staged3|--dag|--oracle|--dag-oracle|--dag-oracle-tree|--dag-oracle-cycle|--precise]")
    main(sys.argv[1], choices[sys.argv[2]] if len(sys.argv) == 3 else "GPSExperimental")
