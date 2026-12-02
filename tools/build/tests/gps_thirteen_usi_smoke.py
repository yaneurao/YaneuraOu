"""Verify a 13-ply mate with a complete, legally replayed game history."""

import argparse
from pathlib import Path
import re
import subprocess
import threading

import cshogi

try:
    from .gps_verify_history_mate import HistoryVerifier
except ImportError:
    from gps_verify_history_mate import HistoryVerifier


FIXTURE = Path(__file__).with_name("data") / "gps_thirteen_history.tsv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("reference")
    args = parser.parse_args()
    sfen, text = FIXTURE.read_text(encoding="utf-8").strip().split("\t")
    history = text.split()
    if sfen != cshogi.STARTING_SFEN or len(history) != 100:
        raise ValueError("unexpected thirteen-ply history fixture")
    shallow = subprocess.run([args.reference, "historybounded11full", "10000000"],
                             input=sfen + "\t" + text + "\n", capture_output=True, text=True,
                             check=True, timeout=60)
    if shallow.stdout.split("\t")[-1].strip() != "none" or "status=missing-proof" not in shallow.stderr:
        raise RuntimeError("thirteen-ply fixture resolved with an eleven-ply limit")
    reference = subprocess.run([args.reference, "historybounded13full", "10000000"],
                               input=sfen + "\t" + text + "\n", capture_output=True, text=True,
                               check=True, timeout=60)
    fields = reference.stdout.rstrip("\n").split("\t")
    if len(fields) != 4 or fields[0] != "0" or fields[2] != "1":
        raise RuntimeError("invalid direct proof result")
    nodes, moves = int(fields[1]), fields[3].split()
    if len(moves) != 13:
        raise RuntimeError(f"expected thirteen-ply proof: {fields[3]}")
    print(f"direct proof: {nodes} nodes; checking every defense independently", flush=True)
    verifier = HistoryVerifier(sfen, history, 10000000)
    if verifier.verify(moves) != "exact":
        raise RuntimeError("thirteen-ply proof was not independently verified")
    print(f"independently verified nodes: {verifier.nodes}", flush=True)
    dfpn = subprocess.run([args.reference, "historydfpn13solver", "10000000"],
                          input=sfen + "\t" + text + "\n", capture_output=True, text=True,
                          check=True, timeout=60)
    dfpn_fields = dfpn.stdout.rstrip("\n").split("\t")
    if len(dfpn_fields) != 5 or dfpn_fields[2] != "1" or "status=mate" not in dfpn.stderr:
        raise RuntimeError(f"thirteen-ply history df-pn failed: {dfpn.stderr}")
    dfpn_nodes, dfpn_moves = int(dfpn_fields[1]), dfpn_fields[4].split()
    if len(dfpn_moves) != 13 or (dfpn_moves != moves
            and HistoryVerifier(sfen, history, 10000000).verify(dfpn_moves) != "exact"):
        raise RuntimeError(f"history df-pn proof was not independently verified: {dfpn_moves}")
    if dfpn_nodes < 2:
        raise RuntimeError("unexpected history df-pn node count")
    boundary = subprocess.run([args.reference, "historydfpn13solver", str(dfpn_nodes - 1)],
                              input=sfen + "\t" + text + "\n", capture_output=True, text=True,
                              check=True, timeout=60)
    if boundary.stdout.rstrip("\n").split("\t")[-1] != "none":
        raise RuntimeError("history df-pn returned an unverified line at the node limit")
    print(f"history df-pn: {dfpn_nodes} nodes; independently verified proof preserved", flush=True)
    for hint in ("N*6c", "3c4b"):
        hinted = subprocess.run([args.reference, "historybounded13hint", "10000000"],
                                input=sfen + "\t" + text + "\t" + hint + "\n",
                                capture_output=True, text=True, check=True, timeout=60)
        row = hinted.stdout.rstrip("\n").split("\t")
        if len(row) != 4 or row[0] != "0" or row[2] != "1" or "hint-used=1" not in hinted.stderr:
            raise RuntimeError(f"root hint was not applied: {hinted.stderr}")
        result = row[3].split()
        if len(result) != 13:
            raise RuntimeError(f"root hint did not produce a 13-ply proof: {result}")
        if result != moves and HistoryVerifier(sfen, history, 10000000).verify(result) != "exact":
            raise RuntimeError(f"root hint produced an incorrect proof: {result}")
        print(f"hint {hint}: {row[1]} nodes; verified proof preserved", flush=True)
    gps_hint = subprocess.run([args.reference, "historybounded13gpshint", "10000000"],
                              input=sfen + "\t" + text + "\n", capture_output=True, text=True,
                              check=True, timeout=60)
    row = gps_hint.stdout.rstrip("\n").split("\t")
    gps_nodes = re.search(r"\bgps-nodes=(\d+)\b", gps_hint.stderr)
    if (len(row) != 4 or row[0] != "0" or row[2] != "1" or "gps-hint=N*6c" not in gps_hint.stderr
            or "hint-used=1" not in gps_hint.stderr or not gps_nodes or int(gps_nodes.group(1)) > 4096):
        raise RuntimeError(f"GPS hint was not applied: {gps_hint.stderr}")
    gps_moves = row[3].split()
    if len(gps_moves) != 13:
        raise RuntimeError(f"GPS hint did not produce a 13-ply proof: {gps_moves}")
    if gps_moves != moves and HistoryVerifier(sfen, history, 10000000).verify(gps_moves) != "exact":
        raise RuntimeError(f"GPS hint produced an incorrect proof: {gps_moves}")
    print(f"GPS-generated hint: {row[1]} proof nodes; verified proof preserved", flush=True)
    guided = subprocess.run([args.reference, "historyguided13", "10000000"],
                            input=sfen + "\t" + text + "\n", capture_output=True, text=True,
                            check=True, timeout=60)
    row = guided.stdout.rstrip("\n").split("\t")
    stats = re.search(r"gps-nodes=(\d+) hint-used=1 progress=(\d+)", guided.stderr)
    if (len(row) != 4 or row[2] != "1" or not stats or int(row[1]) + int(stats[1]) != int(stats[2])
            or int(stats[2]) > 10000000 or "status=complete" not in guided.stderr):
        raise RuntimeError(f"guided proof failed: {guided.stderr} {row}")
    guided_total = int(stats[2])
    guided_moves = row[3].split()
    if len(guided_moves) != 13 or (guided_moves != moves
            and HistoryVerifier(sfen, history, 10000000).verify(guided_moves) != "exact"):
        raise RuntimeError(f"guided proof was not exact: {guided_moves}")
    print(f"guided proof: {stats[2]} total nodes; verified proof preserved", flush=True)
    # GPS が候補を返せない場合も、履歴付き探索は候補なしで実行される。
    empty = cshogi.STARTING_SFEN + "\t\n"
    no_hint = subprocess.run([args.reference, "historybounded3full", "50000"], input=empty,
                             capture_output=True, text=True, check=True, timeout=60)
    no_gps_move = subprocess.run([args.reference, "historybounded3gpshint", "50000"], input=empty,
                                 capture_output=True, text=True, check=True, timeout=60)
    if (no_gps_move.stdout != no_hint.stdout or "status=missing-proof" not in no_gps_move.stderr
            or "gps-hint=none" not in no_gps_move.stderr or "hint-used=0" not in no_gps_move.stderr):
        raise RuntimeError(f"GPS no-hint fallback failed: {no_gps_move.stderr}")
    for limit in (1, 2, 245, 246, 4096):
        budget = subprocess.run([args.reference, "historybounded13gpsbudget", str(limit)],
                                input=sfen + "\t" + text + "\n", capture_output=True,
                                text=True, check=True, timeout=60)
        row = budget.stdout.rstrip("\n").split("\t")
        gps_nodes = re.search(r"\bgps-nodes=(\d+)\b", budget.stderr)
        if (len(row) != 4 or row[2] != "1" or not gps_nodes
                or int(row[1]) + int(gps_nodes[1]) > limit or row[3] != "none"
                or "status=node-limit" not in budget.stderr):
            raise RuntimeError(f"shared GPS/proof node budget failed at {limit}: {budget.stderr} {row}")
        guided = subprocess.run([args.reference, "historyguided13", str(limit)],
                                input=sfen + "\t" + text + "\n", capture_output=True,
                                text=True, check=True, timeout=60)
        row = guided.stdout.rstrip("\n").split("\t")
        stats = re.search(r"gps-nodes=(\d+) hint-used=[01] progress=(\d+)", guided.stderr)
        if (len(row) != 4 or row[2] != "1" or row[3] != "none" or not stats
                or int(row[1]) + int(stats[1]) != int(stats[2]) or int(stats[2]) > limit
                or "status=node-limit" not in guided.stderr):
            raise RuntimeError(f"guided node budget failed at {limit}: {guided.stderr} {row}")

    process = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(120, process.kill)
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
        raise RuntimeError(f"engine exited waiting for {prefix}: {lines[-8:]}")

    try:
        send("usi")
        read_until("usiok")
        for option in ("NumaPolicy value none", "Threads value 1", "USI_Hash value 8",
                       "SolverType value HistoryProofExperimental"):
            send("setoption name " + option)
        send("isready")
        read_until("readyok")
        send("position startpos moves " + text)
        send("go mate 30000 nodes 10000000")
        if read_until("checkmate ")[-1] != "checkmate none":
            raise RuntimeError("default eleven-ply limit was not applied")
        send("go mate 30000 nodes 1 depth 13")
        limited = read_until("checkmate ")
        if limited[-1] != "checkmate none" or "info string history proof node limit reached" not in limited:
            raise RuntimeError("thirteen-ply node limit was not applied")
        send("go mate 30000 nodes 10000000 depth 13")
        result = read_until("checkmate ")
        if result[-1].split()[1:] != moves:
            raise RuntimeError(f"USI proof differs from the independently verified direct proof: {result[-1]}")
        send("setoption name SolverType value HistoryGuidedExperimental")
        send("isready")
        read_until("readyok")
        send("position startpos moves " + text)
        send("go mate 30000 nodes 10000000")
        if read_until("checkmate ")[-1] != "checkmate none":
            raise RuntimeError("guided default eleven-ply limit was not applied")
        send("go mate 30000 nodes 1 depth 13")
        limited = read_until("checkmate ")
        if limited[-1] != "checkmate none" or "info string history proof node limit reached" not in limited:
            raise RuntimeError(f"guided USI node limit failed: {limited}")
        send("go mate 30000 nodes 10000000 depth 13")
        guided_usi = read_until("checkmate ")
        if guided_usi[-1].split()[1:] != guided_moves:
            raise RuntimeError(f"guided USI proof differs from direct proof: {guided_usi[-1]}")
        info = [line.split() for line in guided_usi if line.startswith("info time ") and "nodes" in line]
        total = int(info[-1][info[-1].index("nodes") + 1]) if info else 0
        if total != guided_total:
            raise RuntimeError(f"guided USI node count differs: {guided_usi}")
        for node_limit, expected in ((total, guided_usi[-1]), (total - 1, "checkmate none")):
            send(f"go mate 30000 nodes {node_limit} depth 13")
            boundary = read_until("checkmate ")
            if boundary[-1] != expected:
                raise RuntimeError(f"guided USI budget boundary {node_limit}: {boundary}")
        send("go mate infinite depth 13")
        send("stop")
        if read_until("checkmate ")[-1] == "checkmate nomate":
            raise RuntimeError("guided stopped search claimed no mate")
        send("go mate 30000 nodes 10000000 depth 13")
        if read_until("checkmate ")[-1] != guided_usi[-1]:
            raise RuntimeError("guided search failed after stop")
        send("setoption name SolverType value HistoryDfpnExperimental")
        send("isready")
        read_until("readyok")
        send("position startpos moves " + text)
        send("go mate 30000 nodes 10000000")
        if read_until("checkmate ")[-1] != "checkmate none":
            raise RuntimeError("history df-pn default eleven-ply limit was not applied")
        send("go mate 30000 nodes 1 depth 13")
        if read_until("checkmate ")[-1] != "checkmate none":
            raise RuntimeError("history df-pn node limit was not applied")
        send("go mate 30000 nodes 10000000 depth 13")
        actual = read_until("checkmate ")
        if actual[-1].split()[1:] != dfpn_moves:
            raise RuntimeError(f"history df-pn USI proof differs from the direct proof: {actual[-1]}")
        send("setoption name SolverType value HistoryGuidedExperimental")
        send("isready")
        read_until("readyok")
        board = cshogi.Board()
        for move in history:
            board.push_usi(move)
        send("position sfen " + board.sfen())
        send("go mate 30000 depth 13")
        if read_until("checkmate ")[-1] != "checkmate none":
            raise RuntimeError("guided solver accepted arbitrary SFEN history")
        send("setoption name SolverType value HistoryGuidedSfenExperimental")
        send("isready")
        read_until("readyok")
        send("position sfen " + board.sfen())
        send("go mate 30000 nodes 10000000 depth 13")
        sfen_result = read_until("checkmate ")[-1].split()[1:]
        if len(sfen_result) != 13 or HistoryVerifier(board.sfen(), [], 10000000).verify(sfen_result) != "exact":
            raise RuntimeError(f"guided SFEN proof was not independently verified: {sfen_result}")
        send("quit")
        if process.wait(timeout=5):
            raise RuntimeError("engine exited with error")
        print("thirteen-ply USI proof and default/node limits passed", flush=True)
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()


if __name__ == "__main__":
    main()
