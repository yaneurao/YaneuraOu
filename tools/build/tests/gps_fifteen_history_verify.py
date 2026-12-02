"""Compare independent bounded searches from a legal 98-ply game history."""

import argparse
from pathlib import Path
import re
import subprocess

from gps_verify_history_mate import HistoryVerifier, UNKNOWN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="GPS_ENGINE_INTERFACE_CORPUS executable")
    parser.add_argument("--verifier-nodes", type=int, default=10000000)
    args = parser.parse_args()
    if args.verifier_nodes < 1:
        parser.error("--verifier-nodes must be positive")
    fixture = Path(__file__).with_name("data") / "gps_thirteen_history.tsv"
    sfen, moves = fixture.read_text(encoding="utf-8").strip().split("\t")
    history = moves.split()[:98]
    if len(history) != 98:
        raise ValueError("unexpected history fixture")
    row = sfen + "\t" + " ".join(history) + "\n"
    result = subprocess.run([args.reference, "historybounded15full", "10000000"], input=row,
                            text=True, capture_output=True, check=True, timeout=120)
    fields = result.stdout.strip().split("\t")
    if (len(fields) != 4 or fields[2:] != ["1", "none"] or "status=missing-proof" not in result.stderr
            or not re.search(r"\badjudicated=[1-9]\d*\b", result.stderr)):
        raise RuntimeError(f"bounded search did not complete: {result.stdout} {result.stderr}")
    print(f"C++: no mate within 15 plies, {fields[1]} nodes", flush=True)
    for budget in (1000, 10000000):
        trial = subprocess.run([args.reference, "historydfpn15frontier", str(budget)], input=row,
                               text=True, capture_output=True, check=True, timeout=120)
        fields = trial.stdout.strip().split("\t")
        expected = "node-limit" if budget == 1000 else "refuted-within-depth"
        if (len(fields) != 5 or fields[2:] != ["1", "none", "none"]
                or int(fields[1]) > budget or f"status={expected}" not in trial.stderr):
            raise RuntimeError(f"history df-pn {budget}: {trial.stdout} {trial.stderr}")
        print(f"GPS frontier initial values: {expected}, {fields[1]} nodes", flush=True)
    verifier = HistoryVerifier(sfen, history, args.verifier_nodes)
    answer = verifier.search(15)
    if answer is UNKNOWN:
        print(f"independent verification unresolved after {verifier.nodes} nodes", flush=True)
        return
    if answer is not None:
        raise RuntimeError(f"independent search found mate in {answer} plies")
    print(f"independently confirmed no mate within 15 plies, {verifier.nodes} nodes", flush=True)
    # 同じ棋譜の100手目は13手詰め。上限15手でも最善手順を確認する。
    mate_row = sfen + "\t" + moves + "\n"
    mate = subprocess.run([args.reference, "historydfpn15frontier", "10000000"], input=mate_row,
                          text=True, capture_output=True, check=True, timeout=120)
    fields = mate.stdout.strip().split("\t")
    if (len(fields) != 5 or fields[2] != "1" or "status=mate" not in mate.stderr
            or "optimal=1" not in mate.stderr or len(fields[4].split()) != 13):
        raise RuntimeError(f"history df-pn did not return the optimal 13-ply line: {mate.stdout} {mate.stderr}")
    verifier = HistoryVerifier(sfen, moves.split(), args.verifier_nodes)
    verdict = verifier.verify(fields[4].split())
    if verdict == "unresolved":
        print(f"13-ply optimal line unresolved after {verifier.nodes} nodes", flush=True)
        return
    if verdict != "exact":
        raise RuntimeError(f"13-ply optimal line verification failed: {verdict}")
    print(f"13-ply optimal line independently verified, {verifier.nodes} nodes", flush=True)


if __name__ == "__main__":
    main()
