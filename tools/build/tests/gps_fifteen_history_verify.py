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
    verifier = HistoryVerifier(sfen, history, args.verifier_nodes)
    answer = verifier.search(15)
    if answer is UNKNOWN:
        print(f"independent verification unresolved after {verifier.nodes} nodes", flush=True)
        return
    if answer is not None:
        raise RuntimeError(f"independent search found mate in {answer} plies")
    print(f"independently confirmed no mate within 15 plies, {verifier.nodes} nodes", flush=True)


if __name__ == "__main__":
    main()
