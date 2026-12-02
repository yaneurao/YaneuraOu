"""Verify the startpos history proof emitted by the mate-engine instance smoke test."""

import argparse
import subprocess

import cshogi

try:
    from .gps_verify_history_mate import HistoryVerifier
except ImportError:
    from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    args = parser.parse_args()
    result = subprocess.run([args.binary], check=True, text=True, capture_output=True, timeout=120)
    for input_key, proof_key, history_length, mate_length in (
        ("GPS_HISTORY_INPUT ", "GPS_HISTORY_THREE ", 83, 3),
        ("GPS_HISTORY_FIVE_INPUT ", "GPS_HISTORY_FIVE ", 81, 5),
    ):
        histories = [line[len(input_key):] for line in result.stdout.splitlines() if line.startswith(input_key)]
        lines = [line[len(proof_key):] for line in result.stdout.splitlines() if line.startswith(proof_key)]
        if len(histories) != 1 or len(lines) != 1:
            raise SystemExit("missing or duplicate startpos history proof")
        history, moves = histories[0].split(), lines[0].split()
        if len(history) != history_length or len(moves) != mate_length:
            raise SystemExit("unexpected history or proof length")
        verifier = HistoryVerifier(cshogi.STARTING_SFEN, history, 1000000)
        status = verifier.verify(moves)
        if status != "exact":
            raise SystemExit(f"startpos history proof was {status}: {lines[0]}")
        print(f"startpos history: {history_length} plies, exact {mate_length}-ply proof: "
              f"{lines[0]}, verified nodes: {verifier.nodes}")


if __name__ == "__main__":
    main()
