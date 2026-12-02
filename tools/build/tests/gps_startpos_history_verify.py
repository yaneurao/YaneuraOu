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
    histories = [line.removeprefix("GPS_HISTORY_INPUT ") for line in result.stdout.splitlines()
                 if line.startswith("GPS_HISTORY_INPUT ")]
    lines = [line.removeprefix("GPS_HISTORY_THREE ") for line in result.stdout.splitlines()
             if line.startswith("GPS_HISTORY_THREE ")]
    if len(histories) != 1 or len(lines) != 1:
        raise SystemExit("missing or duplicate startpos history proof")
    history = histories[0].split()
    if len(history) != 83:
        raise SystemExit(f"unexpected history length: {len(history)}")
    verifier = HistoryVerifier(cshogi.STARTING_SFEN, history, 1000000)
    status = verifier.verify(lines[0].split())
    if status != "exact":
        raise SystemExit(f"startpos history proof was {status}: {lines[0]}")
    print(f"startpos history: 83 plies, exact three-ply proof: {lines[0]}, verified nodes: {verifier.nodes}")


if __name__ == "__main__":
    main()
