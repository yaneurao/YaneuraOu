"""Ensure GPS line hints never replace history-aware proof of a repetition."""

import argparse
from pathlib import Path
import re
import subprocess

from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="GPS_ENGINE_INTERFACE_CORPUS executable")
    args = parser.parse_args()
    cases = (Path(__file__).with_name("data") / "gps_history_sensitive_sfen.tsv").read_text(encoding="utf-8").splitlines()
    if len(cases) != 5:
        raise ValueError("unexpected fixture count")
    max_hints = 0
    for index, case in enumerate(cases, 1):
        sfen, moves, _ = case.split("\t")
        verifier = HistoryVerifier(sfen, moves.split(), 1000000)
        if verifier.search(7) is not None:
            raise RuntimeError(f"case {index}: bounded refutation not independently verified")
        row = sfen + "\t" + moves + "\n"
        result = subprocess.run([args.reference, "historyguided7", "1000000"], input=row, text=True,
                                capture_output=True, check=True, timeout=120)
        fields = result.stdout.rstrip("\n").split("\t")
        hints = re.search(r"\bline-hints=(\d+)\b", result.stderr)
        if (len(fields) != 4 or fields[2:] != ["1", "none"] or "status=missing-proof" not in result.stderr
                or not hints or int(hints[1]) == 0):
            raise RuntimeError(f"case {index}: GPS hint not handled safely: {result.stdout} {result.stderr}")
        max_hints = max(max_hints, int(hints[1]))
        print(f"case {index}: refuted with {hints[1]} GPS line ordering changes", flush=True)
    if max_hints < 2:
        raise RuntimeError("no GPS line ordering change beyond the root was observed")


if __name__ == "__main__":
    main()
