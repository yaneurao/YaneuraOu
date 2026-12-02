"""Check the corpus adapter's long-history boundary against legal replay."""

import argparse
from pathlib import Path
import subprocess

import cshogi

from gps_verify_history_mate import HistoryVerifier


def invoke(binary, moves):
    row = cshogi.STARTING_SFEN + "\t" + " ".join(moves) + "\n"
    return subprocess.run([binary, "historydfpn15frontier", "50000"], input=row, text=True,
                          capture_output=True, check=False, timeout=60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="GPS_ENGINE_INTERFACE_CORPUS executable")
    args = parser.parse_args()
    data = Path(__file__).with_name("data")
    moves259 = (data / "gps_startpos_259.moves").read_text(encoding="utf-8").split()
    moves513 = (data / "gps_startpos_513.moves").read_text(encoding="utf-8").split()
    if len(moves259) != 259 or len(moves513) != 513:
        raise ValueError("unexpected fixture lengths")

    result = invoke(args.reference, moves259)
    fields = result.stdout.rstrip("\n").split("\t")
    if (result.returncode or len(fields) != 5 or fields[2] != "1" or "status=mate" not in result.stderr
            or len(fields[4].split()) != 1):
        raise RuntimeError(f"259-ply mate: {result.stdout} {result.stderr}")
    verifier = HistoryVerifier(cshogi.STARTING_SFEN, moves259, 1000)
    if verifier.verify(fields[4].split()) != "exact":
        raise RuntimeError("259-ply mate was not independently verified")
    print("259-ply history: one-ply mate independently verified", flush=True)

    result = invoke(args.reference, moves513[:512])
    fields = result.stdout.rstrip("\n").split("\t")
    if (result.returncode or len(fields) != 5 or fields[2:] != ["1", "none", "none"]
            or "status=refuted-within-depth" not in result.stderr):
        raise RuntimeError(f"512-ply boundary: {result.stdout} {result.stderr}")
    verifier = HistoryVerifier(cshogi.STARTING_SFEN, moves513[:512], 1000)
    if verifier.search(15) is not None:
        raise RuntimeError("512-ply refutation was not independently verified")
    print("512-ply history: bounded refutation independently verified", flush=True)

    result = invoke(args.reference, moves513)
    if result.returncode == 0 or result.stdout or "history exceeds limit" not in result.stderr:
        raise RuntimeError(f"513-ply history was not rejected: {result.stdout} {result.stderr}")
    print("513-ply history rejected", flush=True)


if __name__ == "__main__":
    main()
