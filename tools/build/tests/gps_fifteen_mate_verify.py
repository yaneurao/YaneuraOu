"""Verify a 15-ply mate reached by two legal moves from a sampled problem."""

import argparse
from pathlib import Path
import subprocess

import cshogi

from gps_verify_history_mate import HistoryVerifier


def run(binary, mode, limit, row):
    result = subprocess.run([binary, mode, str(limit)], input=row, text=True,
                            capture_output=True, check=True, timeout=120)
    return result.stdout.rstrip("\n").split("\t"), result.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="GPS_ENGINE_INTERFACE_CORPUS executable")
    args = parser.parse_args()
    # 最初の2局面は指定問題集から、3局面目は平手の102手履歴から作る。
    fixture = Path(__file__).with_name("data") / "gps_fifteen_history.tsv"
    rows = fixture.read_text(encoding="utf-8").splitlines()
    if len(rows) != 3:
        raise ValueError("unexpected fixture count")
    for index, source in enumerate(rows, 1):
        verify_case(args.reference, source + "\n", index)


def verify_case(reference, row, index):
    print(f"fixture {index}", flush=True)
    sfen, text = row.strip().split("\t")
    history = text.split()
    if len(history) != (102 if index == 3 else 2) or (index == 3 and sfen != cshogi.STARTING_SFEN):
        raise ValueError("unexpected history fixture")

    fields, log = run(reference, "historybounded13full", 10000000, row)
    if len(fields) != 4 or fields[2:] != ["1", "none"] or "status=missing-proof" not in log:
        raise RuntimeError(f"13-ply bounded search did not complete: {fields} {log}")
    print(f"no mate within 13 plies: {fields[1]} nodes", flush=True)

    fields, log = run(reference, "historydfpn15frontier", 10000000, row)
    if (len(fields) != 5 or fields[2] != "1" or "status=mate" not in log
            or "optimal=1" not in log or len(fields[4].split()) != 15):
        raise RuntimeError(f"15-ply search did not return an optimal line: {fields} {log}")
    nodes, line = int(fields[1]), fields[4].split()
    verifier = HistoryVerifier(sfen, history, 10000000)
    verdict = verifier.verify(line)
    if verdict != "exact":
        raise RuntimeError(f"independent verification did not prove optimality: {verdict}")
    print(f"15-ply optimal line: {nodes} search nodes; independently verified {verifier.nodes} nodes", flush=True)

    fields, log = run(reference, "historydfpn15frontier", nodes - 1, row)
    if len(fields) != 5 or fields[2] != "1" or fields[4].strip() != "none":
        raise RuntimeError(f"optimal line returned below its node limit: {fields} {log}")
    print("node limit prevents an unverified optimal line", flush=True)


if __name__ == "__main__":
    main()
