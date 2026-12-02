"""Compare USI and direct GPS solver results on a file of one SFEN per line."""

import argparse
import os
import re
import subprocess
import threading
from pathlib import Path


def main(engine_path, reference_path, corpus_path, mode="default", hash_mb=8):
    if not 1 <= hash_mb <= 1024:
        raise ValueError("hash size must be between 1 and 1024 MiB")
    corpus = Path(corpus_path).read_text(encoding="utf-8").splitlines()
    if not corpus or any(not line.strip() for line in corpus):
        raise ValueError("corpus must contain nonempty SFEN lines")
    command = ([reference_path, mode, "5000", "20000", "20000", str(hash_mb * 1024 * 1024), "256"]
               if mode == "partialdagoraclecheckednodes" else
               [reference_path, mode, "5000", "3000000"] if mode == "partialdagoracletreeelevenstrict" else
               [reference_path, mode, "5000"] if mode != "default" else [reference_path])
    reference_env = dict(os.environ, GPS_CORPUS_HASH_MB=str(hash_mb))
    reference = subprocess.run(command, input="\n".join(corpus) + "\n", env=reference_env,
                               text=True, capture_output=True, timeout=120, check=True)
    rows = [line.split("\t") for line in reference.stdout.splitlines()]
    if len(rows) != len(corpus) or any(len(row) != 4 for row in rows):
        raise RuntimeError("reference returned an invalid number of records")
    oracle_counts = None
    if mode in ("partialboth", "partialdagoracle", "partialdagoracletree", "partialdagoracletreefive", "partialdagoracletreeelevenstrict", "partialdagoraclecheckednodes"):
        diagnostics = [line for line in reference.stderr.splitlines() if line.startswith("line=")]
        pattern = re.compile(r"blocking-attempts=(\d+) blocking-proven=(\d+) "
                             r"grandparent-attempts=(\d+) grandparent-proven=(\d+)")
        matches = [pattern.search(line) for line in diagnostics]
        if len(matches) != len(corpus) or any(match is None for match in matches):
            raise RuntimeError("reference returned invalid oracle diagnostics")
        oracle_counts = [tuple(map(int, match.groups())) for match in matches]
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
                raise RuntimeError(f"engine exited waiting for {prefix}: {lines[-8:]}")
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines

    try:
        send("usi")
        read_until("usiok")
        solver = {"default": "GPSExperimental", "partialsearch": "GPSStagedExperimental",
                  "partial3": "GPSStaged3Experimental", "partialdag": "GPSDagExperimental",
                  "partialboth": "GPSOracleExperimental", "partialdagoracle": "GPSDagOracleExperimental",
                  "partialdagoracletree": "GPSDagOracleTreeExperimental",
                  "partialdagoracletreefive": "GPSDagOracleTreeExperimental",
                  "partialdagoracletreeelevenstrict": "GPSPreciseExperimental",
                  "partialdagoraclecheckednodes": "GPSDagOracleCycleExperimental"}[mode]
        for option in (f"USI_Hash value {hash_mb}", "Threads value 1", "SolverType value " + solver,
                       "DepthLimit value 50", "NodesLimit value 5000", "PvInterval value 0"):
            send("setoption name " + option)
        send("isready")
        read_until("readyok")
        categories = {"mate": 0, "nomate": 0, "none": 0}
        for i, sfen in enumerate(corpus):
            send("position sfen " + sfen)
            send("go mate 5000")
            lines = read_until("checkmate ")
            result = lines[-1][len("checkmate "):]
            infos = [line.split() for line in lines if line.startswith("info time ") and " nodes " in line]
            if not infos:
                raise RuntimeError(f"line {i + 1}: final node count missing")
            nodes = int(infos[-1][infos[-1].index("nodes") + 1])
            ref_index, ref_nodes, restored, ref_result = rows[i]
            if (int(ref_index) != i or restored != "1" or nodes != int(ref_nodes)
                    or result != ref_result.strip()):
                raise RuntimeError(f"line {i + 1}: USI {result!r}/{nodes} differs from "
                                   f"direct {ref_result.strip()!r}/{ref_nodes}; restored={restored}")
            categories[result if result in ("none", "nomate") else "mate"] += 1
        send("quit")
        if process.wait(timeout=5) != 0:
            raise RuntimeError(f"engine exited with {process.returncode}")
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()
    print(f"{len(corpus)} positions matched: {categories}")
    if oracle_counts is not None:
        blocking = sum(counts[1] for counts in oracle_counts)
        grandparent = sum(counts[3] for counts in oracle_counts)
        print(f"oracle proven: blocking={blocking}, grandparent={grandparent}; "
              f"positions with either={sum(bool(counts[1] or counts[3]) for counts in oracle_counts)}")


if __name__ == "__main__":
    choices = {"--staged": "partialsearch", "--staged3": "partial3", "--dag": "partialdag",
               "--oracle": "partialboth", "--dag-oracle": "partialdagoracle",
               "--dag-oracle-tree": "partialdagoracletreefive", "--dag-oracle-cycle": "partialdagoraclecheckednodes",
               "--precise": "partialdagoracletreeelevenstrict"}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("reference")
    parser.add_argument("corpus")
    parser.add_argument("--hash-mb", type=int, default=8, help="hash size in MiB (1 to 1024; default 8)")
    modes = parser.add_mutually_exclusive_group()
    for flag, mode in choices.items():
        modes.add_argument(flag, dest="mode", action="store_const", const=mode)
    parser.set_defaults(mode="default")
    args = parser.parse_args()
    if not 1 <= args.hash_mb <= 1024:
        parser.error("--hash-mb must be between 1 and 1024")
    main(args.engine, args.reference, args.corpus, mode=args.mode, hash_mb=args.hash_mb)
