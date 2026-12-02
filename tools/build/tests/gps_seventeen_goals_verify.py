"""Verify three MateConfig goals and their shared 17-ply node boundaries."""

import argparse
import os
from pathlib import Path
import subprocess

from gps_history_dfpn_compare import check_witness
from gps_shortest_five_verify import legal_move
from gps_verify_history_mate import HistoryVerifier, UNKNOWN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="GPS_ENGINE_INTERFACE_CORPUS executable")
    parser.add_argument("--dfpn-only", action="store_true")
    parser.add_argument("--budget-dependent-order", action="store_true",
                        help="accept an independently verified proof below the unlimited-run node count")
    args = parser.parse_args()
    cases = (Path(__file__).with_name("data") / "gps_seventeen_history.tsv").read_text(encoding="utf-8").splitlines()
    if len(cases) != 1:
        raise ValueError("unexpected fixture count")
    row = cases[0] + "\n"
    sfen, moves = cases[0].split("\t")
    history = moves.split()
    if len(history) != 102:
        raise ValueError("unexpected history length")
    root = HistoryVerifier(sfen, history, 10000000, prune_longer_attacks=True).board.sfen()
    verified_moves, verified_lines = set(), set()

    def run(mode, limit):
        env = dict(os.environ)
        if mode.startswith('historydfpn'):
            env['GPS_CORPUS_HASH_MB'] = '128'
        result = subprocess.run([args.reference, mode, str(limit)], input=row, text=True,
                                capture_output=True, check=True, timeout=120, env=env)
        fields = result.stdout.rstrip("\n").split("\t")
        if len(fields) != 4 or fields[2] != "1" or int(fields[1]) > limit:
            raise RuntimeError(f"{mode} invalid result: {result.stdout} {result.stderr}")
        return int(fields[1]), fields[3].split()

    def check_mate(line):
        if not check_witness(root, line, 17):
            raise RuntimeError(f"illegal or nonmating witness: {line}")
        path = HistoryVerifier(sfen, history, 10000000, prune_longer_attacks=True)
        for token in line:
            move = legal_move(path.board, token)
            if move is None:
                raise RuntimeError("witness move is illegal")
            path.push(move)
            if path.fourfold() is not None:
                raise RuntimeError("witness contains a repetition")
        if line[0] not in verified_moves:
            verifier = HistoryVerifier(sfen, history, 10000000, prune_longer_attacks=True)
            move = legal_move(verifier.board, line[0])
            if move is None:
                raise RuntimeError("proof move is illegal")
            verifier.push(move)
            if verifier.fourfold() is not None:
                raise RuntimeError("proof move repeats")
            answer = verifier.search(16)
            if answer is UNKNOWN or answer is None:
                raise RuntimeError("first move not independently proven to mate")
            verified_moves.add(line[0])

    prefixes = ("historydfpn17",) if args.dfpn_only else ("historyproof17", "historyguided17", "historydfpn17")
    for prefix in prefixes:
        any_nodes, any_line = run(prefix + "any", 10000000)
        if any_line == ["none"] or any_nodes <= 1:
            raise RuntimeError(f"{prefix}: no proven mate")
        check_mate(any_line)
        _, before = run(prefix + "any", any_nodes - 1)
        if before != ["none"]:
            if not args.budget_dependent_order:
                raise RuntimeError(f"{prefix}: result before first proof")
            check_mate(before)
        _, any_boundary = run(prefix + "any", any_nodes)
        if any_boundary != any_line:
            raise RuntimeError(f"{prefix}: first-proof boundary changed")
        _, preferred = run(prefix + "short", any_nodes)
        if not preferred or preferred == ["none"] or preferred[0] != any_line[0]:
            raise RuntimeError(f"{prefix}: prefer-short lost proven move")
        check_mate(preferred)
        _, incomplete = run(prefix + "optimal", any_nodes)
        if incomplete != ["none"]:
            raise RuntimeError(f"{prefix}: claimed optimality before it was proven")
        full_nodes, optimum = run(prefix + "optimal", 10000000)
        if len(optimum) != 17 or full_nodes <= any_nodes:
            raise RuntimeError(f"{prefix}: invalid optimal result")
        if tuple(optimum) not in verified_lines:
            verifier = HistoryVerifier(sfen, history, 10000000, prune_longer_attacks=True)
            if verifier.verify(optimum) != "exact":
                raise RuntimeError(f"{prefix}: optimal line not independently verified")
            verified_lines.add(tuple(optimum))
        _, short_full = run(prefix + "short", 10000000)
        check_mate(short_full)
        print(f"{prefix}: first proof {any_nodes} nodes, optimal {full_nodes}, boundaries passed", flush=True)


if __name__ == "__main__":
    main()
