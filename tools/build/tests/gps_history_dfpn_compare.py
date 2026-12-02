"""Compare the short history-dfpn prototype against bounded full-width proofs."""

import argparse
from collections import Counter
from pathlib import Path
import re
import random
import subprocess

import cshogi

try:
    from .gps_verify_history_mate import HistoryVerifier, UNKNOWN
    from .gps_shortest_five_verify import legal_move
except ImportError:
    from gps_verify_history_mate import HistoryVerifier, UNKNOWN
    from gps_shortest_five_verify import legal_move


def check_witness(position, moves, max_plies):
    if not moves or len(moves) % 2 == 0 or len(moves) > max_plies:
        return False
    board = cshogi.Board(position)
    for index, token in enumerate(moves):
        move = legal_move(board, token)
        if move is None:
            return False
        board.push(move)
        if index % 2 == 0 and not board.is_check():
            return False
    return board.is_check() and not list(board.legal_moves)


def run(binary, mode, positions, nodes):
    result = subprocess.run([binary, mode, str(nodes)], input="".join(p + "\t\n" for p in positions),
                            text=True, capture_output=True, check=True, timeout=300)
    rows = result.stdout.splitlines()
    logs = result.stderr.splitlines()
    if len(rows) != len(positions) or len(logs) != len(positions):
        raise ValueError(f"unexpected output count for {mode}")
    parsed = []
    for index, (row, log) in enumerate(zip(rows, logs)):
        fields = row.split("\t")
        status = re.match(r"line=(\d+).*?status=([\w-]+)", log)
        expected_fields = 5 if mode.startswith("historydfpn") else 4
        if (len(fields) != expected_fields or fields[0] != str(index) or fields[2] != "1" or not status
                or int(status[1]) != index + 1 or int(fields[1]) > nodes):
            raise ValueError(f"invalid {mode} result: {row!r} {log!r}")
        parsed.append((status[2], fields[3].split(), fields[4].split() if expected_fields == 5 else []))
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--nodes", type=int, default=50000)
    parser.add_argument("--verify-nodes", type=int, default=1000000)
    parser.add_argument("--playout-count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--refine", action="store_true", help="refine proved mates with remaining nodes")
    parser.add_argument("--plies", type=int, nargs="+", choices=(3, 5, 7, 9, 11), default=(3, 5, 7))
    args = parser.parse_args()
    if min(args.count, args.nodes, args.verify_nodes) < 1 or args.playout_count < 0:
        parser.error("limits must be positive")
    for plies in args.plies:
        positions = (args.corpus / f"mate{plies}.sfen").read_text(encoding="utf-8").splitlines()[:args.count]
        if len(positions) != args.count:
            raise ValueError("not enough positions")
        reference = run(args.binary, f"historybounded{plies}full", positions, args.nodes)
        mode = f"historydfpn{plies}" + ("refine" if args.refine and plies in (5, 7, 9, 11) else "")
        prototype = run(args.binary, mode, positions, args.nodes)
        counts, witness_checks, verified, longer, optimal_count = Counter(), Counter(), 0, 0, 0
        for index, (position, (ref_status, moves, _), (status, prototype_moves, optimal)) in enumerate(zip(positions, reference, prototype)):
            if status == "mate":
                if not check_witness(position, prototype_moves, plies):
                    raise ValueError(f"invalid prototype witness at line {index + 1}: {prototype_moves}")
                verifier = HistoryVerifier(position, [], args.verify_nodes)
                verifier.push(legal_move(verifier.board, prototype_moves[0]))
                forced = verifier.search(plies - 1)
                if forced is UNKNOWN or forced is None:
                    raise ValueError(f"prototype first move not independently verified at line {index + 1}")
                check = HistoryVerifier(position, [], args.verify_nodes).verify(prototype_moves)
                if check not in ("exact", "not-optimal"):
                    raise ValueError(f"prototype witness verification was {check} at line {index + 1}")
                witness_checks[check] += 1
            elif prototype_moves != ["none"]:
                raise ValueError(f"unresolved prototype returned a witness at line {index + 1}")
            if optimal != ["none"]:
                if status != "mate" or HistoryVerifier(position, [], args.verify_nodes).verify(optimal) != "exact":
                    raise ValueError(f"incorrect certified optimal line at line {index + 1}: {optimal}")
                optimal_count += 1
            if ref_status == "complete":
                if HistoryVerifier(position, [], args.verify_nodes).verify(moves) != "exact":
                    raise ValueError(f"reference line {index + 1} is not independently verified")
                verified += 1
                if status == "refuted-within-depth":
                    raise ValueError(f"prototype refuted a verified mate at line {index + 1}")
                if status == "mate":
                    if len(prototype_moves) < len(moves):
                        raise ValueError(f"witness shorter than verified shortest mate at line {index + 1}")
                    longer += len(prototype_moves) > len(moves)
            elif ref_status == "missing-proof":
                if status == "mate":
                    raise ValueError(f"prototype found a mate absent from full-width search at line {index + 1}")
            elif status in ("mate", "refuted-within-depth"):
                independent = HistoryVerifier(position, [], args.verify_nodes).search(plies)
                if independent is UNKNOWN or (status == "mate") != (independent is not None):
                    raise ValueError(f"reference unresolved and independent result differs at line {index + 1}")
            if status not in ("mate", "refuted-within-depth", "unknown", "node-limit", "tree-limit"):
                raise ValueError(f"unexpected prototype status {status} at line {index + 1}")
            counts[status] += 1
        print(f"mate{plies}: reference verified={verified}/{len(positions)} prototype={dict(sorted(counts.items()))} "
              f"witness_verification={dict(sorted(witness_checks.items()))} longer_witnesses={longer} "
              f"certified_optimal={optimal_count}", flush=True)
    rng = random.Random(args.seed)
    positions = []
    while len(positions) < args.playout_count:
        board = cshogi.Board()
        for _ in range(rng.randrange(8, 61)):
            moves = list(board.legal_moves)
            if not moves or board.is_game_over():
                break
            board.push(rng.choice(moves))
        if not board.is_game_over():
            positions.append(board.sfen())
    if positions:
        reference = run(args.binary, "historybounded3full", positions, args.nodes)
        prototype = run(args.binary, "historydfpn3", positions, args.nodes)
        counts = Counter()
        for index, (position, (ref_status, moves, _), (status, prototype_moves, optimal)) in enumerate(zip(positions, reference, prototype)):
            if status == "mate":
                if not check_witness(position, prototype_moves, 3):
                    raise ValueError(f"invalid playout witness at line {index + 1}")
            elif prototype_moves != ["none"]:
                raise ValueError(f"unresolved playout returned a witness at line {index + 1}")
            if optimal != ["none"] and (status != "mate"
                                        or HistoryVerifier(position, [], args.verify_nodes).verify(optimal) != "exact"):
                raise ValueError(f"invalid certified playout line at line {index + 1}")
            verifier = HistoryVerifier(position, [], args.verify_nodes)
            if ref_status == "complete":
                if verifier.verify(moves) != "exact" or status == "refuted-within-depth":
                    raise ValueError(f"playout mate disagreement at line {index + 1}")
            elif ref_status == "missing-proof":
                independent = verifier.search(3)
                if independent is UNKNOWN or independent is not None or status == "mate":
                    raise ValueError(f"playout bounded result disagreement at line {index + 1}")
            elif status in ("mate", "refuted-within-depth"):
                raise ValueError(f"playout reference unresolved at line {index + 1}")
            if status not in ("mate", "refuted-within-depth", "unknown", "node-limit", "tree-limit"):
                raise ValueError(f"unexpected playout status {status} at line {index + 1}")
            counts[status] += 1
        print(f"legal playouts depth3 count={len(positions)} seed={args.seed} "
              f"prototype={dict(sorted(counts.items()))}", flush=True)


if __name__ == "__main__":
    main()
