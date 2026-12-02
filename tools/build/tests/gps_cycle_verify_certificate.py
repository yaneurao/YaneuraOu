"""Independently check a no-mate graph certificate using cshogi legal moves."""

import argparse
import json
import subprocess
from pathlib import Path


def verify_certificate(certificate, yaneuraou_reference=None):
    import cshogi

    if (not isinstance(certificate, dict) or certificate.get("format") != "gps-nomate-graph-v1"
            or not isinstance(certificate.get("root"), str)
            or not isinstance(certificate.get("positions"), list) or not certificate["positions"]):
        raise ValueError("invalid certificate format")

    def canonical(board):
        return " ".join(board.sfen().split()[:3])

    board = cshogi.Board(certificate["root"])
    if not board.is_ok():
        raise ValueError("invalid root position")
    attacker = board.turn
    root = canonical(board)
    states = set()
    for sfen in certificate["positions"]:
        if not isinstance(sfen, str):
            raise ValueError("invalid position")
        board.set_sfen(sfen)
        if not board.is_ok():
            raise ValueError("invalid certificate position")
        state = canonical(board)
        if state in states:
            raise ValueError("duplicate certificate position")
        states.add(state)
    if root not in states:
        raise ValueError("root missing from certificate")

    for sfen in certificate["positions"]:
        board.set_sfen(sfen)
        attacking = board.turn == attacker
        if not attacking and not board.is_check():
            raise ValueError("defense position is not in check")
        refuting_defense = False
        for move in list(board.legal_moves):
            board.push(move)
            gives_check = board.is_check()
            state = canonical(board)
            board.pop()
            if attacking:
                if gives_check and state not in states:
                    raise ValueError("checking continuation missing from certificate")
            elif not gives_check and state in states:
                refuting_defense = True
        if not attacking and not refuting_defense:
            raise ValueError("no certified non-checking defense")
    if yaneuraou_reference is not None:
        attacker_field = "b" if attacker == cshogi.BLACK else "w"
        data = "".join(f"{sfen}\t{'A' if sfen.split()[1] == attacker_field else 'D'}\n"
                       for sfen in certificate["positions"])
        process = subprocess.run([str(yaneuraou_reference), "graphmoves"], input=data, text=True,
                                 capture_output=True, check=True, timeout=120)
        rows = process.stdout.splitlines()
        if len(rows) != len(certificate["positions"]):
            raise ValueError("invalid YaneuraOu reference output")
        for index, (sfen, row) in enumerate(zip(certificate["positions"], rows)):
            fields = row.split("\t")
            if len(fields) < 3 or fields[0] != str(index) or fields[1] not in ("0", "1") or fields[2] != "1":
                raise ValueError("invalid YaneuraOu reference record")
            attacking = sfen.split()[1] == attacker_field
            if not attacking and fields[1] != "1":
                raise ValueError("YaneuraOu defense position is not in check")
            refuting_defense = False
            seen_moves = set()
            for item in fields[3:]:
                parts = item.split(";", 2)
                if len(parts) != 3 or not parts[0] or parts[0] in seen_moves or parts[1] not in ("0", "1"):
                    raise ValueError("invalid YaneuraOu transition")
                seen_moves.add(parts[0])
                state_fields = parts[2].split()
                if len(state_fields) != 4:
                    raise ValueError("invalid YaneuraOu resulting position")
                state = " ".join(state_fields[:3])
                if attacking:
                    if parts[1] != "1" or state not in states:
                        raise ValueError("YaneuraOu checking continuation missing from certificate")
                elif parts[1] == "0" and state in states:
                    refuting_defense = True
            if not attacking and not refuting_defense:
                raise ValueError("no YaneuraOu certified non-checking defense")
    return len(states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", help="JSON file produced by gps_cycle_certificate.py")
    parser.add_argument("--yaneuraou-reference", help="GPS corpus reference executable")
    args = parser.parse_args()
    certificate = json.loads(Path(args.certificate).read_text(encoding="utf-8"))
    count = verify_certificate(certificate, args.yaneuraou_reference)
    suffix = " cshogi+YaneuraOu" if args.yaneuraou_reference else " cshogi"
    print(f"verified nomate positions={count}{suffix}")


if __name__ == "__main__":
    main()
