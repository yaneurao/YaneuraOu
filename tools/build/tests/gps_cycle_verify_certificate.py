"""Independently check a no-mate graph certificate using cshogi legal moves."""

import argparse
import json
from pathlib import Path


def verify_certificate(certificate):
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
    return len(states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", help="JSON file produced by gps_cycle_certificate.py")
    args = parser.parse_args()
    certificate = json.loads(Path(args.certificate).read_text(encoding="utf-8"))
    count = verify_certificate(certificate)
    print(f"verified nomate positions={count}")


if __name__ == "__main__":
    main()
