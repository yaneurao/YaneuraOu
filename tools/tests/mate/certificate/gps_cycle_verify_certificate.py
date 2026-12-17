"""Independently check a no-mate graph certificate using cshogi legal moves."""

import argparse
import json
from pathlib import Path


def structural_problem(board):
    """Check necessary board conditions; this does not prove reachability or legality."""
    import cshogi

    kings = [0, 0]
    pawns = [set(), set()]
    counts = [0] * 8
    for square, piece in enumerate(board.pieces):
        if not piece:
            continue
        color = piece >> 4
        kind = piece & 15
        if color not in (cshogi.BLACK, cshogi.WHITE) or not cshogi.BPAWN <= kind <= cshogi.BPROM_ROOK:
            return "unsupported-piece"
        if kind == cshogi.BKING:
            kings[color] += 1
            continue
        counts[kind & 7] += 1
        file, rank = divmod(square, 9)
        if kind == cshogi.BPAWN:
            if file in pawns[color]:
                return "double-pawn"
            pawns[color].add(file)
        relative_rank = rank if color == cshogi.BLACK else 8 - rank
        if (kind in (cshogi.BPAWN, cshogi.BLANCE) and relative_rank == 0
                or kind == cshogi.BKNIGHT and relative_rank <= 1):
            return "dead-piece"
    if not all(kings):
        return "missing-king"
    if kings != [1, 1]:
        return "extra-king"
    hand_kinds = (cshogi.BPAWN, cshogi.BLANCE, cshogi.BKNIGHT, cshogi.BSILVER,
                  cshogi.BGOLD, cshogi.BBISHOP, cshogi.BROOK)
    for hand in board.pieces_in_hand:
        for kind, count in zip(hand_kinds, hand):
            counts[kind] += count
    maximum = (0, 18, 4, 4, 4, 2, 2, 4)
    if any(counts[kind] > maximum[kind] for kind in range(1, 8)):
        return "too-many-pieces"
    # The existing board.is_ok() check rejects the opponent being in check.
    return None


def verify_certificate(certificate, require_structural=False):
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
        if require_structural:
            problem = structural_problem(board)
            if problem:
                raise ValueError(f"certificate position fails structural check: {problem}")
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
    parser.add_argument("certificate", type=Path)
    parser.add_argument("--require-structural", action="store_true")
    args = parser.parse_args()
    certificate = json.loads(args.certificate.read_text(encoding="utf-8"))
    print(f"verified nomate positions={verify_certificate(certificate, args.require_structural)}")


if __name__ == "__main__":
    main()
