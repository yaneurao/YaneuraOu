"""Add available hand pieces to checked positions to exercise interposition drops."""

from pathlib import Path
import sys

try:
    import cshogi
except ImportError as exc:
    raise SystemExit("This generator requires the cshogi Python package") from exc


def add_available_hands(board, color):
    kinds = ((cshogi.BPAWN, cshogi.HPAWN, 18), (cshogi.BLANCE, cshogi.HLANCE, 4),
             (cshogi.BKNIGHT, cshogi.HKNIGHT, 4), (cshogi.BSILVER, cshogi.HSILVER, 4),
             (cshogi.BGOLD, cshogi.HGOLD, 4), (cshogi.BBISHOP, cshogi.HBISHOP, 2),
             (cshogi.BROOK, cshogi.HROOK, 2))
    pieces = list(board.pieces)
    hands = [list(hand) for hand in board.pieces_in_hand]
    for piece, hand_index, maximum in kinds:
        total = sum((p & 7) == piece for p in pieces if p) + sum(hand[hand_index] for hand in hands)
        if total < maximum and hands[color][hand_index] == 0:
            hands[color][hand_index] = 1
    board.set_pieces(pieces, tuple(hands))
    return cshogi.Board(board.sfen())


def main(path):
    seen = set()
    for sfen in Path(path).read_text(encoding="utf-8").splitlines():
        board = cshogi.Board(sfen)
        if not board.is_check():
            continue
        board = add_available_hands(board, board.turn)
        if not board.is_ok() or not any(cshogi.move_is_drop(move) for move in board.legal_moves):
            continue
        if board.sfen() not in seen:
            seen.add(board.sfen())
            print(board.sfen())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python gps_escape_drops_corpus.py CHECKED_POSITIONS.sfen > DROPS.sfen")
    main(sys.argv[1])
