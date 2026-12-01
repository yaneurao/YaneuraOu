"""Generate sparse artificial positions for pawn-drop candidate comparisons."""

import random
import sys

try:
    import cshogi
except ImportError as exc:
    raise SystemExit("This generator requires the cshogi Python package") from exc


def generate(count, seed):
    rng = random.Random(seed)
    generated = 0
    attempts = 0
    while generated < count and attempts < count * 100:
        attempts += 1
        attack = rng.randrange(2)
        king = rng.randrange(81)
        rank = king % 9
        if (attack == cshogi.BLACK and rank == 8) or (attack == cshogi.WHITE and rank == 0):
            continue
        pieces = [0] * 81
        pieces[king] = cshogi.WKING if attack == cshogi.BLACK else cshogi.BKING
        own_king = rng.choice([i for i in range(81) if not pieces[i]])
        if abs(own_king // 9 - king // 9) <= 1 and abs(own_king % 9 - rank) <= 1:
            continue
        pieces[own_king] = cshogi.BKING if attack == cshogi.BLACK else cshogi.WKING
        for _ in range(rng.randrange(3, 11)):
            file = max(0, min(8, king // 9 + rng.randrange(-3, 4)))
            row = max(0, min(8, rank + rng.randrange(-3, 4)))
            square = file * 9 + row
            if pieces[square]:
                continue
            side = attack if rng.random() < 0.7 else attack ^ 1
            pieces[square] = rng.choice([cshogi.BBISHOP, cshogi.BBISHOP, cshogi.BSILVER,
                                         cshogi.BKNIGHT, cshogi.BLANCE, cshogi.BROOK,
                                         cshogi.BGOLD]) + (16 if side else 0)
        hands = ([0] * 7, [0] * 7)
        hands[attack][cshogi.HPAWN] = 1
        # 駒の総数と行き所のない駒を事前に除く。
        if any(sum(piece in (kind, kind + 16) for piece in pieces) > maximum
               for kind, maximum in ((cshogi.BLANCE, 4), (cshogi.BKNIGHT, 4), (cshogi.BSILVER, 4),
                                     (cshogi.BBISHOP, 2), (cshogi.BROOK, 2), (cshogi.BGOLD, 4))):
            continue
        if any((piece in (2, 3) and square % 9 < (2 if piece == 3 else 1))
               or (piece in (18, 19) and square % 9 > (6 if piece == 19 else 7))
               for square, piece in enumerate(pieces)):
            continue
        turn = "b" if attack == cshogi.BLACK else "w"
        board = cshogi.Board(f"9/9/9/9/9/9/9/9/9 {turn} - 1")
        board.set_pieces(pieces, hands)
        # set_pieces後の状態をSFENから作り直して検査する。
        board = cshogi.Board(board.sfen())
        if board.is_check():
            continue
        other_sfen = board.sfen().split()
        other_sfen[1] = "w" if attack == cshogi.BLACK else "b"
        if cshogi.Board(" ".join(other_sfen)).is_check():
            continue
        print(board.sfen())
        generated += 1
    if generated != count:
        raise RuntimeError(f"generated only {generated} positions in {attempts} attempts")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python gps_pawn_corpus.py COUNT SEED > POSITIONS.sfen")
    count = int(sys.argv[1])
    if count <= 0:
        raise SystemExit("COUNT must be positive")
    generate(count, int(sys.argv[2]))
