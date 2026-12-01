"""Generate reproducible legal move traces for piece-number comparison."""

from collections import Counter
import random
import sys

try:
    import cshogi
except ImportError as exc:
    raise SystemExit("This generator requires the cshogi Python package") from exc


def main(games, plies, seed):
    if games <= 0 or plies < 0:
        raise ValueError("GAMES must be positive and PLIES must be nonnegative")
    rng = random.Random(seed)
    counts = Counter()
    promoted = {cshogi.PROM_PAWN, cshogi.PROM_LANCE, cshogi.PROM_KNIGHT,
                cshogi.PROM_SILVER, cshogi.PROM_BISHOP, cshogi.PROM_ROOK}
    for _ in range(games):
        board = cshogi.Board()
        initial = board.sfen()
        moves = []
        for _ in range(plies):
            legal = list(board.legal_moves)
            if not legal:
                break
            move = rng.choice(legal)
            moves.append(cshogi.move_to_usi(move))
            counts["moves"] += 1
            counts["drops"] += bool(cshogi.move_is_drop(move))
            counts["promotions"] += bool(cshogi.move_is_promotion(move))
            counts["captures"] += bool(cshogi.move_cap(move))
            counts["promoted_captures"] += board.piece_type(cshogi.move_to(move)) in promoted
            board.push(move)
        print(initial + "\t" + " ".join(moves))
    print(" ".join(f"{key}={counts[key]}" for key in
                   ("moves", "drops", "promotions", "captures", "promoted_captures")), file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: python gps_numbers_trace_corpus.py GAMES PLIES SEED > TRACES.tsv")
    main(*(int(value) for value in sys.argv[1:]))
