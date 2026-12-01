"""Build one-ply traces for every legal checking move in a SFEN corpus."""

from pathlib import Path
import sys
from gps_escape_drops_corpus import add_available_hands

try:
    import cshogi
except ImportError as exc:
    raise SystemExit("This generator requires the cshogi Python package") from exc


def main(path, defender_hands=False):
    for sfen in Path(path).read_text(encoding="utf-8").splitlines():
        board = cshogi.Board(sfen)
        if defender_hands:
            board = add_available_hands(board, board.turn ^ 1)
            sfen = board.sfen()
            if not board.is_ok():
                continue
        for move in list(board.legal_moves):
            token = cshogi.move_to_usi(move)
            board.push(move)
            gives_check = board.is_check()
            board.pop()
            if gives_check:
                print(sfen + "\t" + token)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--defender-hands"):
        raise SystemExit("usage: python gps_check_trace_corpus.py POSITIONS.sfen [--defender-hands] > TRACES.tsv")
    main(sys.argv[1], defender_hands=len(sys.argv) == 3)
