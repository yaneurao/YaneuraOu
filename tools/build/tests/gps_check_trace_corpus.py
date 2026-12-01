"""Build one-ply traces for every legal checking move in a SFEN corpus."""

from pathlib import Path
import sys

try:
    import cshogi
except ImportError as exc:
    raise SystemExit("This generator requires the cshogi Python package") from exc


def main(path):
    for sfen in Path(path).read_text(encoding="utf-8").splitlines():
        board = cshogi.Board(sfen)
        for move in list(board.legal_moves):
            token = cshogi.move_to_usi(move)
            board.push(move)
            gives_check = board.is_check()
            board.pop()
            if gives_check:
                print(sfen + "\t" + token)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python gps_check_trace_corpus.py POSITIONS.sfen > TRACES.tsv")
    main(sys.argv[1])
