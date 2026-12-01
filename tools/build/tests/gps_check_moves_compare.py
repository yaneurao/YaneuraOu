"""Compare GPS checking or escape moves with cshogi's legal move generation."""

import subprocess
import sys
from pathlib import Path

try:
    import cshogi
except ImportError as exc:
    raise SystemExit("This comparison requires the cshogi Python package") from exc


def main(corpus_path, executable, mode="checks"):
    positions = Path(corpus_path).read_text(encoding="utf-8").splitlines()
    if not positions:
        raise ValueError("the corpus must not be empty")
    result = subprocess.run([executable, mode], input="\n".join(positions) + "\n",
                            text=True, capture_output=True, check=True, timeout=120)
    rows = result.stdout.splitlines()
    if len(rows) != len(positions):
        raise ValueError("unexpected number of results from GPS")
    failures = []
    total = in_check = 0
    for index, (sfen, row) in enumerate(zip(positions, rows)):
        fields = row.split("\t")
        if len(fields) != 4 or fields[0] != str(index) or fields[1] not in ("0", "1") or fields[2] != "1":
            raise ValueError(f"invalid GPS result on line {index + 1}")
        moves = fields[3].split()
        if len(moves) != len(set(moves)):
            failures.append(f"line {index + 1}: duplicate GPS move")
        board = cshogi.Board(sfen)
        checked = bool(board.is_check())
        in_check += checked
        if mode == "escapes" and int(fields[1]) != checked:
            failures.append(f"line {index + 1}: check status differs")
        expected = set()
        if mode == "escapes":
            if checked:
                expected = {cshogi.move_to_usi(move) for move in board.legal_moves}
        else:
            for move in list(board.legal_moves):
                board.push(move)
                if board.is_check():
                    expected.add(cshogi.move_to_usi(move))
                board.pop()
        actual = set(moves)
        total += len(expected)
        if actual != expected:
            failures.append(f"line {index + 1}: missing={sorted(expected - actual)} extra={sorted(actual - expected)}")
    for failure in failures:
        print(failure)
    print(f"positions={len(positions)} in_check={in_check} {mode}={total} conflicts={len(failures)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or (len(sys.argv) == 4 and sys.argv[3] != "--escapes"):
        raise SystemExit("usage: python gps_check_moves_compare.py POSITIONS.sfen GPS_REFERENCE [--escapes]")
    main(*sys.argv[1:3], mode="escapes" if len(sys.argv) == 4 else "checks")
