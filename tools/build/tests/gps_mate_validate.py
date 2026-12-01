"""Check GPS mate lines and selected defenses with cshogi and a separate df-pn executable."""

import subprocess
import sys
from pathlib import Path

try:
    import cshogi
except ImportError as exc:
    raise SystemExit("This validation requires the cshogi Python package") from exc


def main(corpus_path, result_path, reference_path, all_checks=False):
    positions = Path(corpus_path).read_text(encoding="utf-8").splitlines()
    results = [line.split("\t") for line in Path(result_path).read_text(encoding="utf-8").splitlines()]
    if not positions or len(positions) != len(results):
        raise ValueError("corpus and result files must have the same nonzero number of lines")
    defenses = []
    failures = []
    mate_count = immediate = 0
    for index, (sfen, row) in enumerate(zip(positions, results)):
        if len(row) != 4 or row[0] != str(index) or row[2] != "1":
            raise ValueError(f"invalid GPS result on line {index + 1}")
        text = row[3].strip()
        if text in ("none", "nomate"):
            continue
        moves = text.split()
        if not moves:
            raise ValueError(f"empty GPS result on line {index + 1}")
        mate_count += 1
        board = cshogi.Board(sfen)
        attack = board.turn
        valid = True
        for ply, token in enumerate(moves):
            legal = {cshogi.move_to_usi(move): move for move in board.legal_moves}
            if token not in legal:
                failures.append(f"line {index + 1}: illegal move {token} at ply {ply + 1}")
                valid = False
                break
            board.push(legal[token])
            if ply % 2 == 0 and not board.is_check():
                failures.append(f"line {index + 1}: move {token} is not check")
                valid = False
                break
        if valid and (board.turn == attack or not board.is_check() or list(board.legal_moves)):
            failures.append(f"line {index + 1}: line does not finish in checkmate")
            valid = False
        if not valid:
            continue
        # 指定された王手に対する各合法応手の先を、独立した探索器へ渡す。
        board = cshogi.Board(sfen)
        for ply, token in enumerate(moves):
            legal = {cshogi.move_to_usi(move): move for move in board.legal_moves}
            board.push(legal[token])
            if ply % 2 or (ply and not all_checks):
                continue
            replies = list(board.legal_moves)
            if ply == 0 and not replies:
                immediate += 1
            for reply in replies:
                board.push(reply)
                defenses.append((index + 1, ply + 1, cshogi.move_to_usi(reply), board.sfen()))
                board.pop()
    confirmed = unknown = 0
    if defenses:
        data = "".join(sfen + "\n" for _, _, _, sfen in defenses)
        reference = subprocess.run([reference_path], input=data, text=True, capture_output=True,
                                   timeout=120, check=True)
        rows = [line.split() for line in reference.stdout.splitlines()]
        if len(rows) != len(defenses):
            raise RuntimeError("reference returned an invalid number of results")
        for (line, ply, reply, _), row in zip(defenses, rows):
            if len(row) != 2 or row[0] not in ("0", "1", "2") or int(row[1]) < 0:
                raise ValueError(f"invalid reference result for line {line}, ply {ply}, defense {reply}")
            if row[0] == "1":
                confirmed += 1
            elif row[0] == "0":
                unknown += 1
            else:
                failures.append(f"line {line}: reference reports no-mate after {reply} at check ply {ply}")
    for failure in failures:
        print(failure)
    print(f"mates={mate_count} immediate={immediate} defenses={len(defenses)} "
          f"confirmed={confirmed} unknown={unknown} conflicts={len(failures)}")
    if failures:
        raise SystemExit(1)
    if unknown:
        raise SystemExit(2)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5) or (len(sys.argv) == 5 and sys.argv[4] != "--all-checks"):
        raise SystemExit("usage: python gps_mate_validate.py CORPUS GPS_RESULTS REFERENCE [--all-checks]")
    main(*sys.argv[1:4], all_checks=len(sys.argv) == 5)
