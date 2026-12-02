"""Verify fourfold-check classification from legal cshogi replay, without its draw shortcut."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cshogi

try:
    from .gps_shortest_five_verify import legal_move
except ImportError:
    from gps_shortest_five_verify import legal_move


def classify(sfen, moves):
    board = cshogi.Board(sfen)
    if not board.is_ok():
        raise ValueError("invalid starting position")
    states = []
    occurrences = defaultdict(list)

    def add_state():
        # SFENの手数は局面の同一性に含めない。
        state = board.sfen().rsplit(" ", 1)[0]
        states.append((state, board.turn, board.is_check()))
        occurrences[state].append(len(states) - 1)
        return occurrences[state]

    add_state()
    for index, token in enumerate(moves):
        move = legal_move(board, token)
        if move is None:
            raise ValueError(f"illegal move {index + 1}: {token}")
        board.push(move)
        matches = add_state()
        if len(matches) == 4:
            if index != len(moves) - 1:
                raise ValueError("history continues after the first fourth occurrence")
            saw = [False, False]
            all_checks = [True, True]
            for _, turn, checked in states[matches[0] + 1:]:
                mover = 1 - turn
                saw[mover] = True
                all_checks[mover] &= checked
            if not all(saw):
                raise ValueError("fourfold interval does not contain both sides")
            check = ("both" if all(all_checks) else "black-only" if all_checks[0]
                     else "white-only" if all_checks[1] else "neither")
            return check, board.turn, board.is_draw()
    raise ValueError("history does not reach a fourth occurrence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("histories", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    histories = args.histories.read_text(encoding="utf-8").splitlines()
    results = args.results.read_text(encoding="utf-8").splitlines()
    if not histories or len(histories) != len(results):
        raise ValueError("histories and results must have the same nonzero number of lines")
    counts = Counter()
    for index, (history, result) in enumerate(zip(histories, results)):
        fields = history.split("\t")
        output = result.split("\t")
        if len(fields) != 2 or len(output) != 5 or output[0] != str(index) or output[1] != "fourfold":
            raise ValueError(f"line {index + 1}: invalid input or classification result")
        check, turn, cshogi_result = classify(fields[0], fields[1].split())
        side = "black" if turn == cshogi.BLACK else "white"
        expected = None
        if check == "neither":
            expected = "draw"
        elif check in ("black-only", "white-only"):
            offender = "black" if check == "black-only" else "white"
            expected = "lose" if offender == side else "win"
        if output[2] != check or output[4] != side or (expected and output[3] != expected):
            raise ValueError(f"line {index + 1}: history disagrees with classification: {result}")
        counts[check] += 1
        cshogi_expected = {"draw": cshogi.REPETITION_DRAW, "win": cshogi.REPETITION_WIN,
                           "lose": cshogi.REPETITION_LOSE}.get(expected)
        if cshogi_expected is not None and cshogi_result != cshogi_expected:
            counts["cshogi-shortcut-differs"] += 1
    print(" ".join(f"{key}={value}" for key, value in sorted(counts.items())))


if __name__ == "__main__":
    main()
