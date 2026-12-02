"""Compare GPS checking-move estimates with the cshogi OSL-based implementation."""

import subprocess
import sys
from pathlib import Path

import cshogi

from tools.build.tests.gps_cycle_verify_certificate import structural_problem


def main(corpus, gps, reference):
    positions = Path(corpus).read_text(encoding="utf-8").splitlines()
    if not positions or any(not sfen.strip() for sfen in positions):
        raise ValueError("corpus must contain nonempty SFEN lines")
    inputs = []
    accepted = 0
    for sfen in positions:
        board = cshogi.Board(sfen)
        if not board.is_ok() or structural_problem(board):
            continue
        accepted += 1
        for move in board.legal_moves:
            board.push(move)
            checking = board.is_check()
            board.pop()
            if checking:
                inputs.append(f"{sfen}\t{cshogi.move_to_usi(move)}")
    if not inputs:
        raise ValueError("no legal checking moves in corpus")
    data = "\n".join(inputs) + "\n"
    outputs = []
    for program in (gps, reference):
        result = subprocess.run([program, "estimate"], input=data, text=True, capture_output=True,
                                check=True, timeout=120)
        lines = result.stdout.splitlines()
        if len(lines) != len(inputs):
            raise ValueError(f"{program} returned an unexpected number of results")
        outputs.append(lines)
    differences = 0
    for entry, actual, expected in zip(inputs, *outputs):
        if actual != expected:
            differences += 1
            if differences <= 10:
                print(f"{entry}: GPS={actual}, cshogi={expected}")
    print(f"positions={len(positions)} accepted={accepted} checks={len(inputs)} differences={differences}")
    if differences:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: python -m tools.build.tests.gps_attack_estimate_compare POSITIONS GPS CSHOGI")
    main(*sys.argv[1:])
