"""Check stochastic ponder after isready resets the standard engine's position."""

import subprocess
import sys


def main(binary, eval_dir):
    start = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"
    commands = [
        f"setoption name EvalDir value {eval_dir}",
        "setoption name BookFile value no_book",
        "setoption name USI_Hash value 16",
        "setoption name Threads value 1",
        "setoption name Stochastic_Ponder value true",
        "isready",
        "position startpos moves 7g7f 3c3d",
        "isready",
        "go ponder depth 1",
        "d",
        "stop",
        # The same SFEN after four null moves still has a different history.
        "position sfen " + start.rsplit(" ", 1)[0] + " -3 moves pass pass pass pass",
        "isready",
        "go ponder depth 1",
        "d",
        "stop",
        "quit",
    ]
    result = subprocess.run([binary], input="\n".join(commands) + "\n", text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=90, check=True)
    positions = [line[5:] for line in result.stdout.splitlines() if line.startswith("sfen ")]
    if positions != [start, start]:
        raise RuntimeError(f"ponder used an old position: {positions}\n{result.stdout}")
    print("standard engine ponder after isready passed")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python usi_ready_ponder_smoke.py ENGINE EVAL_DIR")
    main(*sys.argv[1:])
