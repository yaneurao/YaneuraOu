"""Check that matebench2 restores the engine's position and move history."""

import subprocess
import sys


def main(binary):
    commands = [
        "setoption name Threads value 1",
        "setoption name USI_Hash value 8",
        "isready",
        "position startpos moves 7g7f 3c3d",
        "test matebench2 1 num 1 mate_ms 100",
        "setoption name Stochastic_Ponder value true",
        "go ponder mate 100",
        "d",
        "stop",
        "quit",
    ]
    result = subprocess.run([binary], input="\n".join(commands) + "\n", text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=60, check=True)
    positions = [line[5:] for line in result.stdout.splitlines() if line.startswith("sfen ")]
    if len(positions) != 1 or not positions[0].endswith(" w - 2"):
        raise RuntimeError(f"matebench2 did not restore position history: {positions}\n{result.stdout}")
    print("matebench2 restored position history")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python matebench_position_smoke.py MATE_ENGINE")
    main(sys.argv[1])
