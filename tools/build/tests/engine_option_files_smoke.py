"""Check command initialization: python engine_option_files_smoke.py ENGINE NN_BIN."""

from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def check_command(engine, nn_bin, command, expected, preserve_position=False, initial_position=False,
                  ponder_position=False):
    engine = Path(engine).resolve()
    nn_bin = Path(nn_bin).resolve()
    with tempfile.TemporaryDirectory(prefix="yane-eval-options-") as directory:
        root = Path(directory)
        test_engine = root / engine.name
        shutil.copy2(engine, test_engine)
        (root / "nn.bin").symlink_to(nn_bin)
        (root / "engine_options.txt").write_text("BookFile no_book\n", encoding="utf-8")
        (root / "eval_options.txt").write_text("FV_SCALE 24\n", encoding="utf-8")
        (root / "empty.psv").write_bytes(b"")
        # 有効な40バイトのPSVレコード。開始局面とは異なる局面を検証する。
        (root / "sample.psv").write_bytes(bytes.fromhex(
            "582463128b61fd9404a744fc1caf447824c27b4a0212f11ceb6f223e9651220c"
            "18fc00000900ff00"))
        commands = (
            f"setoption name EvalDir value {root}\n"
            "setoption name USI_Hash value 16\n"
            f"{command.format(root=root)}\n"
            "getoption FV_SCALE\ngetoption BookFile\nquit\n"
        )
        result = subprocess.run([str(test_engine)], input=commands, text=True, cwd=root,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                timeout=60, check=True)
        if (expected not in result.stdout
                or not re.search(r"Options\[FV_SCALE\]\s*= 24\b", result.stdout)
                or not re.search(r"Options\[BookFile\]\s*= no_book\b", result.stdout)):
            raise RuntimeError(f"{command} did not apply option files:\n{result.stdout}")
        if preserve_position:
            sfens = re.findall(r"^sfen (.+)$", result.stdout, re.MULTILINE)
            if len(sfens) != 2 or sfens[0] != sfens[1] or not sfens[0].endswith(" w - 2"):
                raise RuntimeError(f"eval_accuracy changed the current position: {sfens}")
        if initial_position:
            sfens = re.findall(r"^sfen (.+)$", result.stdout, re.MULTILINE)
            if len(sfens) != 1 or not sfens[0].endswith(" b - 1"):
                raise RuntimeError(f"eval_accuracy retained a test position: {sfens}")
        if ponder_position:
            sfens = re.findall(r"^sfen (.+)$", result.stdout, re.MULTILINE)
            if len(sfens) != 1 or not sfens[0].endswith(" w - 2"):
                raise RuntimeError(f"eval_accuracy did not restore position history: {sfens}")


def main(engine, nn_bin):
    check_command(engine, nn_bin, "isready", "readyok")
    check_command(engine, nn_bin, "test eval_accuracy {root}/empty.psv", "test eval_accuracy result:")
    check_command(engine, nn_bin, "test eval_accuracy {root}/sample.psv\nd",
                  "  decisive   = 1", initial_position=True)
    check_command(engine, nn_bin,
                  "isready\nposition startpos moves 7g7f\nd\n"
                  "test eval_accuracy {root}/sample.psv\nd",
                  "  decisive   = 1", preserve_position=True)
    check_command(engine, nn_bin,
                  "isready\nsetoption name Stochastic_Ponder value true\n"
                  "position startpos moves 7g7f 3c3d\n"
                  "test eval_accuracy {root}/sample.psv\n"
                  "go ponder depth 1\nd\nstop",
                  "  decisive   = 1", ponder_position=True)
    check_command(engine, nn_bin, "makebook", "usage")
    print("isready, eval_accuracy and makebook applied option files before initialization")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python engine_option_files_smoke.py ENGINE NN_BIN")
    main(sys.argv[1], sys.argv[2])
