"""Check eval_accuracy initialization: python eval_accuracy_options_smoke.py ENGINE NN_BIN."""

from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def main(engine, nn_bin):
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
        commands = (
            f"setoption name EvalDir value {root}\n"
            "setoption name USI_Hash value 16\n"
            f"test eval_accuracy {root / 'empty.psv'}\n"
            "getoption FV_SCALE\ngetoption BookFile\nquit\n"
        )
        result = subprocess.run([str(test_engine)], input=commands, text=True, cwd=root,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                timeout=60, check=True)
        if ("test eval_accuracy result:" not in result.stdout
                or not re.search(r"Options\[FV_SCALE\]\s*= 24\b", result.stdout)
                or not re.search(r"Options\[BookFile\]\s*= no_book\b", result.stdout)):
            raise RuntimeError(f"eval_accuracy did not apply option files:\n{result.stdout}")
    print("eval_accuracy applied option files before initialization")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python eval_accuracy_options_smoke.py ENGINE NN_BIN")
    main(sys.argv[1], sys.argv[2])
