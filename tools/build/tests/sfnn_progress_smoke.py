"""Check a progress8 SFNN engine with generated test-only parameters."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[3]
ARCH = "SFNN_halfkahm2_2304_15_64_k21k21_progress8"


def run_engine(binary, eval_dir, extra=""):
    commands = ("setoption name Threads value 1\n"
                "setoption name USI_Hash value 16\n"
                f"setoption name EvalDir value {eval_dir}\n"
                f"isready\n{extra}quit\n")
    return subprocess.run([str(binary)], input=commands, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)


def main(binary):
    binary = Path(binary).resolve()
    with tempfile.TemporaryDirectory(prefix="yane-progress-smoke-") as directory:
        root = Path(directory)
        valid = root / "valid"
        valid.mkdir()
        subprocess.run([sys.executable, str(ROOT / "tools/build/nnue_dummy_gen.py"),
                        ARCH, str(valid / "nn.bin"), "--dummy-mode", "zero"], check=True)

        result = run_engine(binary, valid, "bench 16 1 3 default depth\n")
        if (result.returncode != 0 or "readyok" not in result.stdout
                or "bestmove " not in result.stdout or "Nodes searched" not in result.stdout):
            raise RuntimeError(f"valid progress network failed (exit {result.returncode}):\n"
                               f"{result.stdout}")

        for mode, expected in (("missing", "FileNotFound"), ("truncated", "FileReadError"),
                               ("nan", "FileMismatch")):
            broken = root / mode
            broken.mkdir()
            (broken / "nn.bin").symlink_to(valid / "nn.bin")
            if mode == "truncated":
                (broken / "progress.bin").write_bytes(bytes(8))
            elif mode == "nan":
                (broken / "progress.bin").write_bytes(struct.pack("<d", float("nan")))
            result = run_engine(binary, broken, "go depth 1\n")
            if (result.returncode == 0 or "Error! : failed to read" not in result.stdout
                    or str(broken / "progress.bin") not in result.stdout
                    or expected not in result.stdout or "readyok" in result.stdout
                    or "bestmove" in result.stdout):
                raise RuntimeError(f"{mode} progress failure was not reported correctly "
                                   f"(exit {result.returncode}):\n{result.stdout}")
            print(f"{mode} progress load failure reported correctly", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python sfnn_progress_smoke.py ENGINE")
    main(sys.argv[1])
