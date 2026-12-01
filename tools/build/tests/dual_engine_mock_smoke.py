"""Build and run the dual-engine smoke test with test-only evaluation data."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main(onnx_root, compiler):
    repo = Path(__file__).resolve().parents[3]
    onnx_root = Path(onnx_root).resolve()
    architecture = "SFNN_halfka2_1024_7_64_k3k3z"

    with tempfile.TemporaryDirectory(prefix="yane-dual-mock-") as directory:
        root = Path(directory)
        shutil.copytree(repo / "source", root / "source")
        os.symlink(repo / "tools", root / "tools", target_is_directory=True)
        # The replacement is confined to the temporary tree; production uses ONNX Runtime.
        shutil.copyfile(repo / "tools/build/tests/wasm_deep_mock_nn.cpp",
                        root / "source/eval/deep/nn.cpp")
        model = root / "model.onnx"
        model.touch()
        eval_dir, reload_dir = root / "eval", root / "reload-eval"
        for target, mode in ((eval_dir, "zero"), (reload_dir, "random-small")):
            target.mkdir()
            subprocess.run([
                sys.executable, str(repo / "tools/build/nnue_dummy_gen.py"),
                architecture, str(target / "nn.bin"), "--dummy-mode", mode,
            ], check=True)

        binary = root / "dual-engine-smoke"
        subprocess.run([
            "make", "-j2", "normal", f"COMPILER={compiler}", "TARGET_CPU=AVX2",
            f"YANEURAOU_EDITION=YANEURAOU_ENGINE_{architecture}",
            "DUAL_ENGINE=1", "DUAL_ENGINE_SMOKE=1", f"OBJDIR={root / 'obj'}",
            f"TARGET={binary}", f"EXTRA_CPPFLAGS=-I{onnx_root / 'include'}",
            f"EXTRA_LDFLAGS=-L{onnx_root / 'lib'}",
        ], cwd=root / "source", check=True)

        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = str(onnx_root / "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        reload_args = ["--pv-mate", "--reload-eval", str(reload_dir)]
        if hasattr(os, "sched_getaffinity"):
            cpus = sorted(os.sched_getaffinity(0))
            if len(cpus) >= 2:
                reload_args.extend(["--split-numa", f"{cpus[0]}:{cpus[1]}"])
        for extra in ([], reload_args):
            subprocess.run([str(binary), str(eval_dir), str(model), *extra],
                           env=env, check=True, timeout=120)

        # A failed load must report the file and stop before signaling readiness.
        for mode, expected in (("missing", "FileNotFound"), ("truncated", "FileReadError"),
                               ("invalid-header", "FileMismatch")):
            broken_dir = root / mode
            broken_dir.mkdir()
            if mode == "truncated":
                with (eval_dir / "nn.bin").open("rb") as source:
                    (broken_dir / "nn.bin").write_bytes(source.read(32))
            elif mode == "invalid-header":
                (broken_dir / "nn.bin").write_bytes(bytes(32))
            result = subprocess.run([str(binary), str(broken_dir), str(model)], env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, timeout=120)
            if (result.returncode == 0 or "Error! : failed to read" not in result.stdout
                    or str(broken_dir / "nn.bin") not in result.stdout
                    or expected not in result.stdout or "readyok" in result.stdout
                    or "bestmove" in result.stdout):
                raise RuntimeError(f"{mode} network failure was not reported correctly "
                                   f"(exit {result.returncode}):\n{result.stdout}")
            print(f"{mode} network load failure reported correctly", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python dual_engine_mock_smoke.py ONNX_ROOT COMPILER")
    main(sys.argv[1], sys.argv[2])
