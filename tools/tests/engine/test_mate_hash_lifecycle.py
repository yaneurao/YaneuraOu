"""Detect leaked mate-hash allocations when resizing or destroying a table."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
CLANG = shutil.which("clang++")


@unittest.skipUnless(sys.platform.startswith("linux") and CLANG, "requires Linux and Clang")
class MateHashLifecycleTest(unittest.TestCase):
    def test_resize_and_destruction(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "mate_hash_lifecycle"
            subprocess.run([
                CLANG, "-std=c++17", "-pthread", "-DUSE_MAKEFILE",
                "-DYANEURAOU_ENGINE_MATERIAL", "-ffunction-sections", "-fdata-sections",
                "-fsanitize=address", "-fno-omit-frame-pointer", "-no-pie",
                "-I", str(ROOT / "source"),
                str(ROOT / "tools/tests/engine/mate_hash_lifecycle_test.cpp"),
                str(ROOT / "source/mate/mate.cpp"), "-Wl,--gc-sections", "-o", str(binary),
            ], check=True, timeout=60)
            env = dict(os.environ, ASAN_OPTIONS="detect_leaks=1:halt_on_error=1")
            subprocess.run([str(binary)], check=True, env=env, timeout=20)


if __name__ == "__main__":
    unittest.main()
