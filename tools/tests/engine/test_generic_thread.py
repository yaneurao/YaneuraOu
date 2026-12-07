"""Compile and exercise the generic engine thread pool independently."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class GenericThreadPoolTest(unittest.TestCase):
    def test_pool_lifecycle_and_independent_jobs(self):
        root = Path(__file__).resolve().parents[3]
        compiler = os.environ.get("CXX", "c++")
        if not shutil.which(compiler):
            self.skipTest(f"C++ compiler not found: {compiler}")
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "generic_thread_test"
            subprocess.run(
                [compiler, "-std=c++17", "-pthread", "-I", str(root / "source"),
                 str(root / "tools/tests/engine/generic_thread_test.cpp"),
                 str(root / "source/extra/generic_thread.cpp"), "-o", str(binary)],
                check=True, timeout=60,
            )
            subprocess.run([str(binary)], check=True, timeout=20)


if __name__ == "__main__":
    unittest.main()
