"""Check ownership properties of the standard and generic transposition table."""

import os
from pathlib import Path
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[3]
COMPILER = os.environ.get("CXX", "c++")


@unittest.skipUnless(shutil.which(COMPILER), "requires a C++ compiler")
class TranspositionTableOwnershipTest(unittest.TestCase):
    def test_table_is_not_copyable_or_movable(self):
        for edition in ("YANEURAOU_ENGINE_MATERIAL", "YANEURAOU_MATE_ENGINE", "USER_ENGINE"):
            with self.subTest(edition=edition):
                subprocess.run([
                    COMPILER, "-std=c++17", "-DUSE_MAKEFILE", "-D" + edition,
                    "-I", str(ROOT / "source"), "-fsyntax-only",
                    str(ROOT / "tools/tests/engine/tt_ownership_test.cpp"),
                ], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
