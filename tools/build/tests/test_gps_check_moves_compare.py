"""Check reporting of discrepancies in the GPS checking-move comparison."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("gps_check_moves_compare.py")
SFEN = "4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1"
CHECKS = "4c4a+ 4c4b+ 5c4b 5c5b 5c6b 6c6a+ 6c6b+ G*4a G*4b G*5b G*6a G*6b"


@unittest.skipUnless(importlib.util.find_spec("cshogi"), "requires cshogi")
@unittest.skipIf(os.name == "nt", "mock executable uses a POSIX shebang")
class GpsCheckMovesCompareTest(unittest.TestCase):
    def compare(self, moves):
        with tempfile.TemporaryDirectory(prefix="gps-checks-") as directory:
            root = Path(directory)
            (root / "positions").write_text(SFEN + "\n", encoding="utf-8")
            executable = root / "reference"
            row = "0\t0\t1\t" + moves
            executable.write_text(f"#!{sys.executable}\nprint({row!r})\n", encoding="utf-8")
            executable.chmod(0o755)
            return subprocess.run([sys.executable, str(SCRIPT), str(root / "positions"), str(executable)],
                                  text=True, capture_output=True, timeout=10)

    def test_equal_sets(self):
        result = self.compare(CHECKS)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("checks=12 conflicts=0", result.stdout)

    def test_missing_move(self):
        result = self.compare(CHECKS.replace("G*6b", ""))
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing=['G*6b']", result.stdout)


if __name__ == "__main__":
    unittest.main()
