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
CHECKED_SFEN = "1pG1B4/Gs+P6/pP7/n1ls5/3k5/nL1P2+r1b/1+p1p+R4/1S7/2N5K w S2gn2l11p 2"


@unittest.skipUnless(importlib.util.find_spec("cshogi"), "requires cshogi")
@unittest.skipIf(os.name == "nt", "mock executable uses a POSIX shebang")
class GpsCheckMovesCompareTest(unittest.TestCase):
    def compare(self, moves, sfen=SFEN, flag=0, escapes=False):
        with tempfile.TemporaryDirectory(prefix="gps-checks-") as directory:
            root = Path(directory)
            (root / "positions").write_text(sfen + "\n", encoding="utf-8")
            executable = root / "reference"
            row = f"0\t{flag}\t1\t" + moves
            executable.write_text(f"#!{sys.executable}\nprint({row!r})\n", encoding="utf-8")
            executable.chmod(0o755)
            command = [sys.executable, str(SCRIPT), str(root / "positions"), str(executable)]
            if escapes:
                command.append("--escapes")
            return subprocess.run(command,
                                  text=True, capture_output=True, timeout=10)

    def test_equal_sets(self):
        result = self.compare(CHECKS)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("checks=12 conflicts=0", result.stdout)

    def test_missing_move(self):
        result = self.compare(CHECKS.replace("G*6b", ""))
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing=['G*6b']", result.stdout)

    def test_pawn_drop_mate_candidates(self):
        cases = [
            ("4k4/9/3LGL3/9/9/9/9/9/4K4 b P 1", "4c4a+ 4c4b+ 5c4b 5c5b 5c6b 6c6a+ 6c6b+"),
            ("4k4/9/9/9/9/9/3lgl3/9/4K4 w p 1", "4g4h+ 4g4i+ 5g4h 5g5h 5g6h 6g6h+ 6g6i+"),
        ]
        for sfen, checks in cases:
            with self.subTest(sfen=sfen):
                result = self.compare(checks, sfen, 1)
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                self.assertIn("pawn_candidates=1", result.stdout)
                mismatch = self.compare(checks, sfen, 0)
                self.assertEqual(mismatch.returncode, 1)
                self.assertIn("pawn-drop mate candidate differs", mismatch.stdout)

    def test_escapes(self):
        result = self.compare("3f6f 6e7f 6e7e", CHECKED_SFEN, 1, True)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("in_check=1 escapes=3 conflicts=0", result.stdout)
        missing = self.compare("3f6f 6e7f", CHECKED_SFEN, 1, True)
        self.assertEqual(missing.returncode, 1)
        self.assertIn("missing=['6e7e']", missing.stdout)

    def test_check_status_and_unchecked_position(self):
        result = self.compare("", escapes=True)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("in_check=0 escapes=0 conflicts=0", result.stdout)
        mismatch = self.compare("3f6f 6e7f 6e7e", CHECKED_SFEN, 0, True)
        self.assertEqual(mismatch.returncode, 1)
        self.assertIn("check status differs", mismatch.stdout)


if __name__ == "__main__":
    unittest.main()
