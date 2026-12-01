"""Check classification of move-order and move-set comparisons."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("gps_osl_generation_compare.py")


@unittest.skipIf(os.name == "nt", "mock executables use POSIX shebangs")
class GpsOslGenerationCompareTest(unittest.TestCase):
    def compare(self, reference_moves, pawn=False, numbered=False, unsupported=False, raw_segment=False, generated_segment=False):
        with tempfile.TemporaryDirectory(prefix="gps-osl-order-") as directory:
            root = Path(directory)
            (root / "positions").write_text("first\nsecond\n", encoding="utf-8")
            gps = root / "gps"
            raw_moves = "P*5b b" if pawn else "a b"
            sorted_moves = "b P*5b" if pawn else "b a"
            gps.write_text(f"#!{sys.executable}\nimport sys\n"
                           f"print('0\\t' + ('1' if sys.argv[1] in ('raw-segment', 'generated-segment') else '0') + '\\t1\\t' + ({sorted_moves!r} if sys.argv[1] in ('oslsort', 'raw-segment', 'generated-segment') else {raw_moves!r}))\n"
                           "print('1\\t0\\t1\\tc')\n", encoding="utf-8")
            reference = root / "reference"
            first_row = "0\t" + reference_moves
            expected_mode = "checks-numbered" if numbered or raw_segment or generated_segment else "checks"
            second_row = "unsupported\t" if unsupported else "0\tc"
            reference.write_text(f"#!{sys.executable}\nimport sys\n"
                                 f"assert sys.argv[1] == {expected_mode!r}\n"
                                 f"print({first_row!r})\nprint({second_row!r})\n",
                                 encoding="utf-8")
            gps.chmod(0o755)
            reference.chmod(0o755)
            command = [sys.executable, str(SCRIPT), str(root / "positions"), str(gps), str(reference)]
            if numbered:
                command.append("--numbered")
            if raw_segment:
                command.append("--raw-segment")
            if generated_segment:
                command.append("--generated-segment")
            return subprocess.run(command,
                                  text=True, capture_output=True, timeout=10)

    def test_order_change_is_counted(self):
        result = self.compare("b a")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("raw_equal=1 sorted_equal=2 still_different=0", result.stdout)
        self.assertIn("multiple_moves_equal=1 multiple_moves_different=0", result.stdout)

    def test_different_move_set_fails(self):
        result = self.compare("a c")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("set_conflicts=1", result.stdout)

    def test_first_difference_pawn_drop(self):
        result = self.compare("P*5b b", pawn=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("reference_pawn_first_difference=1", result.stdout)

    def test_numbered_reference_mode(self):
        result = self.compare("b a", numbered=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("sorted_equal=2", result.stdout)

    def test_numbered_unsupported_is_counted(self):
        result = self.compare("b a", numbered=True, unsupported=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("unsupported=1 set_conflicts=0", result.stdout)

    def test_raw_segment_and_unsupported_position(self):
        result = self.compare("b a", raw_segment=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("unsupported=1 set_conflicts=0", result.stdout)
        self.assertIn("sorted_equal=1", result.stdout)

    def test_generated_segment(self):
        result = self.compare("b a", generated_segment=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("unsupported=1 set_conflicts=0", result.stdout)
        self.assertIn("sorted_equal=1", result.stdout)


if __name__ == "__main__":
    unittest.main()
