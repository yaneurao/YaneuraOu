"""Exercise trace validation and order difference reporting."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("gps_osl_check_trace_compare.py")


@unittest.skipIf(os.name == "nt", "mock executables use POSIX shebangs")
class CheckTraceCompareTest(unittest.TestCase):
    def compare(self, actual, reference, escapes=False, delay=False, cheap=False, suitability=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "trace").write_text("sfen\t7g7f\n", encoding="utf-8")
            binaries = []
            for name, row in (("gps", actual), ("reference", reference)):
                executable = root / name
                executable.write_text(f"#!{sys.executable}\nprint({row!r})\n", encoding="utf-8")
                executable.chmod(0o755)
                binaries.append(str(executable))
            command = [sys.executable, str(SCRIPT), str(root / "trace"), *binaries]
            if escapes:
                command.append("--escapes")
            if delay:
                command.append("--delay")
            if cheap:
                command.append("--cheap")
            if suitability:
                command.append("--suitability")
            return subprocess.run(command,
                                  text=True, capture_output=True, timeout=10)

    def test_matching_and_unsupported(self):
        result = self.compare("0: a b|unsupported|1", "0: a b|unsupported|1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("equal=1 checking_moves=2 multiple_moves=1", result.stdout)
        self.assertIn("unsupported_positions=1", result.stdout)

    def test_order_difference_fails(self):
        result = self.compare("0: b a|0:|1", "0: a b|0:|1")
        self.assertEqual(result.returncode, 1)
        self.assertIn("order difference: trace=1 ply=0", result.stdout)

    def test_escape_mode(self):
        result = self.compare("unsupported|0: a b|1", "unsupported|0: a b|1", escapes=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("equal=1 escape_moves=2", result.stdout)

    def test_one_sided_unsupported_is_reported(self):
        result = self.compare("unsupported|0: a|1", "0: b|0: a|1", escapes=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("gps_only_unsupported=1", result.stdout)

    def test_delay_mode(self):
        result = self.compare("unsupported|0: a b|1", "unsupported|0: a b|1", delay=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("equal=1 escape_moves=2", result.stdout)

    def test_cheap_mode(self):
        result = self.compare("unsupported|0: a|1", "unsupported|0: a|1", cheap=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("equal=1 escape_moves=1", result.stdout)

    def test_suitability_mode(self):
        result = self.compare("0:|1:|1", "0:|1:|1", suitability=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("suitable=1", result.stdout)

    def test_unrestored_trace_fails(self):
        result = self.compare("0:|0:|0", "0:|0:|1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unrestored trace", result.stderr)


if __name__ == "__main__":
    unittest.main()
