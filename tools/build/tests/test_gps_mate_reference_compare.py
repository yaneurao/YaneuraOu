"""Check that independent GPS comparisons distinguish unknown and conflicts."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("gps_mate_reference_compare.py")


class GpsMateReferenceCompareTest(unittest.TestCase):
    def compare(self, actual, reference):
        with tempfile.TemporaryDirectory(prefix="gps-mate-reference-") as directory:
            root = Path(directory)
            (root / "positions").write_text("position-a\nposition-b\n", encoding="utf-8")
            (root / "actual").write_text(actual, encoding="utf-8")
            (root / "reference").write_text(reference, encoding="utf-8")
            return subprocess.run([sys.executable, str(SCRIPT), str(root / "positions"),
                                   str(root / "actual"), str(root / "reference")],
                                  text=True, capture_output=True, timeout=10)

    def test_unknown_is_not_a_contradiction(self):
        result = self.compare("0\t4\t1\tnone\n1\t5\t1\t G*4a\n", "2 10\n1 30\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("reference=nomate gps=unknown: 1", result.stdout)
        self.assertIn("0 conflicting confirmed results", result.stdout)

    def test_conflicting_confirmed_results_fail(self):
        result = self.compare("0\t4\t1\tnomate\n1\t5\t1\t G*4a\n", "1 10\n2 30\n")
        self.assertEqual(result.returncode, 1)
        self.assertIn("2 conflicting confirmed results", result.stdout)

    def test_rejects_invalid_engine_result(self):
        result = self.compare("0\t4\t1\ttimeout\n1\t5\t1\t G*4a\n", "0 10\n1 30\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid engine result", result.stderr)


if __name__ == "__main__":
    unittest.main()
