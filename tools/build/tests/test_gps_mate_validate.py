"""Exercise independent mate-line and root-defense validation."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("gps_mate_validate.py")
SFEN = "3sks3/9/4+P4/9/9/+B8/9/9/9 b S2rb4gs4n4l17p 1"


@unittest.skipUnless(importlib.util.find_spec("cshogi"), "requires cshogi")
@unittest.skipIf(os.name == "nt", "mock reference executable uses a POSIX shebang")
class GpsMateValidateTest(unittest.TestCase):
    def run_validation(self, line, reference_result, sfen=SFEN, all_checks=False):
        with tempfile.TemporaryDirectory(prefix="gps-mate-validate-") as directory:
            root = Path(directory)
            (root / "positions").write_text(sfen + "\n", encoding="utf-8")
            (root / "results").write_text(f"0\t10\t1\t {line}\n", encoding="utf-8")
            reference = root / "reference"
            reference.write_text(f"#!{sys.executable}\nimport sys\n"
                                 f"for _ in sys.stdin: print('{reference_result} 1')\n", encoding="utf-8")
            reference.chmod(0o755)
            command = [sys.executable, str(SCRIPT), str(root / "positions"),
                       str(root / "results"), str(reference)]
            if all_checks:
                command.append("--all-checks")
            return subprocess.run(command, text=True, capture_output=True, timeout=10)

    def test_all_defenses_confirmed(self):
        result = self.run_validation("9f5b 6a5b S*6b", 1)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("mates=1", result.stdout)
        self.assertIn("unknown=0 conflicts=0", result.stdout)

    def test_all_checks_include_later_defenses(self):
        sfen = "l2+R4l/2S2sk2/n1p1p1gp1/p1s5b/1p1P1NP1p/2P1S4/PP2P3P/2GK1G3/LN5RL b GN5Pb 79"
        line = "4e3c+ 4b3c G*4c 3b4c 6a4a B*4b N*5e 4c5d G*4e"
        root = self.run_validation(line, 1, sfen)
        full = self.run_validation(line, 1, sfen, all_checks=True)
        self.assertEqual(root.returncode, 0, root.stderr)
        self.assertEqual(full.returncode, 0, full.stderr)
        root_count = int(next(x for x in root.stdout.split() if x.startswith("defenses=")).split("=")[1])
        full_count = int(next(x for x in full.stdout.split() if x.startswith("defenses=")).split("=")[1])
        self.assertGreater(root_count, 0)
        self.assertGreater(full_count, root_count)

    def test_unknown_defense_is_not_claimed_as_confirmed(self):
        result = self.run_validation("9f5b 6a5b S*6b", 0)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertNotIn("unknown=0", result.stdout)

    def test_conflicting_defense_is_reported(self):
        result = self.run_validation("9f5b 6a5b S*6b", 2)
        self.assertEqual(result.returncode, 1)
        self.assertIn("reference reports no-mate", result.stdout)

    def test_illegal_line_is_rejected(self):
        result = self.run_validation("9f1a", 1)
        self.assertEqual(result.returncode, 1)
        self.assertIn("illegal move", result.stdout)


if __name__ == "__main__":
    unittest.main()
