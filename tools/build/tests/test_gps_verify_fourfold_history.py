"""Check fourfold classification against the full, legally replayed interval."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cshogi

from tools.build.tests.gps_verify_fourfold_history import classify


class VerifyFourfoldHistoryTest(unittest.TestCase):
    def test_continuous_check(self):
        sfen = "l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K+b4/PP2PSG2/6S2/5Nr2 b B5Pr2gsnl3p 115"
        moves = "6f7g 5f7h 7g6f 7h5f 6f7g 5f7h 7g6f 7h5f 6f7g 5f7h 7g6f 7h5f".split()
        check, turn, _ = classify(sfen, moves)
        self.assertEqual((check, turn), ("white-only", cshogi.BLACK))

    def test_mixed_history_is_not_continuous_check(self):
        sfen = "l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K5/PP2PSG2/2+b3S2/5Nr2 w B5Pr2gsnl3p 114"
        moves = "2b1a 3g2g 1a2b 2g3g 7h5f 6f7g 5f7h 7g6f 7h5f 6f7g 5f7h 7g6f".split()
        check, turn, _ = classify(sfen, moves)
        self.assertEqual((check, turn), ("neither", cshogi.WHITE))
        with self.assertRaises(ValueError):
            classify(sfen, moves + ["7h5f"])

    def test_comparison_rejects_disagreement(self):
        sfen = "l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K+b4/PP2PSG2/6S2/5Nr2 b B5Pr2gsnl3p 115"
        moves = "6f7g 5f7h 7g6f 7h5f 6f7g 5f7h 7g6f 7h5f 6f7g 5f7h 7g6f 7h5f"
        script = Path(__file__).with_name("gps_verify_fourfold_history.py")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            history = root / "history.tsv"
            result = root / "result.tsv"
            history.write_text(sfen + "\t" + moves + "\n", encoding="utf-8")
            result.write_text("0\tfourfold\twhite-only\twin\tblack\n", encoding="utf-8")
            valid = subprocess.run([sys.executable, str(script), str(history), str(result)],
                                   text=True, capture_output=True, timeout=10)
            self.assertEqual(valid.returncode, 0, valid.stderr)
            result.write_text("0\tfourfold\tblack-only\twin\tblack\n", encoding="utf-8")
            invalid = subprocess.run([sys.executable, str(script), str(history), str(result)],
                                     text=True, capture_output=True, timeout=10)
            self.assertNotEqual(invalid.returncode, 0)


if __name__ == "__main__":
    unittest.main()
