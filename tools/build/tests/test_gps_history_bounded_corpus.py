"""Integration tests for history-bearing bounded proof corpus input."""

import os
import subprocess
import unittest


REFERENCE = os.environ.get("GPS_GRAPH_REFERENCE")


@unittest.skipUnless(REFERENCE, "GPS_GRAPH_REFERENCE is not set")
class HistoryBoundedCorpusTest(unittest.TestCase):
    def run_corpus(self, text):
        return subprocess.run([REFERENCE, "historybounded5", "1000000"], input=text + "\n",
                              text=True, capture_output=True, timeout=20)

    def test_reversible_history_and_fresh_root(self):
        sfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
        fresh = self.run_corpus(sfen)
        with_history = self.run_corpus(sfen + "\t3c2b 5i6i 2b3c 6i5i")
        self.assertEqual(fresh.returncode, 0, fresh.stderr)
        self.assertEqual(with_history.returncode, 0, with_history.stderr)
        self.assertEqual(fresh.stdout, with_history.stdout)
        self.assertIn("history=0 status=complete", fresh.stderr)
        self.assertIn("history=4 status=complete", with_history.stderr)

    def test_fourth_occurrence_remains_unresolved(self):
        sfen = "l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K+b4/PP2PSG2/6S2/5Nr2 b B5Pr2gsnl3p 115"
        history = "6f7g 5f7h 7g6f 7h5f 6f7g 5f7h 7g6f 7h5f 6f7g 5f7h 7g6f"
        result = self.run_corpus(sfen + "\t" + history)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("history=11 status=cycle", result.stderr)
        self.assertEqual(result.stdout.split("\t")[-1].strip(), "none")

    def test_illegal_history_is_rejected(self):
        sfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
        result = self.run_corpus(sfen + "\t9a9a")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid history move", result.stderr)


if __name__ == "__main__":
    unittest.main()
