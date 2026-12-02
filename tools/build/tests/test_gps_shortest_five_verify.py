"""Regression tests for independent short-mate and defense verification."""

import unittest

from tools.build.tests.gps_shortest_five_verify import verify_forced_line


class ShortestFiveVerifyTest(unittest.TestCase):
    def test_defender_must_not_cooperate(self):
        sfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
        self.assertEqual(verify_forced_line(sfen, "2i3i 5i6h G*6g".split()), "defense-not-proven")
        self.assertEqual(verify_forced_line(sfen, "2i3i B*4i R*7i 5i6h G*6i".split()), "exact")
        self.assertEqual(verify_forced_line(sfen, ["2i3i", "5i6h", "P*6g"]), "invalid")

    def test_sample_labeled_five_with_forced_three(self):
        sfen = "ln6l/3rg1+B2/p1p3P+N1/4pSs2/1G2P1Npk/2P1sPpr1/P2+p3L1/5KG1+b/L1g6 w 2Psn5p 164"
        self.assertEqual(verify_forced_line(sfen, "6g5g 4h5i S*5h".split()), "exact")
        self.assertEqual(verify_forced_line(sfen, "6g5g 4h5i S*4h 3h4h 6b6i+".split()), "shorter-exists")


if __name__ == "__main__":
    unittest.main()
