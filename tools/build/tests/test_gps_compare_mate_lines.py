"""Check that long legal lines and unresolved outcomes are classified separately."""

import unittest

from tools.build.tests.gps_compare_mate_lines import classify


class CompareMateLinesTest(unittest.TestCase):
    def test_long_line_is_not_called_illegal(self):
        sfen = "lnR4n1/4gkg+L1/p+L4pp1/4p4/3G3P1/4P1Pn1/PP1P1PN1+B/2+s2GS1p/L3K2Rb b 2S6P 87"
        line = "2b3b 4b3b G*3a 3b2b 3a2a 2b1b P*1c 1b1c S*2b 1c1d P*1e 1d1e 1g2f 1e1d S*1e"
        self.assertEqual(classify(sfen, line), "legal-over-eleven")
        self.assertEqual(classify(sfen, line.replace("2b3b", "2b4b", 1)), "invalid-line")
        self.assertEqual(classify(sfen, "timeout"), "timeout")

    def test_cooperative_defense(self):
        sfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
        self.assertEqual(classify(sfen, "2i3i 5i6h G*6g"), "defense-not-proven")
        self.assertEqual(classify(sfen, "2i3i B*4i R*7i 5i6h G*6i"), "exact")


if __name__ == "__main__":
    unittest.main()
