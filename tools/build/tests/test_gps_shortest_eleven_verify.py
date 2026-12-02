"""Regression checks for eleven-ply shortest-line verification."""

import unittest

from tools.build.tests.gps_shortest_eleven_verify import verify


class ShortestElevenVerifyTest(unittest.TestCase):
    def test_eleven_ply_line(self):
        sfen = "lnR4n1/4gkg+L1/p+L4pp1/4p4/3G3P1/4P1Pn1/PP1P1PN1+B/2+s2GS1p/L3K2Rb b 2S6P 87"
        self.assertEqual(verify(sfen, "S*3a 3b3a 7a3a+ 4b4c 3a4a 5b4b S*4d 4c4d 4a4b 4d3d G*3e".split()), "exact")

    def test_cooperative_defense(self):
        sfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
        self.assertEqual(verify(sfen, "2i3i 5i6h G*6g".split()), "defense-not-proven")


if __name__ == "__main__":
    unittest.main()
