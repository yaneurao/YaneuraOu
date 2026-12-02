"""Regression checks for nine-ply shortest-line verification."""

import unittest

from tools.build.tests.gps_shortest_nine_verify import verify


class ShortestNineVerifyTest(unittest.TestCase):
    def test_nine_ply_line(self):
        sfen = "2r2g1nl/lP4sP1/3pk3p/2P1p1Pp1/3n5/p3P4/3PSPN1P/2sKGpR2/LN3g2L w BS4Pbg 90"
        self.assertEqual(verify(sfen, "B*7i 6h7h G*8h 7h6i 6e5g 5h5g S*6h 6i5h 6h5i+".split()), "exact")
        self.assertEqual(verify(sfen, "B*7i 6h7h G*8h 7h6i 6e5g 5h5g S*6h 6i5h P*5i".split()), "invalid")

    def test_cooperative_defense(self):
        sfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
        self.assertEqual(verify(sfen, "2i3i 5i6h G*6g".split()), "defense-not-proven")


if __name__ == "__main__":
    unittest.main()
