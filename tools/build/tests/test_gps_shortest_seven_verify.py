"""Check both the attacking and defending choices in displayed lines."""

import unittest

from tools.build.tests.gps_shortest_seven_verify import verify


class ShortestSevenVerifyTest(unittest.TestCase):
    def test_seven_ply_line(self):
        sfen = "lnS2R1nl/1p1+S5/1kp1ppp1b/p2p4p/7p1/2rGKP2P/PPNP5/3S+b4/L1G5L b GSgn4p 75"
        self.assertEqual(verify(sfen, "7a8b+ 8c8b 4a8a+ 8b8a S*7b 8a9b G*8c".split()), "exact")
        self.assertEqual(verify(sfen, "7a8b+ 8c8b 4a8a+ 8b8a S*7b 8a9b P*8c".split()), "invalid")

    def test_cooperative_defense_is_not_exact(self):
        sfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
        self.assertEqual(verify(sfen, "2i3i 5i6h G*6g".split()), "defense-not-proven")
        self.assertEqual(verify(sfen, "2i3i B*4i R*7i 5i6h G*6i".split()), "exact")


if __name__ == "__main__":
    unittest.main()
