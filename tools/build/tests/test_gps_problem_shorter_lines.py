"""Verify shorter forced mates found in the 2020 labelled problem files."""

import os
import subprocess
import unittest

import cshogi

from tools.build.tests.gps_shortest_five_verify import mate_in_one, mate_in_three
from tools.build.tests.gps_shortest_seven_verify import mate_in_five
from tools.build.tests.gps_shortest_nine_verify import mate_in_seven
from tools.build.tests.gps_verify_history_mate import HistoryVerifier


REFERENCE = os.environ.get("GPS_GRAPH_REFERENCE")
CASES = (
    (5, "ln6l/3rg1+B2/p1p3P+N1/4pSs2/1G2P1Npk/2P1sPpr1/P2+p3L1/5KG1+b/L1g6 w 2Psn5p 164",
     "6g5g 4h5i S*5h", {"4h5i", "4h3i", "4h4i"}),
    (5, "2p2+PSnl/6+Rs1/p3p2pk/1+B1N1p2p/9/6p2/PP1+pPP1SP/L3+l2RK/3b2GNL b 3GSN4p 145",
     "3a2b 1c1b 3b2a", {"1c1b", "1c2d"}),
    (5, "+R1n4n1/2pRp1k2/1p1+LG+bp2/p4p1+Nl/1P1p2g2/4P1s2/P1K1BP2+p/7+p1/LN7 b 2G3SL3P2p 163",
     "S*2c 3b4a 6b6a+", {"3b3a", "3b4a"}),
    (7, "1+R1ss1+R1l/l+B7/p3ppnpk/6N2/8p/3G5/PP2PPP1P/6GP1/LN2K1SNL b B2GS6P 73",
     "8b4f 1c1d B*3f 3c2e 3a1a", {"1c1b", "1c1d", "2c2d"}),
    (7, "l6+Pl/krS1G4/pnn2+R3/2+Bsp1p2/3p2P2/PBP1PS3/1PNS4+p/1p1G1K3/L7L b 2G6Pn 107",
     "7b8c+ 9b8a 7d6c 8a7a G*6a", {"8b8c", "9b8a"}),
    (7, "8+B/lS1g3p1/p3pp3/1BpR1r1s1/3nk3p/1PP1NPG1P/P2P2P2/2GS1S3/LN1KG3L b L3Pn2p 115",
     "8d6f 5e5f P*5g 6e5g 6h5g", {"5e5f"}),
    (9, "l3k3l/1r7/4+B1G2/p2n2pG1/4PKnPp/Pr1P1PP2/2pS4P/2G2S1G1/L1S4NL b BSN7P 143",
     "N*6c 5a6a 6c7a+ 6a5a S*4b 8b4b 3c4b", {"5a4a", "5a6a"}),
    (11, "l2g2p1l/1+P1k1+P1+N1/pG1pppS1P/2ps2KPb/5G3/5PP+r+n/P2PP4/3+rS4/+b4G1s+p w L2nl2p 146",
     "2f2e 3d4c 2e4e 4f4e 1d2e R*3d G*5b 4b5b 6a5b", {"3d4c"}),
    (11, "ln1+R2p2/2s1p4/k2p1p2b/1sG4Pp/2p3S2/p3KP2P/SPPP5/2G6/LN3G2L b BGL5Pr2n 111",
     "7d8d 9c8d S*8e 8d7c L*7d 7c8c 6a7b 8c9c B*8d", {"9c8b", "9c8d", "9c9b"}),
)


@unittest.skipUnless(REFERENCE, "GPS_GRAPH_REFERENCE is not set")
class ProblemShorterLinesTest(unittest.TestCase):
    def test_shorter_mates_and_all_defenses(self):
        for label, sfen, line, expected_defenses in CASES:
            with self.subTest(label=label):
                moves = line.split()
                verify_limit = 2000000 if label == 11 else 1000000
                self.assertEqual(HistoryVerifier(sfen, [], verify_limit).verify(moves), "exact")
                board = cshogi.Board(sfen)
                board.push_usi(moves[0])
                self.assertTrue(board.is_check())
                defenses = list(board.legal_moves)
                self.assertEqual({cshogi.move_to_usi(move) for move in defenses}, expected_defenses)
                comparison = subprocess.run([REFERENCE, "escapes"], input=board.sfen() + "\n",
                                            text=True, capture_output=True, check=True, timeout=20)
                fields = comparison.stdout.rstrip("\n").split("\t")
                self.assertEqual(fields[:3], ["0", "1", "1"])
                self.assertEqual(set(fields[3].split()), expected_defenses)
                for defense in defenses:
                    board.push(defense)
                    self.assertTrue({5: mate_in_one, 7: mate_in_three, 9: mate_in_five, 11: mate_in_seven}[label](board))
                    board.pop()
                proof = subprocess.run([REFERENCE, f"historybounded{len(moves)}full", "1000000"],
                                       input=sfen + "\t\n", text=True, capture_output=True, check=True, timeout=20)
                result = proof.stdout.rstrip("\n").split("\t")
                self.assertEqual(result[:1] + result[2:3], ["0", "1"])
                self.assertEqual(len(result[3].split()), len(moves))
                self.assertEqual(HistoryVerifier(sfen, [], verify_limit).verify(result[3].split()), "exact")


if __name__ == "__main__":
    unittest.main()
