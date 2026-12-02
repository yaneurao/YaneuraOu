"""Verify shorter forced mates found in the 2020 labelled problem files."""

import os
import subprocess
import unittest

import cshogi

from tools.build.tests.gps_shortest_five_verify import mate_in_one, mate_in_three
from tools.build.tests.gps_verify_history_mate import HistoryVerifier


REFERENCE = os.environ.get("GPS_GRAPH_REFERENCE")
CASES = (
    (5, "ln6l/3rg1+B2/p1p3P+N1/4pSs2/1G2P1Npk/2P1sPpr1/P2+p3L1/5KG1+b/L1g6 w 2Psn5p 164",
     "6g5g 4h5i S*5h", {"4h5i", "4h3i", "4h4i"}),
    (7, "1+R1ss1+R1l/l+B7/p3ppnpk/6N2/8p/3G5/PP2PPP1P/6GP1/LN2K1SNL b B2GS6P 73",
     "8b4f 1c1d B*3f 3c2e 3a1a", {"1c1b", "1c1d", "2c2d"}),
)


@unittest.skipUnless(REFERENCE, "GPS_GRAPH_REFERENCE is not set")
class ProblemShorterLinesTest(unittest.TestCase):
    def test_shorter_mates_and_all_defenses(self):
        for label, sfen, line, expected_defenses in CASES:
            with self.subTest(label=label):
                moves = line.split()
                self.assertEqual(HistoryVerifier(sfen, [], 1000000).verify(moves), "exact")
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
                    self.assertTrue(mate_in_one(board) if label == 5 else mate_in_three(board))
                    board.pop()
                proof = subprocess.run([REFERENCE, f"historybounded{label}full", "1000000"],
                                       input=sfen + "\t\n", text=True, capture_output=True, check=True, timeout=20)
                result = proof.stdout.rstrip("\n").split("\t")
                self.assertEqual(result[:1] + result[2:3], ["0", "1"])
                self.assertEqual(len(result[3].split()), len(moves))
                self.assertEqual(HistoryVerifier(sfen, [], 1000000).verify(result[3].split()), "exact")


if __name__ == "__main__":
    unittest.main()
