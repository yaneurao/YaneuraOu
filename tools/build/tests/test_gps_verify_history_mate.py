"""Check short-mate verification with retained, legally replayed history."""

import unittest

from tools.build.tests.gps_verify_history_mate import HistoryVerifier


SFEN = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
HISTORY = "3c2b 5i6i 2b3c 6i5i".split()
LINE = "2i3i B*4i R*7i 5i6h G*6i".split()


class VerifyHistoryMateTest(unittest.TestCase):
    def test_correct_and_cooperative_lines(self):
        self.assertEqual(HistoryVerifier(SFEN, HISTORY, 1000000).verify(LINE), "exact")
        cooperative = "2i3i 5i6h G*6g".split()
        self.assertEqual(HistoryVerifier(SFEN, HISTORY, 1000000).verify(cooperative), "not-optimal")

    def test_budget_and_already_finished_history(self):
        self.assertEqual(HistoryVerifier(SFEN, HISTORY, 1).verify(LINE), "unresolved")
        with self.assertRaises(ValueError):
            HistoryVerifier(SFEN, HISTORY * 3, 1000000)

    def test_fresh_root_continuous_check_reaches_fourfold_at_ply_twelve(self):
        sfen = "ln1g3nl/1Bskg4/3pps1pp/1ppP5/p8/1PPGPP1P1/PSN3+r1P/1KG6/L6RL b B3Psn 67"
        verifier = HistoryVerifier(sfen, [], 1000000)
        for index, token in enumerate(["8b7a", "6b7c", "7a8b", "7c6b"] * 3):
            move = verifier.board.move_from_usi(token)
            self.assertTrue(verifier.board.is_legal(move))
            verifier.push(move)
            if index % 2 == 0:
                self.assertTrue(verifier.board.is_check())
            self.assertEqual(verifier.fourfold(), "not-mate" if index == 11 else None)


if __name__ == "__main__":
    unittest.main()
