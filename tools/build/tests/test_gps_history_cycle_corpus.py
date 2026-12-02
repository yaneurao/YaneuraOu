"""Check the legal history used for repeated-position experiments."""

import unittest

import cshogi

from tools.build.tests.gps_history_cycle_corpus import find_cycle


class HistoryCycleCorpusTest(unittest.TestCase):
    def test_generated_cycle_is_legal_and_restores_position(self):
        sfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
        cycle = find_cycle(sfen)
        self.assertIsNotNone(cycle)
        self.assertEqual(len(cycle), 4)
        board = cshogi.Board(sfen)
        before = board.sfen().rsplit(" ", 1)[0]
        for token in cycle:
            move = board.move_from_usi(token)
            self.assertTrue(board.is_legal(move))
            board.push(move)
        self.assertEqual(board.sfen().rsplit(" ", 1)[0], before)


if __name__ == "__main__":
    unittest.main()
