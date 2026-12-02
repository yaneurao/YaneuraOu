"""Check the reproducible, legal long histories used in mate tests."""

from collections import Counter
import random
import unittest

import cshogi

from tools.build.tests.gps_long_history_corpus import find_history, position_identity


class LongHistoryCorpusTest(unittest.TestCase):
    def test_twenty_legal_moves_return_to_root_without_fourfold(self):
        sfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
        history = find_history(sfen, random.Random(20261202), 5000)
        self.assertIsNotNone(history)
        self.assertEqual(len(history), 20)
        self.assertEqual(history, find_history(sfen, random.Random(20261202), 5000))
        board = cshogi.Board(sfen)
        initial = position_identity(board)
        counts = Counter([initial])
        for token in history:
            move = board.move_from_usi(token)
            self.assertTrue(board.is_legal(move))
            board.push(move)
            counts[position_identity(board)] += 1
        self.assertEqual(position_identity(board), initial)
        self.assertLess(max(counts.values()), 4)


if __name__ == "__main__":
    unittest.main()
