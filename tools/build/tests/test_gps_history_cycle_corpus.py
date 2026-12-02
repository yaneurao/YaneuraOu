"""Check the legal history used for repeated-position experiments."""

import unittest

import cshogi

from tools.build.tests.gps_history_cycle_corpus import checking_history_input, find_cycle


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

    def test_generated_checking_history_reaches_fourth_occurrence(self):
        sfen = "l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K5/PP2PSG2/2+b3S2/5Nr2 w B5Pr2gsnl3p 114"
        cycle = find_cycle(sfen, checking=True)
        self.assertIsNotNone(cycle)
        initial, history = checking_history_input(sfen, cycle)
        self.assertEqual(len(history), 11)
        board = cshogi.Board(initial)
        repeated = board.sfen().rsplit(" ", 1)[0]
        count = 1
        for token in history + [cycle[0]]:
            move = board.move_from_usi(token)
            self.assertTrue(board.is_legal(move))
            board.push(move)
            if board.sfen().rsplit(" ", 1)[0] == repeated:
                count += 1
        self.assertEqual(count, 4)
        self.assertTrue(board.is_check())


if __name__ == "__main__":
    unittest.main()
