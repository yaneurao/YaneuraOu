"""Check one-king python-shogi adapter against an inert added king.

Requires cshogi and python-shogi 1.1.1. These checks cover the root positions
and selected input validation; they do not prove equivalence at every node.
"""
from pathlib import Path
import unittest

import cshogi
import shogi

from gps_verify_one_king_shogi import OneKingHistory


class OneKingBackendTest(unittest.TestCase):
    def test_root_checking_moves(self):
        data = Path(__file__).parent.parent / 'data' / 'gps_one_king_short.sfen'
        for line in data.read_text(encoding='utf-8').splitlines():
            original = line.strip()
            fields = original.split()
            if not fields[0].endswith('/9'):
                self.fail('fixture needs an empty ninth rank')
            fields[0] = fields[0][:-1] + 'K8'
            missing = shogi.Board(original)
            augmented = cshogi.Board(' '.join(fields))
            self.assertTrue(augmented.is_ok())

            def checks(board, to_usi):
                result = set()
                for move in list(board.legal_moves):
                    board.push(move)
                    if board.is_check():
                        result.add(to_usi(move))
                    board.pop()
                return result

            self.assertEqual(checks(missing, lambda move: move.usi()),
                             checks(augmented, cshogi.move_to_usi))
            path = OneKingHistory(original, (), 1)
            expected = set()
            for move in list(path.board.legal_moves):
                path.push(move)
                if path.board.is_check():
                    expected.add(move)
                path.pop()
            before = path.board.sfen(), list(path.states)
            self.assertEqual(path.checking_moves(), expected)
            self.assertEqual((path.board.sfen(), path.states), before)

    def test_unsupported_inputs(self):
        one_king = '4k4/9/3LGL3/9/9/9/9/9/9 b G 1'
        both_kings = '4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1'
        with self.assertRaises(ValueError):
            OneKingHistory(both_kings, (), 1)
        with self.assertRaises(ValueError):
            OneKingHistory(one_king, ('5a4a',), 1)
        with self.assertRaises(ValueError):
            OneKingHistory(one_king.replace(' b ', ' w '), (), 1)

    def test_pawn_drop_mate(self):
        pawn = shogi.Move.from_usi('P*5b')
        mate = OneKingHistory('4k4/9/3LGL3/9/9/9/9/9/9 b P 1', (), 1)
        escape = OneKingHistory('4k4/9/9/9/9/9/9/9/9 b P 1', (), 1)
        self.assertTrue(mate.board.is_pseudo_legal(pawn))
        self.assertFalse(mate.board.is_legal(pawn))
        self.assertNotIn(pawn, mate.checking_moves())
        self.assertTrue(escape.board.is_legal(pawn))
        self.assertIn(pawn, escape.checking_moves())

    def test_history_replay_and_fourfold(self):
        position = '4k4/9/9/9/9/9/G8/9/9 b - 1'
        cycle = ['9g9f', '5a4a', '9f9g', '4a5a']
        path = OneKingHistory(position, cycle * 2, 1)
        self.assertEqual(len(path.states), 9)
        self.assertIsNone(path.fourfold())
        for token in cycle:
            move = shogi.Move.from_usi(token)
            self.assertTrue(path.board.is_legal(move))
            path.push(move)
        self.assertEqual(path.fourfold(), 'not-mate')
        for _ in cycle:
            path.pop()
        self.assertIsNone(path.fourfold())
        with self.assertRaises(ValueError):
            OneKingHistory(position, cycle * 3, 1)
        with self.assertRaises(ValueError):
            OneKingHistory(position, ['9g9f'], 1)
        white_root = position.replace(' b ', ' w ')
        self.assertEqual(OneKingHistory(white_root, ['5a4a'], 1).board.turn, shogi.BLACK)

    def test_continuous_check_fourfold(self):
        position = '5k3/9/4R4/9/9/9/9/9/9 b - 1'
        cycle = ['5c4c', '4a5a', '4c5c', '5a4a']
        path = OneKingHistory(position, cycle * 2, 1)
        for index, token in enumerate(cycle):
            move = shogi.Move.from_usi(token)
            self.assertTrue(path.board.is_legal(move))
            path.push(move)
            self.assertEqual(path.board.is_check(), index % 2 == 0)
        self.assertEqual(path.fourfold(), 'not-mate')


if __name__ == '__main__':
    unittest.main()
