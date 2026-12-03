"""Exercise one-king refutation verification with python-shogi."""

import importlib.util
import unittest

if importlib.util.find_spec('shogi'):
    import shogi
    from tools.build.tests.gps_verify_one_king_refutation import verify_one_king_mate_line, verify_one_king_refutation


NO_CHECK = '4k4/9/9/9/9/9/9/9/9 b - 1'
ONE_MATE = '4k4/9/3LGL3/9/9/9/9/9/9 b G 1'


@unittest.skipUnless(importlib.util.find_spec('shogi'), 'python-shogi required')
class OneKingRefutationTest(unittest.TestCase):
    def test_no_checking_moves_and_depth_boundary(self):
        self.assertEqual(verify_one_king_refutation(NO_CHECK, [('root', [])], 21), (1, 0))
        self.assertEqual(verify_one_king_refutation(ONE_MATE, [('root', [])], 0), (1, 0))

    def test_missing_checking_move_is_rejected(self):
        with self.assertRaises(ValueError):
            verify_one_king_refutation(ONE_MATE, [('root', [])], 1)

    def test_attacking_move_with_missing_king(self):
        sfen = '4nk1nl/3+R5/4sp1S1/6Gpp/6P2/9/9/9/9 b Pr2b3g2s2n3l13p 7'
        board = shogi.Board(sfen)
        self.assertIsNone(board.king_squares[shogi.BLACK])
        self.assertIn(shogi.Move.from_usi('2c3b+'), board.legal_moves)

    def test_position_with_attacking_king_is_rejected(self):
        with self.assertRaises(ValueError):
            verify_one_king_refutation('4k4/9/9/9/9/9/9/9/4K4 b - 1', [('root', [])], 0)

    def test_one_king_mate_line_validation(self):
        verify_one_king_mate_line(ONE_MATE, ['4c4b+'])
        for line in ([], ['4c4a+'], ['4c4b+', '5a4a']):
            with self.subTest(line=line), self.assertRaises(ValueError):
                verify_one_king_mate_line(ONE_MATE, line)


if __name__ == '__main__':
    unittest.main()
