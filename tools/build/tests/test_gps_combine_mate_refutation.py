"""Test structure and boundary checks for paired proof-tree lines."""

import unittest

from tools.build.tests.gps_combine_mate_refutation import combine_verified_trees


MATE = [('root', [1]), ('A', [2, 5]), ('B', [3]), ('C', [4]), ('D', [7]),
        ('other', [6]), ('unused', []), ('E', [])]
REFUTATION = [('root', [1]), ('A', [2]), ('B', [3]), ('C', [])]


class CombineTest(unittest.TestCase):
    def test_selects_refutation_defense_and_finishes_mate(self):
        self.assertEqual(combine_verified_trees(MATE, REFUTATION, 3), ['A', 'B', 'C', 'D', 'E'])

    def test_rejects_disagreement_and_incomplete_structures(self):
        for mate, refutation, plies in (
            (MATE, REFUTATION, 2),
            (MATE, [('root', [1]), ('wrong', [])], 3),
            (MATE, [('root', [1]), ('A', [2]), ('wrong', [3]), ('C', [])], 3),
            (MATE, [('root', [1]), ('A', [2, 2]), ('B', [3]), ('C', [])], 3),
            (MATE, [('root', [1]), ('A', [2]), ('B', [3]), ('C', [0])], 3),
        ):
            with self.subTest(mate=mate, refutation=refutation, plies=plies):
                with self.assertRaises(ValueError):
                    combine_verified_trees(mate, refutation, plies)


if __name__ == '__main__':
    unittest.main()
