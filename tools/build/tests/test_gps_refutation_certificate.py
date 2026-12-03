"""Check bounded-refutation validation without accepting incomplete trees."""

import unittest

from tools.build.tests.gps_verify_refutation_cshogi import verify_refutation


NO_CHECK = '4k4/9/9/9/9/9/9/9/4K4 b - 1'
ONE_MATE = '4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1'


class RefutationCertificateTest(unittest.TestCase):
    def test_no_checking_moves_is_a_valid_leaf(self):
        self.assertEqual(verify_refutation(NO_CHECK, [('root', [])], 21), (1, 0))

    def test_depth_limit_is_a_valid_leaf(self):
        self.assertEqual(verify_refutation(ONE_MATE, [('root', [])], 0), (1, 0))

    def test_missing_attacks_and_unreachable_nodes_are_rejected(self):
        for sfen, rows, plies in (
            (ONE_MATE, [('root', [])], 1),
            (NO_CHECK, [('root', []), ('4i4h', [])], 21),
            (NO_CHECK, [('root', [1]), ('4i4h', [])], 21),
            (NO_CHECK, [('root', [0])], 21),
        ):
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    verify_refutation(sfen, rows, plies)


if __name__ == '__main__':
    unittest.main()
