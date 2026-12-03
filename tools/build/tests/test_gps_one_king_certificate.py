"""Check the paired-board verification used for one-king proof trees."""

import unittest

from tools.build.tests.gps_verify_certificate_cshogi import verify_one_king_certificate_with_added_king


ONE = '4k4/9/3LGL3/9/9/9/9/9/9 b G 1'
TWO = '4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1'
PROOF = [('root', [1]), ('4c4b+', [])]


class OneKingCertificateTest(unittest.TestCase):
    def test_proof_and_unchanged_original(self):
        self.assertEqual(verify_one_king_certificate_with_added_king(ONE, TWO, PROOF, 1, 44), (2, 1))

    def test_invalid_certificates_or_boards_are_rejected(self):
        for original, added, proof, square in (
            (ONE, TWO, [('root', [])], 44),
            (ONE, TWO, [('root', [1]), ('4c4a+', [])], 44),
            (ONE, TWO, PROOF, 80),
            (TWO, TWO, PROOF, 44),
            (ONE, '4k4/9/3LGL3/9/9/9/9/9/4K4 b GS 1', PROOF, 44),
        ):
            with self.subTest(original=original, added=added, proof=proof, square=square):
                with self.assertRaises(ValueError):
                    verify_one_king_certificate_with_added_king(original, added, proof, 1, square)


if __name__ == '__main__':
    unittest.main()
