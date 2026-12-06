import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nnue_dummy_gen import parse_arch


class CyfArchTest(unittest.TestCase):
    def test_independent_features_and_ft_width(self):
        for ft8 in (False, True):
            for options in ((), ('EK',), ('ThreatFull',), ('ThreatFull', 'NEE'),
                            ('ThreatFull', 'EK'), ('ThreatFull', 'NEE', 'EK')):
                parts = ['SFNN'] + (['FT8'] if ft8 else []) + ['halfkahm2', 'CYF']
                parts += list(options) + ['2304', '15', '64', 'k21k21', 'progress8']
                with self.subTest(ft8=ft8, options=options):
                    result = parse_arch('_'.join(parts))
                    self.assertEqual(result['cyf'], [option.upper() for option in options])
                    self.assertEqual(result['ft8'], ft8)
                    self.assertEqual(result['transformed_dims'], 2304)
                    self.assertEqual(result['layer_stacks'], 21 * 21 * 8)

    def test_ft8_without_cyf_features(self):
        result = parse_arch('SFNN_FT8_halfkahm2_1024_15_64_progress8')
        self.assertEqual(result['cyf'], [])
        self.assertTrue(result['ft8'])

    def test_invalid_nee_and_width(self):
        for arch in ('SFNN_FT8_halfkahm2_CYF_NEE_1024_15_64_progress8',
                     'SFNN_halfkahm2_CYF_EK_1000_15_64_progress8'):
            with self.subTest(arch=arch), self.assertRaises(ValueError):
                parse_arch(arch)


if __name__ == '__main__':
    unittest.main()
