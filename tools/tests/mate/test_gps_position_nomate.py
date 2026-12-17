"""Exercise the limited independent non-mate proof used by the GPS corpus."""
from pathlib import Path
import json
import tempfile
import unittest

from gps_position_parallel_corpus import verify_known_mate, verify_nomate_graph, verify_nomate_graphs, verify_nomate_one_reply


class NoMateOneReplyTest(unittest.TestCase):
    def test_nonmate_positions_have_checking_moves_and_witnesses(self):
        path = Path(__file__).parent / 'data' / 'gps_position_no_mate_one_reply.sfen'
        rows = path.read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(rows), 100)
        for row in rows:
            label, sfen = row.split('\t')
            with self.subTest(label=label):
                status, witnesses = verify_nomate_one_reply(sfen)
                self.assertEqual(status, 'verified')
                self.assertTrue(witnesses)

    def test_known_mate_is_not_certified_as_nonmate(self):
        sfen = 'l5+R1l/4kS3/p4pnpp/2Pppb3/6p1P/P2s5/NP2+nPPR1/2+bS2GK1/L6NL b 3GSP4p 93'
        self.assertEqual(verify_nomate_one_reply(sfen), ('unresolved', []))
        self.assertEqual(verify_known_mate(sfen, 3, 100000)[0], 'verified')
        self.assertEqual(verify_known_mate(sfen, 3, 1)[0], 'unresolved')

    def test_known_nonmate_is_not_certified_as_mate(self):
        sfen = '4k4/9/9/9/9/9/9/9/4K4 b - 1'
        self.assertEqual(verify_known_mate(sfen, 3, 100000)[0], 'not-proven')

    def test_one_king_position_is_unsupported(self):
        self.assertEqual(verify_nomate_one_reply('4k4/9/9/9/9/9/9/9/9 b - 1'), ('unsupported', []))

    def test_graph_certificate_must_match_input_position(self):
        path = Path(__file__).parent / 'data' / 'gps_cycle_no_mate.json'
        root = '9/9/k8/9/K8/2b6/9/b8/9 w p 1'
        self.assertEqual(verify_nomate_graph(root, path), 446)
        with self.assertRaisesRegex(ValueError, 'root differs'):
            verify_nomate_graph('4k4/9/9/9/9/9/9/9/4K4 b - 1', path)

    def test_labeled_graph_certificates_match_all_positions(self):
        data = Path(__file__).parent / 'data'
        positions = [line.split('\t') for line in (data / 'gps_cycle_no_mate_123.sfen').read_text().splitlines()]
        proofs = data / 'gps_cycle_no_mate_123.jsonl'
        states = verify_nomate_graphs(positions, proofs)
        self.assertEqual(len(states), 123)
        self.assertTrue(all(count > 0 for count in states))
        with tempfile.TemporaryDirectory() as directory:
            wrong = Path(directory) / 'wrong.jsonl'
            row = json.loads(proofs.read_text().splitlines()[0])
            row['label'] = 'incorrect'
            wrong.write_text(json.dumps(row) + '\n')
            with self.assertRaisesRegex(ValueError, 'label differs'):
                verify_nomate_graphs(positions[:1], wrong)
            with self.assertRaisesRegex(ValueError, 'count differs'):
                verify_nomate_graphs(positions[:2], wrong)


if __name__ == '__main__':
    unittest.main()
