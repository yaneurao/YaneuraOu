"""Test conservative non-mate certificates, including a reachable cycle."""
import json
from pathlib import Path
import tempfile
import unittest

import cshogi

from gps_cycle_certificate import UNKNOWN, check_position, possibly_mate
from gps_cycle_verify_certificate import verify_certificate


class CycleCertificateTest(unittest.TestCase):
    def test_fixed_point_and_unknown_frontier(self):
        self.assertFalse(possibly_mate([0, 1], [[1], [0]], 0))
        self.assertTrue(possibly_mate([0, 1], [[1], None], 0))
        self.assertFalse(possibly_mate([0, 1, 0], [[1], [UNKNOWN, 2], []], 0))
        self.assertTrue(possibly_mate([0, 1], [[1], []], 0))
        with self.assertRaises(ValueError):
            possibly_mate([0], [[1]], 0)

    def test_cycle_fixture_and_omitted_root(self):
        path = Path(__file__).parent.parent / 'data' / 'gps_cycle_no_mate.json'
        proof = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(verify_certificate(proof, require_structural=True), 446)
        damaged = dict(proof, positions=[s for s in proof['positions']
                                        if s.split()[:3] != proof['root'].split()[:3]])
        with self.assertRaisesRegex(ValueError, 'root missing'):
            verify_certificate(damaged, require_structural=True)

        positions = {' '.join(s.split()[:3]): s for s in proof['positions']}
        root = ' '.join(proof['root'].split()[:3])
        attacker = cshogi.Board(proof['root']).turn
        edges = {}
        for key, sfen in positions.items():
            board = cshogi.Board(sfen)
            attacking = board.turn == attacker
            edges[key] = []
            for move in list(board.legal_moves):
                board.push(move)
                gives_check = board.is_check()
                child = ' '.join(board.sfen().split()[:3])
                board.pop()
                if child in positions and (gives_check if attacking else not gives_check):
                    edges[key].append(child)
        seen, active = set(), set()

        def has_cycle(key):
            if key in active:
                return True
            if key in seen:
                return False
            seen.add(key)
            active.add(key)
            result = any(has_cycle(child) for child in edges[key])
            active.remove(key)
            return result

        self.assertTrue(has_cycle(root), 'fixture must have a reachable legal cycle')

    def test_bounded_graph_and_export(self):
        root = '9/9/k8/9/K8/2b6/9/b8/9 w p 1'
        self.assertEqual(check_position(root, 1)[0], 'unknown')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'proof.json'
            result, states, frontier, _ = check_position(root, 20000, path)
            self.assertEqual(result, 'nomate')
            self.assertEqual(states, 20000)
            self.assertGreater(frontier, 0)
            self.assertEqual(verify_certificate(json.loads(path.read_text()), require_structural=True), 446)

    def test_cpp_graph_witness(self):
        path = Path(__file__).parent.parent / 'data' / 'gps_cycle_no_mate_cpp.json'
        proof = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(proof['root'], '9/9/k8/9/K8/2b6/9/b8/9 w p 1')
        self.assertEqual(verify_certificate(proof, require_structural=True), 456)


if __name__ == '__main__':
    unittest.main()
