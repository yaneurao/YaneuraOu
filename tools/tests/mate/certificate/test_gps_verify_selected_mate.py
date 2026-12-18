"""Regression tests for independent selected-first-move verification."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from gps_shortest_five_verify import legal_move
from gps_verify_selected_mate import NoRepeatedPosition, contradicts_returned_line, verify_first_move


class SelectedMateTest(unittest.TestCase):
    def test_first_move_and_depth_limit(self):
        sfen = 'l6nl/3r1skg1/p+R1pPb3/5pppp/PN1n5/2p5P/1P1P1PP2/2G2+pS2/L1SK1G1NL w Bgs3p 76'
        status, nodes = verify_first_move(sfen, 'S*5h', 7, 200000)
        self.assertEqual(status, 'verified')
        self.assertGreater(nodes, 1)
        self.assertEqual(verify_first_move(sfen, 'S*5h', 1, 200000)[0], 'not-proven-within-depth')
        self.assertEqual(verify_first_move(sfen, 'S*5h', 7, 1)[0], 'unresolved')
        self.assertEqual(verify_first_move(sfen, '9z9z', 7, 200000)[0], 'invalid-first-move')
        for depth in (1, 3, 5, 7):
            fast = verify_first_move(sfen, 'S*5h', depth, 200000, fast=True)
            full = verify_first_move(sfen, 'S*5h', depth, 200000, fast=False)
            self.assertEqual(fast[0], full[0])

    def test_shallow_failure_is_not_a_refutation_of_a_longer_line(self):
        self.assertFalse(contradicts_returned_line('not-proven-within-depth', 7, 7))
        self.assertTrue(contradicts_returned_line('not-proven-within-depth', 7, 7, True))
        self.assertFalse(contradicts_returned_line('not-proven-within-depth', 9, 7, True))
        self.assertFalse(contradicts_returned_line('unresolved', 7, 7))
        self.assertTrue(contradicts_returned_line('invalid-first-move', 9, 7))

    def test_missing_fast_candidate_uses_complete_search(self):
        class AlwaysMisses(NoRepeatedPosition):
            def immediate_candidate(self):
                return 0

        sfen = 'l6nl/3r1skg1/p+R1pPb3/5pppp/PN1n5/2p5P/1P1P1PP2/2G2+pS2/L1SK1G1NL w Bgs3p 76'
        verifier = AlwaysMisses(sfen, [], 200000, any_mate=True)
        verifier.push(legal_move(verifier.board, 'S*5h'))
        self.assertIsInstance(verifier.search(6), int)

    def test_dfpn_is_only_an_ordering_hint(self):
        sfen = 'l6nl/3r1skg1/p+R1pPb3/5pppp/PN1n5/2p5P/1P1P1PP2/2G2+pS2/L1SK1G1NL w Bgs3p 76'
        stats = {}
        status, _ = verify_first_move(sfen, 'S*5h', 7, 200000, hint_node_limit=100000, hint_stats=stats)
        self.assertEqual(status, 'verified')
        self.assertIn('found', stats)
        self.assertLessEqual(stats['nodes'], 100000)

        class InvalidHint:
            def get_move(self, board):
                return -1

        verifier = NoRepeatedPosition(sfen, [], 200000, any_mate=True, fast=False)
        verifier.push(legal_move(verifier.board, 'S*5h'))
        verifier.hint_solver = InvalidHint()
        self.assertIsInstance(verifier.search(6), int)

        class LegalButUntrustedHint:
            def get_move(self, board):
                moves = list(board.legal_moves)
                return moves[-1] if moves else 0

        verifier = NoRepeatedPosition(sfen, [], 200000, any_mate=True, fast=False)
        verifier.push(legal_move(verifier.board, 'S*5h'))
        verifier.hint_solver = LegalButUntrustedHint()
        # The same first move is not mate within three plies; a legal hint
        # must not turn it into a proof.
        self.assertIsNone(verifier.search(2))

    def test_line_depth_and_deduplication_across_inputs(self):
        sfen = 'l6nl/3r1skg1/p+R1pPb3/5pppp/PN1n5/2p5P/1P1P1PP2/2G2+pS2/L1SK1G1NL w Bgs3p 76'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = []
            for threads in (1, 4):
                path = root / f'{threads}.jsonl'
                row = dict(label='sample', sfen=sfen, threads=threads, status='verified line',
                           moves=['S*5h', '4i5h', '4h5h', '6i5h', 'G*5g', '5h4i', 'G*4h'])
                path.write_text(json.dumps(row) + '\n', encoding='utf-8')
                inputs.append(path)
            output = root / 'proofs.jsonl'
            script = Path(__file__).with_name('gps_verify_selected_mate.py')
            completed = subprocess.run([sys.executable, str(script), *(str(p) for p in inputs),
                                        '--line-depth', '--output', str(output)],
                                       check=True, capture_output=True, text=True)
            summary = json.loads(completed.stdout)
            rows = [json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()]
            self.assertEqual(summary['unique_checks'], 1)
            self.assertEqual([row['proof_depth'] for row in rows], [7, 7])
            self.assertEqual([row['status'] for row in rows], ['verified', 'verified'])


if __name__ == '__main__':
    unittest.main()
