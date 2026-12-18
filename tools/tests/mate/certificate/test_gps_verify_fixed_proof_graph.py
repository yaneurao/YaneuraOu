"""Regression tests for independently verifying fixed-witness mate graphs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import shogi


SCRIPT = Path(__file__).with_name('gps_verify_fixed_proof_graph.py')
ROOT = 'l5+R1l/4kS3/p4pnpp/2Pppb3/6p1P/P2s5/NP2+nPPR1/2+bS2G2/L6NL b 3GSP4p 93'


def three_ply_graph():
    """A three-ply mate whose defender has exactly two legal responses."""
    board = shogi.Board(ROOT)
    rows = [[board.sfen(), '3a4a', 3]]
    board.push_usi('3a4a')
    assert {move.usi() for move in board.legal_moves} == {'5b6b', '5b6c'}
    rows.append([board.sfen(), '5b6b', 2])
    for defense in ('5b6b', '5b6c'):
        board.push_usi(defense)
        rows.append([board.sfen(), 'G*7c', 1])
        board.push_usi('G*7c')
        assert board.is_checkmate()
        rows.append([board.sfen(), '-', 0])
        board.pop()
        board.pop()
    return rows


def unequal_defense_graph():
    """The first defense takes five plies; the second takes three."""
    board = shogi.Board(ROOT)
    rows = [[board.sfen(), '3a4a', 5]]
    board.push_usi('3a4a')
    rows.append([board.sfen(), '5b6b', 4])
    board.push_usi('5b6b')
    rows.append([board.sfen(), '4a5a', 3])
    board.push_usi('4a5a')
    assert {move.usi() for move in board.legal_moves} == {'6b7b', '6b6c'}
    rows.append([board.sfen(), '6b7b', 2])
    for defense in ('6b7b', '6b6c'):
        board.push_usi(defense)
        rows.append([board.sfen(), 'G*7c', 1])
        board.push_usi('G*7c')
        assert board.is_checkmate()
        rows.append([board.sfen(), '-', 0])
        board.pop()
        board.pop()
    board.pop()
    board.pop()
    board.push_usi('5b6c')
    rows.append([board.sfen(), 'G*7c', 1])
    board.push_usi('G*7c')
    assert board.is_checkmate()
    rows.append([board.sfen(), '-', 0])
    return rows


class FixedProofGraphVerifierTest(unittest.TestCase):
    def verify(self, rows, root=ROOT):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            root_file = directory / 'root.sfen'
            graph_file = directory / 'graph.tsv'
            root_file.write_text(root + '\n', encoding='utf-8')
            graph_file.write_text(''.join('\t'.join(map(str, row)) + '\n' for row in rows), encoding='utf-8')
            return subprocess.run([sys.executable, str(SCRIPT), str(root_file), str(graph_file)],
                                  capture_output=True, text=True, check=False)

    def test_complete_graph(self):
        result = self.verify(three_ply_graph())
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual((summary['nodes'], summary['edges'], summary['root_depth']), (6, 5, 3))

    def test_missing_defense_branch_is_rejected(self):
        rows = three_ply_graph()
        result = self.verify(rows[:4])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('missing child', result.stderr)

    def test_illegal_attack_and_defense_are_rejected(self):
        rows = three_ply_graph()
        rows[0][1] = '3a3i'
        result = self.verify(rows)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('illegal attack', result.stderr)
        rows = three_ply_graph()
        rows[1][1] = '5b5c'
        result = self.verify(rows)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('invalid defense choice', result.stderr)

    def test_bad_depth_and_duplicate_are_rejected(self):
        rows = three_ply_graph()
        rows[1][2] = 3
        result = self.verify(rows)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('cycle or inconsistent depth', result.stderr)
        rows = three_ply_graph()
        result = self.verify(rows + [rows[0]])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('duplicate node', result.stderr)

    def test_selected_defense_must_be_a_longest_branch(self):
        rows = unequal_defense_graph()
        result = self.verify(rows)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['root_depth'], 5)
        rows[1][1] = '5b6c'
        result = self.verify(rows)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('defense is not a longest line', result.stderr)

    def test_bad_terminal_and_missing_root_are_rejected(self):
        rows = three_ply_graph()
        rows[3][1] = '5b6b'
        result = self.verify(rows)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('invalid terminal', result.stderr)
        result = self.verify(rows[1:])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('missing root', result.stderr)


if __name__ == '__main__':
    unittest.main()
