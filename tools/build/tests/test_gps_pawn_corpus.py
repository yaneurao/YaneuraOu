"""Check reproducibility and basic validity of artificial pawn-drop positions."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

SCRIPT = Path(__file__).with_name("gps_pawn_corpus.py")


@unittest.skipUnless(importlib.util.find_spec("cshogi"), "requires cshogi")
class GpsPawnCorpusTest(unittest.TestCase):
    def test_reproducible_positions(self):
        import cshogi

        command = [sys.executable, str(SCRIPT), "50", "20261202"]
        first = subprocess.run(command, text=True, capture_output=True, check=True, timeout=10)
        second = subprocess.run(command, text=True, capture_output=True, check=True, timeout=10)
        self.assertEqual(first.stdout, second.stdout)
        positions = first.stdout.splitlines()
        self.assertEqual(len(positions), 50)
        turns = set()
        for sfen in positions:
            board = cshogi.Board(sfen)
            self.assertTrue(board.is_ok(), sfen)
            self.assertFalse(board.is_check(), sfen)
            self.assertEqual(board.pieces_in_hand[board.turn][cshogi.HPAWN], 1)
            turns.add(board.turn)
        self.assertEqual(turns, {cshogi.BLACK, cshogi.WHITE})


if __name__ == "__main__":
    unittest.main()
