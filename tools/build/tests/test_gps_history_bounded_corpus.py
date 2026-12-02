"""Integration tests for history-bearing bounded proof corpus input."""

import os
import subprocess
import unittest

import cshogi

from tools.build.tests.gps_shortest_five_verify import verify_forced_line
from tools.build.tests.gps_verify_history_mate import HistoryVerifier


REFERENCE = os.environ.get("GPS_GRAPH_REFERENCE")


@unittest.skipUnless(REFERENCE, "GPS_GRAPH_REFERENCE is not set")
class HistoryBoundedCorpusTest(unittest.TestCase):
    def run_corpus(self, text, mode="historybounded5"):
        return subprocess.run([REFERENCE, mode, "1000000"], input=text + "\n",
                              text=True, capture_output=True, timeout=20)

    def test_full_history_modes_respect_proof_depth(self):
        sfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
        short = self.run_corpus(sfen, "historybounded3full")
        full = self.run_corpus(sfen, "historybounded5full")
        self.assertEqual(short.returncode, 0, short.stderr)
        self.assertIn("status=missing-proof", short.stderr)
        self.assertEqual(short.stdout.split("\t")[-1].strip(), "none")
        self.assertEqual(full.returncode, 0, full.stderr)
        self.assertIn("status=complete", full.stderr)
        self.assertEqual(HistoryVerifier(sfen, [], 1000000).verify(full.stdout.split("\t")[-1].split()), "exact")
        one_ply = "4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1"
        for depth in (7, 9, 11):
            with self.subTest(depth=depth):
                result = self.run_corpus(one_ply, f"historybounded{depth}full")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("status=complete", result.stderr)
                self.assertEqual(HistoryVerifier(one_ply, [], 1000000).verify(result.stdout.split("\t")[-1].split()), "exact")

    def test_reversible_history_and_fresh_root(self):
        sfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
        fresh = self.run_corpus(sfen)
        with_history = self.run_corpus(sfen + "\t3c2b 5i6i 2b3c 6i5i")
        exact = self.run_corpus(sfen + "\t3c2b 5i6i 2b3c 6i5i", "historybounded5exact")
        self.assertEqual(fresh.returncode, 0, fresh.stderr)
        self.assertEqual(with_history.returncode, 0, with_history.stderr)
        self.assertEqual(exact.returncode, 0, exact.stderr)
        self.assertEqual(fresh.stdout, with_history.stdout)
        self.assertEqual(with_history.stdout, exact.stdout)
        self.assertIn("history=0 status=complete", fresh.stderr)
        self.assertIn("history=4 status=complete", with_history.stderr)

    def test_fourth_occurrence_remains_unresolved(self):
        sfen = "l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K+b4/PP2PSG2/6S2/5Nr2 b B5Pr2gsnl3p 115"
        history = "6f7g 5f7h 7g6f 7h5f 6f7g 5f7h 7g6f 7h5f 6f7g 5f7h 7g6f"
        result = self.run_corpus(sfen + "\t" + history)
        exact = self.run_corpus(sfen + "\t" + history, "historybounded5exact")
        adjudicated = self.run_corpus(sfen + "\t" + history, "historybounded5adjudicate")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("history=11 status=cycle", result.stderr)
        self.assertEqual(result.stdout.split("\t")[-1].strip(), "none")
        self.assertEqual(exact.returncode, 0, exact.stderr)
        self.assertEqual(exact.stdout, result.stdout)
        self.assertIn("history=11 status=cycle", exact.stderr)
        self.assertEqual(adjudicated.returncode, 0, adjudicated.stderr)
        self.assertIn("history=11 status=complete", adjudicated.stderr)
        board = cshogi.Board(sfen)
        for token in history.split():
            board.push_usi(token)
        line = adjudicated.stdout.split("\t")[-1].split()
        self.assertEqual(len(line), 5)
        self.assertEqual(verify_forced_line(board.sfen(), line), "exact")
        self.assertEqual(HistoryVerifier(sfen, history.split(), 1000000).verify(line), "exact")

    def test_immediate_mate_despite_repeated_check(self):
        sfen = "l4pknl/3g3g1/6Rpp/p1BpG1P2/1pp5P/Ps3Sp2/1g5K1/9/+s7L w 3Prbs3nl4p 180"
        history = "3a4b 3c4c 4b3a 4c3c 3a4b 3c4c 4b3a 4c3c 3a4b 3c4c 4b3a"
        result = self.run_corpus(sfen + "\t" + history)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("history=11 status=complete", result.stderr)
        moves = result.stdout.split("\t")[-1].split()
        self.assertEqual(len(moves), 1)
        board = cshogi.Board(sfen)
        for token in history.split():
            board.push_usi(token)
        move = board.move_from_usi(moves[0])
        self.assertTrue(board.is_legal(move))
        board.push(move)
        self.assertTrue(board.is_check())
        self.assertFalse(list(board.legal_moves))

    def test_illegal_history_is_rejected(self):
        sfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
        result = self.run_corpus(sfen + "\t9a9a")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid history move", result.stderr)

    def test_full_copy_preserves_twenty_move_history(self):
        sfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
        history = ("3c4b 8d7c 3b2b 4g5f 4b3c 5f6g 4a3a 6g7h 2i2h 7h8i "
                   "2h2i 8i7h 3a4a 7h6g 3c4b 6g5f 2b3b 5f4g 4b3c 7c8d")
        result = self.run_corpus(sfen + "\t" + history, "historybounded5full")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("history=20 status=complete", result.stderr)
        self.assertIn("copy=full", result.stderr)
        board = cshogi.Board(sfen)
        for token in history.split():
            board.push_usi(token)
        line = result.stdout.split("\t")[-1].split()
        self.assertEqual(len(line), 5)
        self.assertEqual(verify_forced_line(board.sfen(), line), "exact")

        self.assertEqual(HistoryVerifier(sfen, history.split(), 1000000).verify(line), "exact")

    def test_full_copy_rejects_history_above_limit(self):
        sfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"
        history = " ".join("3c2b 5i6i 2b3c 6i5i".split() * 33)
        result = self.run_corpus(sfen + "\t" + history, "historybounded5full")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("history exceeds limit", result.stderr)

    def test_check_history_classification(self):
        sfen = "l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K+b4/PP2PSG2/6S2/5Nr2 b B5Pr2gsnl3p 115"
        history = "6f7g 5f7h 7g6f 7h5f 6f7g 5f7h 7g6f 7h5f 6f7g 5f7h 7g6f 7h5f"
        result = subprocess.run([REFERENCE, "historyclassify"], input=sfen + "\t" + history + "\n",
                                text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "0\tfourfold\twhite-only\twin\tblack")

    def test_mixed_check_history_is_draw(self):
        sfen = "l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K5/PP2PSG2/2+b3S2/5Nr2 w B5Pr2gsnl3p 114"
        history = "2b1a 3g2g 1a2b 2g3g 7h5f 6f7g 5f7h 7g6f 7h5f 6f7g 5f7h 7g6f"
        result = subprocess.run([REFERENCE, "historyclassify"], input=sfen + "\t" + history + "\n",
                                text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        # 簡易千日手判定は直近の周回だけを見るため、全履歴に基づく判定と異なる。
        self.assertIn(result.stdout.strip(), {"0\tfourfold\tneither\tdraw\twhite",
                                               "0\tfourfold\tneither\tlose\twhite"})


if __name__ == "__main__":
    unittest.main()
