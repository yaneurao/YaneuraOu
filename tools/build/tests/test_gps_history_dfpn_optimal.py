"""Check that a legal mating witness is not mistaken for an optimal line."""

import os
import subprocess
import unittest

from tools.build.tests.gps_history_dfpn_compare import check_witness
from tools.build.tests.gps_shortest_five_verify import legal_move
from tools.build.tests.gps_verify_history_mate import HistoryVerifier
from tools.build.tests.gps_compare_mate_lines import classify


SFEN = "6+Rnl/4pg3/p4S1kp/1pP1S1pp1/9/4L4/PPN1gPP1P/2K1S+r2L/L8 w 2BG2N2Pgs4p 110"
WITNESS = "4h5h 7h7i 5h6h 7i8i G*7i".split()
OPTIMAL = "4h5h P*6h 5h6h 7h8i G*7i".split()
REFERENCE = os.environ.get("GPS_GRAPH_REFERENCE")


class WitnessVerificationTest(unittest.TestCase):
    def test_five_ply_witness_can_contain_a_nonoptimal_attack(self):
        self.assertTrue(check_witness(SFEN, WITNESS, 5))
        self.assertEqual(HistoryVerifier(SFEN, [], 1000000).verify(WITNESS), "not-optimal")
        self.assertEqual(HistoryVerifier(SFEN, [], 1000000).verify(OPTIMAL), "exact")
        verifier = HistoryVerifier(SFEN, [], 1000000)
        for token in WITNESS[:2]:
            verifier.push(legal_move(verifier.board, token))
        self.assertEqual(verifier.search(3), 1)


@unittest.skipUnless(REFERENCE, "GPS_GRAPH_REFERENCE is not set")
class PrototypeCertificateTest(unittest.TestCase):
    def run_prototype(self, sfen, depth, nodes):
        result = subprocess.run([REFERENCE, f"historydfpn{depth}", str(nodes)], input=sfen + "\t\n",
                                text=True, capture_output=True, check=True, timeout=20)
        fields = result.stdout.rstrip("\n").split("\t")
        self.assertEqual(len(fields), 5, result.stdout)
        self.assertEqual(fields[2], "1")
        return result.stderr, fields[3].split(), fields[4].split()

    def test_five_ply_certificate_is_never_cooperative(self):
        log, witness, optimal = self.run_prototype(SFEN, 5, 100000)
        self.assertIn("status=mate", log)
        self.assertTrue(check_witness(SFEN, witness, 5))
        if optimal != ["none"]:
            self.assertIn("optimal=1", log)
            self.assertEqual(HistoryVerifier(SFEN, [], 1000000).verify(optimal), "exact")
        else:
            self.assertIn("optimal=0", log)

    def test_refinement_confirms_the_five_ply_optimal_line(self):
        result = subprocess.run([REFERENCE, "historydfpn5refine", "100000"], input=SFEN + "\t\n",
                                text=True, capture_output=True, check=True, timeout=20)
        fields = result.stdout.rstrip("\n").split("\t")
        self.assertEqual(len(fields), 5)
        self.assertEqual(fields[2], "1")
        self.assertLessEqual(int(fields[1]), 100000)
        self.assertIn("status=mate", result.stderr)
        self.assertIn("optimal=1", result.stderr)
        self.assertRegex(result.stderr, r"proven-defenses=[1-9]\d*")
        self.assertRegex(result.stderr, r"refuted-attacks=[1-9]\d*")
        self.assertTrue(check_witness(SFEN, fields[3].split(), 5))
        self.assertEqual(HistoryVerifier(SFEN, [], 1000000).verify(fields[4].split()), "exact")

    def test_refinement_reuses_proved_children_of_an_unresolved_branch(self):
        sfen = "ln1S2k1l/3g2s2/pBppp3n/1L3R3/5N2p/1P3SP1P/P2PPP3/2SK2G2/1N1G4L b G6Prb 83"
        result = subprocess.run([REFERENCE, "historydfpn11refine", "24500"], input=sfen + "\t\n",
                                text=True, capture_output=True, check=True, timeout=20)
        fields = result.stdout.rstrip("\n").split("\t")
        self.assertEqual(len(fields), 5)
        self.assertEqual(fields[2], "1")
        self.assertLessEqual(int(fields[1]), 24500)
        self.assertIn("status=mate", result.stderr)
        self.assertIn("optimal=1", result.stderr)
        self.assertEqual(len(fields[4].split()), 11)
        self.assertEqual(classify(sfen, fields[4].strip()), "exact")

    def test_one_ply_is_certified_and_limit_returns_no_line(self):
        sfen = "4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1"
        log, witness, optimal = self.run_prototype(sfen, 1, 100000)
        self.assertIn("status=mate", log)
        self.assertIn("optimal=1", log)
        self.assertEqual(len(witness), 1)
        self.assertEqual(HistoryVerifier(sfen, [], 1000000).verify(optimal), "exact")
        log, witness, optimal = self.run_prototype(sfen, 1, 1)
        self.assertIn("status=node-limit", log)
        self.assertEqual(witness, ["none"])
        self.assertEqual(optimal, ["none"])


if __name__ == "__main__":
    unittest.main()
