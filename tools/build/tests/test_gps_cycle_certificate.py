"""Tests for conservative cycle-certificate graph analysis."""

import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.build.tests.gps_cycle_certificate import UNKNOWN, check_position, possibly_mate
from tools.build.tests.gps_cycle_verify_certificate import structural_problem, verify_certificate, verify_witness_rows
from tools.build.tests.gps_cycle_fallback_verify import verify_fallback, verify_reference_results


class CycleGraphTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("GPS_GRAPH_REFERENCE"), "requires GPS_GRAPH_REFERENCE")
    def test_corpus_check_estimate_requires_a_legal_check(self):
        reference = os.environ["GPS_GRAPH_REFERENCE"]
        root = "9/9/9/9/4k4/9/9/9/K8 b RNL 1"
        result = subprocess.run([reference, "estimate"], input=root + "\tR*5g\n", text=True,
                                capture_output=True, check=True, timeout=30)
        self.assertEqual(result.stdout, "255 7 7 2 0\n")
        invalid = subprocess.run([reference, "estimate"], input=root + "\tR*1a\n", text=True,
                                 capture_output=True, timeout=30)
        self.assertNotEqual(invalid.returncode, 0)

    def test_attacker_cycle_is_not_mate(self):
        self.assertFalse(possibly_mate([0, 1], [[1], [0]], 0))

    def test_frontier_makes_attacker_optimistic(self):
        self.assertTrue(possibly_mate([0, 1], [[1], None], 0))
        self.assertFalse(possibly_mate([0, 1, 0], [[1], [0, 2], None], 0))

    def test_defender_needs_all_replies_to_mate(self):
        self.assertTrue(possibly_mate([0, 1], [[1], []], 0))
        self.assertFalse(possibly_mate([0, 1, 0, 1], [[1], [2, 3], [], []], 0))

    def test_duplicate_edges_and_invalid_input(self):
        self.assertTrue(possibly_mate([0, 1, 0], [[1], [2, 2], None], 0))
        with self.assertRaises(ValueError):
            possibly_mate([0], [[1]], 0)

    def test_unknown_move_does_not_hide_a_defender_refutation(self):
        self.assertTrue(possibly_mate([0], [[UNKNOWN]], 0))
        self.assertTrue(possibly_mate([0, 1], [[1], [UNKNOWN]], 0))
        self.assertFalse(possibly_mate([0, 1, 0], [[1], [UNKNOWN, 2], []], 0))
        self.assertTrue(possibly_mate([0, 1, 0], [[1], [UNKNOWN, 2], [UNKNOWN]], 0))

    @unittest.skipUnless(importlib.util.find_spec("cshogi"), "requires cshogi")
    def test_real_positions(self):
        nomate = "4k4/9/9/9/9/9/9/9/4K4 b - 1"
        mate = "4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1"
        repetition = "9/9/k8/9/K8/2b6/9/b8/9 w p 1"
        self.assertEqual(check_position(nomate, 10)[0], "nomate")
        self.assertEqual(check_position(mate, 1000)[0], "unknown")
        self.assertEqual(check_position(repetition, 20000)[0], "nomate")
        self.assertEqual(check_position(repetition, 1)[0], "unknown")
        countercheck = "4r4/9/9/9/5k3/9/9/9/4K4 b G 1"
        result, states, frontier, _ = check_position(countercheck, 20000)
        self.assertEqual(result, "nomate")
        self.assertLess(states, 20000)
        self.assertGreater(frontier, 0)

    @unittest.skipUnless(importlib.util.find_spec("cshogi"), "requires cshogi")
    def test_independent_structural_filter_rejects_unreachable_piece_layouts(self):
        import cshogi

        cases = (
            ("4k4/9/9/9/9/9/9/9/4K4 b - 1", None),
            ("+P3k4/9/9/9/9/9/9/9/4K4 b - 1", None),
            ("4k4/9/9/9/9/9/9/4r4/4K4 b - 1", None),
            ("4k4/9/9/9/9/9/9/9/9 b - 1", "missing-king"),
            ("4k4/9/9/9/9/9/9/9/3KK4 b - 1", "extra-king"),
            ("4k4/9/9/9/4P4/4P4/9/9/4K4 b - 1", "double-pawn"),
            ("P3k4/9/9/9/9/9/9/9/4K4 b - 1", "dead-piece"),
            ("4k4/9/9/9/9/9/9/9/p3K4 b - 1", "dead-piece"),
            ("4k4/9/9/9/9/9/9/9/4K4 b 3R 1", "too-many-pieces"),
        )
        for sfen, expected in cases:
            self.assertEqual(structural_problem(cshogi.Board(sfen)), expected)
        invalid_root = cases[5][0]
        certificate = {"format": "gps-nomate-graph-v1", "root": invalid_root, "positions": [invalid_root]}
        self.assertEqual(verify_certificate(certificate), 1)
        with self.assertRaisesRegex(ValueError, "double-pawn"):
            verify_certificate(certificate, require_structural=True)
        witness = "0\tnomate\t0\t" + json.dumps(certificate)
        with self.assertRaisesRegex(ValueError, "double-pawn"):
            verify_witness_rows([witness], positions=[invalid_root], require_structural=True)
        with self.assertRaisesRegex(ValueError, "double-pawn"):
            verify_fallback([invalid_root], ["0\t1\t1\tnone"], ["0\t1\t1\tnomate"],
                            [witness], require_structural=True)

    @unittest.skipUnless(importlib.util.find_spec("cshogi"), "requires cshogi")
    def test_certificate_can_be_checked_independently(self):
        repetition = "9/9/k8/9/K8/2b6/9/b8/9 w p 1"
        mate = "4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "certificate.json"
            self.assertEqual(check_position(repetition, 20000, output)[0], "nomate")
            certificate = json.loads(output.read_text(encoding="utf-8"))
            self.assertGreater(verify_certificate(certificate), 1)
            reference = os.environ.get("GPS_GRAPH_REFERENCE")
            if reference:
                self.assertEqual(verify_certificate(certificate, reference), len(certificate["positions"]))
            original = output.read_text(encoding="utf-8")
            self.assertEqual(check_position(mate, 1, output)[0], "unknown")
            self.assertEqual(output.read_text(encoding="utf-8"), original)
            certificate["positions"] = [mate]
            certificate["root"] = mate
            with self.assertRaises(ValueError):
                verify_certificate(certificate)

    @unittest.skipUnless(importlib.util.find_spec("cshogi"), "requires cshogi")
    def test_yaneuraou_reference_rejects_missing_transition(self):
        root = "4k4/9/9/9/9/9/9/9/4K4 b - 1"
        certificate = {"format": "gps-nomate-graph-v1", "root": root, "positions": [root]}
        response = SimpleNamespace(stdout="0\t0\t1\t5i5h;1;4k4/9/9/9/9/9/9/4K4/9 w - 2\n")
        with patch("tools.build.tests.gps_cycle_verify_certificate.subprocess.run", return_value=response):
            with self.assertRaisesRegex(ValueError, "checking continuation missing"):
                verify_certificate(certificate, "reference")

    @unittest.skipUnless(importlib.util.find_spec("cshogi"), "requires cshogi")
    def test_batch_witness_validation(self):
        root = "4k4/9/9/9/9/9/9/9/4K4 b - 1"
        mate = "4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1"
        certificate = {"format": "gps-nomate-graph-v1", "root": root, "positions": [root]}
        first = "0\tnomate\t1\t" + json.dumps(certificate)
        second = "1\tunknown\t0\tnull"
        self.assertEqual(verify_witness_rows([first, second], positions=[root, mate]), (1, 1, 1, 1))
        for rows, positions in (([first], [root, mate]),
                                ([first, second.replace("1\t", "2\t", 1)], [root, mate]),
                                ([first, "1\tunknown\t1\tnull"], [root, mate]),
                                ([first, second], [mate, root])):
            with self.assertRaises(ValueError):
                verify_witness_rows(rows, positions=positions)

    def test_fallback_reference_results_reject_conflicts(self):
        results = ["0\t10\t1\t7g7f", "1\t20\t1\tnomate", "2\t30\t1\tnone", "3\t40\t1\t2g2f"]
        reference = ["1 100", "2 200", "2 300", "0 400"]
        self.assertEqual(verify_reference_results(results, reference), (1, 1, 2))
        for bad in (["2 100", *reference[1:]], ["1 100", "1 200", *reference[2:]],
                    ["1 100", "2 nope", *reference[2:]], reference[:-1]):
            with self.assertRaises(ValueError):
                verify_reference_results(results, bad)

    @unittest.skipUnless(importlib.util.find_spec("cshogi"), "requires cshogi")
    def test_batch_fallback_verification_rejects_missing_and_unexpected_witnesses(self):
        root = "4k4/9/9/9/9/9/9/9/4K4 b - 1"
        positions = [root, root]
        certificate = {"format": "gps-nomate-graph-v1", "root": root, "positions": [root]}
        witness = "0\tnomate\t1\t" + json.dumps(certificate)
        baseline = ["0\t10\t1\tnone", "1\t20\t1\tnomate"]
        combined = ["0\t10\t1\tnomate", "1\t20\t1\tnomate"]
        witnesses = [witness, "1\tunknown\t0\tnull"]
        self.assertEqual(verify_fallback(positions, baseline, combined, witnesses), (1, 1, 1, 1))
        counted = ["0\t15\t1\tnomate", combined[1]]
        self.assertEqual(verify_fallback(positions, baseline, counted, witnesses, graph_node_limit=50), (1, 1, 1, 1))
        with self.assertRaises(ValueError):
            verify_fallback(positions, baseline, counted, witnesses)
        with self.assertRaises(ValueError):
            verify_fallback(positions, baseline, counted, witnesses, graph_node_limit=14)
        with self.assertRaises(ValueError):
            verify_fallback(positions, baseline, [counted[0], "1\t21\t1\tnomate"], witnesses, graph_node_limit=50)
        bad_cases = (
            (baseline, ["0\t11\t1\tnomate", combined[1]], witnesses),
            (baseline, ["0\t10\t0\tnomate", combined[1]], witnesses),
            (baseline, combined, ["0\tunknown\t0\tnull", witnesses[1]]),
            (baseline, combined, [witness, "1\tnomate\t0\t" + json.dumps(certificate)]),
            (baseline, [combined[0], "1\t20\t1\tnone"], witnesses),
        )
        for before, after, proofs in bad_cases:
            with self.assertRaises(ValueError):
                verify_fallback(positions, before, after, proofs)

    @unittest.skipUnless(os.environ.get("GPS_GRAPH_REFERENCE"), "requires GPS_GRAPH_REFERENCE")
    def test_cycle_root_structural_checks_are_an_optional_filter(self):
        reference = os.environ["GPS_GRAPH_REFERENCE"]
        positions = (
            "k8/9/9/9/9/9/9/9/K8 b PLN 1",
            "k8/9/9/9/9/4P4/4P4/9/K8 b PLN 1",
            "P3k4/9/9/9/9/9/9/9/4K4 b - 1",
            "4k4/9/9/9/9/9/9/9/4K4 b 3R 1",
        )
        data = "\n".join(positions) + "\n"
        check = subprocess.run([reference, "cyclerootcheck"], input=data, text=True,
                               capture_output=True, check=True, timeout=30)
        self.assertEqual([line.split("\t")[1:] for line in check.stdout.splitlines()],
                         [["plausible", "1"], ["double-pawn", "1"], ["dead-piece", "1"], ["too-many-pieces", "1"]])
        checked = subprocess.run([reference, "partialdagoraclechecked", "5000", "5000", "5000", "4194304", "256"],
                                 input=data, text=True, capture_output=True, check=True, timeout=30)
        unchecked = subprocess.run([reference, "partialdagoracleshared", "5000", "5000", "5000", "4194304", "256"],
                                   input=data, text=True, capture_output=True, check=True, timeout=30)
        checked_rows = [line.split("\t") for line in checked.stdout.splitlines()]
        unchecked_rows = [line.split("\t") for line in unchecked.stdout.splitlines()]
        self.assertEqual(checked_rows[0], unchecked_rows[0])
        self.assertEqual(checked_rows[1][1:3], unchecked_rows[1][1:3])
        self.assertEqual(checked_rows[1][3].strip(), "none")
        self.assertEqual(unchecked_rows[1][3].strip(), "nomate")
        self.assertIn("cycle-root=double-pawn", checked.stderr.splitlines()[1])
        self.assertIn("cycle-attempt=0", checked.stderr.splitlines()[1])
        bounded_nodes = subprocess.run([reference, "partialdagoraclecheckednodes", "5000", "20000", "20000", "8388608", "256"],
                                       input=data, text=True, capture_output=True, check=True, timeout=30)
        budget_rows = [line.split("\t") for line in bounded_nodes.stdout.splitlines()]
        self.assertTrue(all(int(row[1]) <= 5000 and row[2] == "1" for row in budget_rows))
        self.assertEqual((budget_rows[0][1], budget_rows[0][3].strip()), ("5000", "none"))
        self.assertIn(f"cycle-expanded={5000 - int(unchecked_rows[0][1])}", bounded_nodes.stderr.splitlines()[0])
        progress = dict(item.split("=", 1) for item in bounded_nodes.stderr.splitlines()[0].split() if "=" in item)
        self.assertGreater(int(progress["cycle-states"]), int(progress["cycle-expanded"]))
        proofs = subprocess.run([reference, "partialdagoraclecheckedwitness", "5000", "5000", "5000", "4194304", "256"],
                                input=data, text=True, capture_output=True, check=True, timeout=30)
        proof_rows = [line.split("\t") for line in proofs.stdout.splitlines()]
        self.assertEqual([row[1] for row in proof_rows[:2]], ["nomate", "unknown"])
        self.assertIsNone(json.loads(proof_rows[1][3]))
        self.assertIn("cycle-root=double-pawn", proofs.stderr.splitlines()[1])
        if importlib.util.find_spec("cshogi"):
            certificate = json.loads(proof_rows[0][3])
            self.assertEqual(verify_certificate(certificate, reference, require_structural=True), len(certificate["positions"]))

    @unittest.skipUnless(os.environ.get("GPS_GRAPH_REFERENCE"), "requires GPS_GRAPH_REFERENCE")
    @unittest.skipUnless(importlib.util.find_spec("cshogi"), "requires cshogi")
    def test_cycle_proof_at_combined_node_limit(self):
        reference = os.environ["GPS_GRAPH_REFERENCE"]
        root = "9/K8/9/G8/5B3/9/2k6/9/R8 b P 1"
        args = ["5000", "20000", "20000", "8388608", "256"]

        def run(mode, arguments):
            return subprocess.run([reference, mode, *arguments], input=root + "\n", text=True,
                                  capture_output=True, check=True, timeout=30)

        baseline = run("partialdagoracle", ["5000"])
        result = run("partialdagoraclecheckednodes", args)
        witness = run("partialdagoraclecheckednodeswitness", args)
        self.assertEqual(baseline.stdout.split("\t")[3].strip(), "none")
        self.assertEqual(result.stdout.split("\t")[1:4], ["5000", "1", "nomate\n"])
        progress = dict(item.split("=", 1) for item in result.stderr.split() if "=" in item)
        self.assertEqual(int(progress["cycle-expanded"]) + int(baseline.stdout.split("\t")[1]), 5000)
        self.assertGreater(int(progress["cycle-states"]), int(progress["cycle-expanded"]))
        self.assertEqual(progress["cycle-early-proven"], "0")
        verified, _, _, _ = verify_fallback([root], baseline.stdout.splitlines(), result.stdout.splitlines(),
                                            witness.stdout.splitlines(), yaneuraou_reference=reference,
                                            require_structural=True, graph_node_limit=5000)
        self.assertEqual(verified, 1)

    @unittest.skipUnless(os.environ.get("GPS_GRAPH_REFERENCE"), "requires GPS_GRAPH_REFERENCE")
    @unittest.skipUnless(importlib.util.find_spec("cshogi"), "requires cshogi")
    def test_cycle_witness_uses_additional_arena_memory(self):
        reference = os.environ["GPS_GRAPH_REFERENCE"]
        root = "2S6/k8/9/B8/1K7/9/9/9/9 b P 1"

        def run(mode, arena_bytes):
            return subprocess.run([reference, mode, "5000", "20000", "20000", str(arena_bytes), "256"],
                                  input=root + "\n", text=True, capture_output=True, check=True, timeout=30)

        without_witness = run("partialdagoraclecheckednodes", 1048576)
        small_witness = run("partialdagoraclecheckednodeswitness", 1048576)
        large_witness = run("partialdagoraclecheckednodeswitness", 8388608)
        self.assertEqual(without_witness.stdout.split("\t")[3].strip(), "nomate")
        self.assertEqual(small_witness.stdout.split("\t")[1:4], ["unknown", "0", "null\n"])
        self.assertIn("cycle-shared-limit=1", small_witness.stderr)
        fields = large_witness.stdout.split("\t", 3)
        self.assertEqual(fields[1], "nomate")
        certificate = json.loads(fields[3])
        self.assertEqual(certificate["root"], root)
        self.assertEqual(verify_certificate(certificate, reference, require_structural=True),
                         len(certificate["positions"]))

    @unittest.skipUnless(os.environ.get("GPS_GRAPH_REFERENCE"), "requires GPS_GRAPH_REFERENCE")
    def test_corpus_hash_matches_cycle_arena_setting(self):
        reference = os.environ["GPS_GRAPH_REFERENCE"]
        root = "9/9/9/9/4r4/1K7/1B2l4/9/k8 w p 1\n"
        def run(hash_mb):
            env = dict(os.environ, GPS_CORPUS_HASH_MB=str(hash_mb))
            return subprocess.run([reference, "partialdagoraclecheckednodes", "5000", "20000", "20000",
                                   str(hash_mb * 1048576), "256"], env=env, input=root, text=True,
                                  capture_output=True, check=True, timeout=30)
        self.assertEqual(run(1).stdout.split("\t")[3].strip(), "none")
        self.assertEqual(run(8).stdout.split("\t")[3].strip(), "nomate")
        invalid = subprocess.run([reference], env=dict(os.environ, GPS_CORPUS_HASH_MB="0"),
                                 text=True, capture_output=True, timeout=30)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("GPS_CORPUS_HASH_MB", invalid.stderr)

    @unittest.skipUnless(os.environ.get("GPS_GRAPH_REFERENCE"), "requires GPS_GRAPH_REFERENCE")
    def test_cycle_fallback_early_check(self):
        reference = os.environ["GPS_GRAPH_REFERENCE"]
        positions = (
            # 途中判定で不詰が確定する、根に循環を含む局面。
            "ln1g4l/1ks6/1pp2pn1p/p2p1+R3/6+R2/P1s3P1P/1P1P2N2/2K6/LN2S3L b B2G3Pbgs4p 1",
            "4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1",  # 詰み。
            "k8/9/9/9/9/9/9/9/K8 b PLN 1",  # 循環を含む不詰。
        )
        data = "\n".join(positions) + "\n"
        args = [reference, "partialdagoraclecycle", "5000", "5000", "5000"]
        full = subprocess.run(args, input=data, text=True, capture_output=True, check=True, timeout=30)
        early = subprocess.run(args + ["256"], input=data, text=True, capture_output=True, check=True, timeout=30)
        self.assertEqual(early.stdout, full.stdout)
        self.assertIn("cycle-early-proven=1", early.stderr.splitlines()[0])
        self.assertNotIn("\tnomate", early.stdout.splitlines()[1])
        invalid = subprocess.run(args + ["0"], text=True, capture_output=True, timeout=30)
        self.assertNotEqual(invalid.returncode, 0)
        graph_args = [reference, "cyclegraph", "5000", "5000"]
        direct = subprocess.run(graph_args + ["256"], input=data, text=True, capture_output=True,
                                check=True, timeout=30)
        rows = [line.split("\t") for line in direct.stdout.splitlines()]
        self.assertEqual(len(rows), len(positions))
        self.assertEqual(rows[0][4], "nomate")
        self.assertEqual(rows[0][-1], "1")  # 途中で不詰確定。
        self.assertEqual(rows[1][4], "unknown")  # 詰みを不詰としない。
        self.assertTrue(all(row[5] == "1" and len(row) == 10 for row in rows))
        invalid_direct = subprocess.run(graph_args + ["0"], text=True, capture_output=True, timeout=30)
        self.assertNotEqual(invalid_direct.returncode, 0)
        bounded = subprocess.run([reference, "cyclegraphbounded", "5000", "5000", "1048576", "256"],
                                 input=data, text=True, capture_output=True, check=True, timeout=30)
        bounded_rows = [line.split("\t") for line in bounded.stdout.splitlines()]
        self.assertEqual([row[:10] for row in bounded_rows], rows)
        self.assertTrue(all(row[10] == "0" for row in bounded_rows))
        tiny = subprocess.run([reference, "cyclegraphbounded", "5000", "5000", "256", "256"],
                              input=positions[0] + "\n", text=True, capture_output=True, check=True, timeout=30)
        tiny_row = tiny.stdout.strip().split("\t")
        self.assertEqual((tiny_row[4], tiny_row[10]), ("unknown", "1"))
        shared = subprocess.run([reference, "cyclegraphshared", "5000", "5000", "4194304"],
                                input=data, text=True, capture_output=True, check=True, timeout=30)
        shared_rows = [line.split("\t") for line in shared.stdout.splitlines()]
        self.assertEqual(len(shared_rows), len(positions))
        self.assertTrue(all(row[4] == "1" for row in shared_rows))
        self.assertEqual(shared_rows[1][3], "unknown")
        tiny_shared = subprocess.run([reference, "cyclegraphshared", "5000", "5000", "512"],
                                     input=positions[0] + "\n", text=True, capture_output=True,
                                     check=True, timeout=30)
        self.assertEqual(tiny_shared.stdout.strip().split("\t")[3:], ["unknown", "1", "1"])
        early_shared = subprocess.run([reference, "cyclegraphshared", "5000", "5000", "4194304", "256"],
                                      input=data, text=True, capture_output=True, check=True, timeout=30)
        early_shared_rows = [line.split("\t") for line in early_shared.stdout.splitlines()]
        self.assertEqual([row[3] for row in early_shared_rows], [row[3] for row in shared_rows])
        self.assertEqual(early_shared_rows[0][8], "1")
        self.assertLess(int(early_shared_rows[0][6]), int(early_shared_rows[0][1]))
        shared_search = subprocess.run([reference, "partialdagoracleshared", "5000", "5000", "5000", "4194304"],
                                       input=data, text=True, capture_output=True, check=True, timeout=30)
        early_search = subprocess.run([reference, "partialdagoracleshared", "5000", "5000", "5000", "4194304", "256"],
                                      input=data, text=True, capture_output=True, check=True, timeout=30)
        self.assertEqual(early_search.stdout, shared_search.stdout)
        self.assertIn("cycle-early-proven=1", early_search.stderr.splitlines()[0])
        invalid_early = subprocess.run([reference, "partialdagoracleshared", "5000", "5000", "5000", "4194304", "0"],
                                       text=True, capture_output=True, timeout=30)
        self.assertNotEqual(invalid_early.returncode, 0)
        cycle = "k8/9/9/9/9/9/9/9/K8 b PLN 1"
        frontier = subprocess.run([reference, "cyclegraphshared", "5000", "5000", "4194304"],
                                  input=cycle + "\n", text=True, capture_output=True, check=True, timeout=30)
        self.assertEqual(frontier.stdout.strip().split("\t")[3:], ["nomate", "1", "1"])

    @unittest.skipUnless(importlib.util.find_spec("cshogi") and os.environ.get("GPS_GRAPH_REFERENCE"),
                         "requires cshogi and GPS_GRAPH_REFERENCE")
    def test_yaneuraou_cycle_witness(self):
        reference = os.environ["GPS_GRAPH_REFERENCE"]
        positions = (
            "ln1g4l/1ks6/1pp2pn1p/p2p1+R3/6+R2/P1s3P1P/1P1P2N2/2K6/LN2S3L b B2G3Pbgs4p 1",
            "4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1",
        )
        for prefix in (["cyclegraphwitness", "5000", "5000"],
                       ["cyclegraphsharedwitness", "5000", "5000", "4194304"]):
            for extra in ([], ["256"]):
                process = subprocess.run([reference] + prefix + extra,
                                         input="\n".join(positions) + "\n", text=True,
                                         capture_output=True, check=True, timeout=30)
                rows = [line.split("\t") for line in process.stdout.splitlines()]
                self.assertEqual([row[1] for row in rows], ["nomate", "unknown"])
                self.assertEqual(rows[0][2], "1" if extra else "0")
                certificate = json.loads(rows[0][3])
                self.assertEqual(certificate["root"], positions[0])
                self.assertEqual(verify_certificate(certificate, reference), len(certificate["positions"]))
                self.assertIsNone(json.loads(rows[1][3]))
                certificate["positions"] = certificate["positions"][:1]
                with self.assertRaises(ValueError):
                    verify_certificate(certificate, reference)
        tiny = subprocess.run([reference, "cyclegraphsharedwitness", "5000", "5000", "512", "256"],
                              input=positions[0] + "\n", text=True, capture_output=True, check=True, timeout=30)
        self.assertEqual(tiny.stdout.strip().split("\t")[1:], ["unknown", "0", "null"])
        # 証明集合用の作業領域が追加で必要なため、判定だけは成功し証明は容量不足となる場合がある。
        simple = "4k4/9/9/9/9/9/9/9/4K4 b - 1\n"
        witness_limited = False
        for budget in range(128, 4097, 32):
            args = ["100", "100", str(budget)]
            direct = subprocess.run([reference, "cyclegraphshared"] + args, input=simple, text=True,
                                    capture_output=True, check=True, timeout=30).stdout.strip().split("\t")
            with_witness = subprocess.run([reference, "cyclegraphsharedwitness"] + args, input=simple, text=True,
                                          capture_output=True, check=True, timeout=30).stdout.strip().split("\t")
            if direct[3] == "nomate" and with_witness[1] == "unknown":
                self.assertEqual(with_witness[2:], ["0", "null"])
                witness_limited = True
                break
        self.assertTrue(witness_limited)

    @unittest.skipUnless(os.environ.get("GPS_GRAPH_REFERENCE"), "requires GPS_GRAPH_REFERENCE")
    def test_experimental_cycle_fallback(self):
        reference = os.environ["GPS_GRAPH_REFERENCE"]
        positions = (
            "k8/9/9/9/9/9/9/9/K8 b PLN 1",  # 根の循環をグラフで不詰と確認。
            "4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1",  # 詰みはそのまま。
            "4k4/9/9/9/9/9/9/9/4K4 b - 1",  # 通常探索の不詰はそのまま。
        )
        data = "\n".join(positions) + "\n"
        baseline = subprocess.run([reference, "partialdagoracle", "5000"], input=data,
                                  text=True, capture_output=True, check=True, timeout=30)
        combined = subprocess.run([reference, "partialdagoraclecycle", "5000"], input=data,
                                  text=True, capture_output=True, check=True, timeout=30)
        before = [line.split("\t") for line in baseline.stdout.splitlines()]
        after = [line.split("\t") for line in combined.stdout.splitlines()]
        self.assertEqual(len(before), len(positions))
        self.assertEqual(len(after), len(positions))
        self.assertEqual(before[0][3].strip(), "none")
        self.assertEqual(after[0][3].strip(), "nomate")
        self.assertEqual(before[1:], after[1:])
        self.assertEqual([row[1] for row in before], [row[1] for row in after])
        self.assertTrue(all(row[2] == "1" for row in after))
        self.assertIn("cycle-attempt=1 cycle-proven=1", combined.stderr.splitlines()[0])
        shared = subprocess.run([reference, "partialdagoracleshared", "5000", "5000", "5000", "4194304"],
                                input=data, text=True, capture_output=True, check=True, timeout=30)
        shared_rows = [line.split("\t") for line in shared.stdout.splitlines()]
        self.assertEqual(shared_rows[0][3].strip(), "nomate")
        self.assertEqual(shared_rows[1:], before[1:])
        self.assertEqual([row[1] for row in shared_rows], [row[1] for row in before])
        self.assertIn("cycle-shared-limit=1", shared.stderr.splitlines()[0])
        profiled = subprocess.run([reference, "partialdagoracleprofile", "5000", "5000", "5000", "4194304"],
                                  input=data, text=True, capture_output=True, check=True, timeout=30)
        self.assertEqual(profiled.stdout, shared.stdout)
        fields = [dict(item.split("=", 1) for item in line.split() if "=" in item)
                  for line in profiled.stderr.splitlines()]
        self.assertEqual(fields[0]["cycle-peak-available"], "1")
        self.assertGreater(int(fields[0]["cycle-peak-bytes"]), 0)
        self.assertLessEqual(int(fields[0]["cycle-peak-bytes"]), 4194304)
        self.assertEqual(fields[1]["cycle-peak-available"], "0")
        self.assertEqual(fields[1]["cycle-peak-bytes"], "0")
        if importlib.util.find_spec("cshogi"):
            proof = subprocess.run([reference, "partialdagoraclesharedwitness", "5000", "5000", "5000", "4194304"],
                                   input=data, text=True, capture_output=True, check=True, timeout=30)
            proof_rows = [line.split("\t") for line in proof.stdout.splitlines()]
            self.assertEqual([row[1] for row in proof_rows], ["nomate", "unknown", "unknown"])
            cert = json.loads(proof_rows[0][3])
            self.assertEqual(verify_certificate(cert, reference), len(cert["positions"]))
            self.assertTrue(all(json.loads(row[3]) is None for row in proof_rows[1:]))
            tiny_proof = subprocess.run([reference, "partialdagoraclesharedwitness", "5000", "5000", "5000", "512"],
                                        input=positions[0] + "\n", text=True, capture_output=True, check=True, timeout=30)
            self.assertEqual(tiny_proof.stdout.strip().split("\t")[1:], ["unknown", "0", "null"])
        tiny_shared = subprocess.run([reference, "partialdagoracleshared", "5000", "5000", "5000", "512"],
                                     input=data, text=True, capture_output=True, check=True, timeout=30)
        self.assertEqual(tiny_shared.stdout.splitlines(), baseline.stdout.splitlines())
        self.assertIn("cycle-shared-limit=1", tiny_shared.stderr.splitlines()[0])
        bad_shared = subprocess.run([reference, "partialdagoracleshared", "5000", "5000", "5000", "0"],
                                    text=True, capture_output=True, timeout=30)
        self.assertNotEqual(bad_shared.returncode, 0)
        tiny = subprocess.run([reference, "partialdagoraclecycle", "5000", "1", "1"], input=data,
                              text=True, capture_output=True, check=True, timeout=30)
        tiny_rows = [line.split("\t") for line in tiny.stdout.splitlines()]
        self.assertEqual(tiny_rows[0][3].strip(), "none")
        self.assertEqual(tiny_rows[1:], before[1:])
        self.assertIn("cycle-attempt=1 cycle-proven=0", tiny.stderr.splitlines()[0])
        invalid = subprocess.run([reference, "partialdagoraclecycle", "5000", "0", "1"],
                                 text=True, capture_output=True, timeout=30)
        self.assertNotEqual(invalid.returncode, 0)
        invalid_mode = subprocess.run([reference, "partialdagoracle", "5000", "1"],
                                      text=True, capture_output=True, timeout=30)
        self.assertNotEqual(invalid_mode.returncode, 0)
        graph = subprocess.run([reference, "cyclegraph", "100", "1"], input=positions[1] + "\n",
                               text=True, capture_output=True, check=True, timeout=30)
        graph_fields = graph.stdout.strip().split("\t")
        self.assertEqual(graph_fields[4:], ["unknown", "1", "1"])


if __name__ == "__main__":
    unittest.main()
