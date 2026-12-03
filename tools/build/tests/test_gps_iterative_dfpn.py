"""Exercise the C++ iterative history df-pn through the corpus driver."""

import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from tools.build.tests.gps_verify_history_mate import HistoryVerifier
from tools.build.tests.gps_compare_mate_lines import classify, legal_line

REFERENCE = os.environ.get('GPS_GRAPH_REFERENCE')
SFEN = '4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1'
NO_CHECK = '4k4/9/9/9/9/9/9/9/4K4 b - 1'


@unittest.skipUnless(REFERENCE and importlib.util.find_spec('cshogi'), 'corpus binary and cshogi required')
class IterativeDfpnTest(unittest.TestCase):
    def run_search(self, sfen, nodes, mode='historydfpn21iterative'):
        env = dict(os.environ, GPS_CORPUS_HASH_MB='32', GPS_CORPUS_HISTORY_TREE_BYTES=str(32 * 1024 * 1024),
                   GPS_CORPUS_HISTORY_TREE_NODES='500000')
        result = subprocess.run([REFERENCE, mode, str(nodes)], input=sfen + '\t\n',
                                capture_output=True, text=True, env=env, timeout=20, check=True)
        fields = result.stdout.strip().split('\t')
        self.assertEqual(len(fields), 5, result.stdout)
        self.assertEqual(fields[2], '1')
        self.assertLessEqual(int(fields[1]), nodes)
        return fields, result.stderr

    def test_verified_line_and_limit(self):
        fields, log = self.run_search(SFEN, 10000)
        self.assertIn('status=mate', log)
        self.assertEqual(HistoryVerifier(SFEN, [], 10000).verify(fields[4].split()), 'exact')
        fields, log = self.run_search(SFEN, 1)
        self.assertIn('status=node-limit', log)
        self.assertEqual(fields[3:], ['none', 'none'])

    def test_stop_after_proof_preserves_witness(self):
        fields, log = self.run_search(SFEN, 10000, 'historydfpn21iterativestop')
        self.assertIn('status=mate', log)
        self.assertTrue(fields[3].strip())
        self.assertEqual(fields[4].strip(), 'none')
        self.assertEqual(HistoryVerifier(SFEN, [], 10000).verify(fields[3].split()), 'exact')

    def test_no_mate_within_depth(self):
        fields, log = self.run_search(NO_CHECK, 10000)
        self.assertIn('status=refuted-within-depth', log)
        self.assertEqual(fields[3:], ['none', 'none'])

    def test_live_progress_never_decreases_or_exceeds_limit(self):
        sfen = 'ln1S2k1l/3g2s2/pBppp3n/1L3R3/5N2p/1P3SP1P/P2PPP3/2SK2G2/1N1G4L b G6Prb 83'
        for _ in range(5):
            fields, log = self.run_search(sfen, 100000, 'historydfpn21iterativeprogress')
            match = re.search(r'progress-observations=(\d+)', log)
            self.assertIsNotNone(match, log)
            self.assertGreater(int(match.group(1)), 0)
            self.assertGreater(int(fields[1]), 1)

    def test_mate_config_time_limit_keeps_only_valid_results(self):
        sfen = (Path(__file__).with_name('data') / 'gps_nineteen_kinsyokei.sfen').read_text().strip()
        for goal in ('PreferShort', 'OptimalLine'):
            env = dict(os.environ, GPS_CORPUS_HASH_MB='32', GPS_CORPUS_HISTORY_TREE_NODES='500000',
                       GPS_CORPUS_MATE_GOAL=goal, GPS_CORPUS_MATE_TIME_MS='100')
            result = subprocess.run([REFERENCE, 'historydfpn21iterativetime', '10000000'],
                                    input=sfen + '\t\n', text=True, capture_output=True,
                                    env=env, timeout=10, check=True)
            fields = result.stdout.strip().split('\t')
            self.assertEqual(len(fields), 5)
            self.assertEqual(fields[2], '1')
            self.assertLessEqual(int(fields[1]), 10000000)
            if fields[3] != 'none':
                self.assertTrue(legal_line(sfen, fields[3].split()))
                self.assertIn('status=mate', result.stderr)
            else:
                self.assertIn('status=unknown', result.stderr)

    def test_later_depth_retry_study_returns_verified_line(self):
        sfen = 'ln1gk1s1l/6+P2/p2pp3p/2p2pP2/5snp1/P8/2PPPP1sP/5KSr1/L+rg2G1NL w 2BGN2Pp 80'
        for mode in ('historydfpn21iterativelate', 'historydfpn21iterativemid'):
            fields, log = self.run_search(sfen, 1000000, mode)
            self.assertIn('status=mate', log)
            self.assertEqual(len(fields[4].split()), 11)
            self.assertEqual(classify(sfen, fields[4].strip()), 'exact')

    def test_mid_retry_keeps_17_ply_history_result(self):
        fixture = (Path(__file__).with_name('data') / 'gps_seventeen_history.tsv').read_text()
        env = dict(os.environ, GPS_CORPUS_HASH_MB='128', GPS_CORPUS_HISTORY_TREE_BYTES=str(128 * 1024 * 1024),
                   GPS_CORPUS_HISTORY_TREE_NODES='2000000')
        outputs = []
        for mode in ('historydfpn21iterative', 'historydfpn21iterativemid'):
            result = subprocess.run([REFERENCE, mode, '680000'], input=fixture, text=True,
                                    capture_output=True, env=env, check=True, timeout=20)
            fields = result.stdout.strip().split('\t')
            self.assertEqual(len(fields), 5, result.stdout)
            self.assertEqual(fields[2], '1')
            self.assertLessEqual(int(fields[1]), 680000)
            self.assertEqual(len(fields[4].split()), 17)
            outputs.append(fields[4].strip())
        self.assertEqual(outputs[0], outputs[1])

    def test_holdout_comparison_replays_history(self):
        fixture = (Path(__file__).with_name('data') / 'gps_iterative_long_holdout.tsv').read_text().splitlines()[-1]
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / 'history.tsv'
            corpus.write_text(fixture + '\n')
            script = Path(__file__).with_name('gps_iterative_holdout_compare.py')
            result = subprocess.run([sys.executable, str(script), REFERENCE, str(corpus), '--history-tsv',
                                     '--mid-window', '--nodes', '1000000', '--hash-mb', '128',
                                     '--tree-nodes', '2000000', '--verify-all'], text=True,
                                    capture_output=True, check=True, timeout=30)
            self.assertIn('fixed=1,late=1:1', result.stdout)


if __name__ == '__main__':
    unittest.main()
