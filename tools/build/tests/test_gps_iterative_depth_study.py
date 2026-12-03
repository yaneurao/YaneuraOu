"""Exercise study budget and witness handling with a deterministic USI stub."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name('gps_iterative_depth_study.py')
SFEN = '4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1'
STUB = '''#!/usr/bin/env python3
import os
import sys
scenario = os.environ['GPS_FAKE_SCENARIO']
goal = 'AnyMate'
for raw in sys.stdin:
    line = raw.strip()
    if line == 'usi':
        for name in ('SolverType', 'HistoryDfpnGoal', 'HistoryDfpnTreeNodes'):
            print('option name ' + name + ' type string', flush=True)
        print('usiok', flush=True)
    elif line == 'isready':
        print('readyok', flush=True)
    elif line.startswith('setoption name HistoryDfpnGoal value '):
        goal = line.split()[-1]
    elif line.startswith('go '):
        depth = int(line.split(' depth ')[1])
        if scenario == 'unknown':
            result = 'none'
        elif depth == 21 and goal == 'AnyMate':
            result = '4c4b+'
        elif scenario == 'optimal':
            result = '4c4b+'
        else:
            result = 'none'
        print('info time 1 nodes 1 nps 1000 hashfull 0 pv', flush=True)
        print('checkmate ' + result, flush=True)
    elif line == 'quit':
        break
'''


@unittest.skipUnless(importlib.util.find_spec('cshogi'), 'cshogi required')
class IterativeDepthStudyTest(unittest.TestCase):
    def run_study(self, scenario, nodes=10, history_tsv=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            engine, corpus, output = root / 'engine', root / 'positions', root / 'result'
            engine.write_text(STUB)
            engine.chmod(0o755)
            corpus.write_text(SFEN + ('\t' if history_tsv else '') + '\n')
            env = dict(os.environ, GPS_FAKE_SCENARIO=scenario)
            command = [sys.executable, str(SCRIPT), str(engine), str(corpus), str(output), '--nodes', str(nodes)]
            if history_tsv:
                command.append('--history-tsv')
            subprocess.run(command, check=True, env=env, timeout=10)
            return json.loads(output.read_text())

    def test_unknown_does_not_retry_or_claim_no_mate(self):
        result = self.run_study('unknown')
        self.assertEqual(result['witness'], 'none')
        self.assertIsNone(result['optimal'])
        self.assertEqual(len(result['steps']), 1)

    def test_witness_survives_incomplete_refinement(self):
        result = self.run_study('witness')
        self.assertEqual(result['witness'], '4c4b+')
        self.assertIsNone(result['optimal'])
        self.assertEqual([step['goal'] for step in result['steps']], ['AnyMate', 'AnyMate', 'OptimalLine'])
        self.assertEqual(result['nodes'], 3)

    def test_optimal_line_and_shared_budget(self):
        result = self.run_study('optimal')
        self.assertEqual(result['optimal'], '4c4b+')
        self.assertEqual(result['nodes'], 3)
        limited = self.run_study('optimal', nodes=2)
        self.assertEqual(limited['witness'], '4c4b+')
        self.assertIsNone(limited['optimal'])
        self.assertEqual(limited['nodes'], 2)
        self.assertEqual([step['limit'] for step in limited['steps']], [2, 1])

    def test_history_tsv_and_illegal_history(self):
        self.assertEqual(self.run_study('optimal', history_tsv=True)['optimal'], '4c4b+')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / 'positions'
            corpus.write_text(SFEN + '\t4c4b+ 4c4b+\n')
            result = subprocess.run([sys.executable, str(SCRIPT), str(root / 'no-engine'), str(corpus),
                                     str(root / 'output'), '--history-tsv'], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('illegal history move', result.stderr)


if __name__ == '__main__':
    unittest.main()
