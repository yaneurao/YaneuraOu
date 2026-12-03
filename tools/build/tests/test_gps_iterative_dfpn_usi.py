"""Exercise the experimental iterative history solver through USI."""

import importlib.util
import os
from pathlib import Path
import re
import subprocess
import threading
import unittest

from tools.build.tests.gps_compare_mate_lines import legal_line

ENGINE = os.environ.get('GPS_ITERATIVE_USI')
ONE = '4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1'
HARD = (Path(__file__).with_name('data') / 'gps_nineteen_kinsyokei.sfen').read_text().strip()


@unittest.skipUnless(ENGINE and importlib.util.find_spec('cshogi'), 'USI engine and cshogi required')
class IterativeDfpnUsiTest(unittest.TestCase):
    def test_goals_limits_stop_and_switch(self):
        process = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        watchdog = threading.Timer(30, process.kill)
        watchdog.start()

        def send(command):
            process.stdin.write(command + '\n')
            process.stdin.flush()

        def read_until(prefix):
            lines = []
            for line in process.stdout:
                lines.append(line.rstrip())
                if line.startswith(prefix):
                    return lines
            self.fail(f'engine exited before {prefix}: {lines}')

        def set_solver(name):
            send('setoption name SolverType value ' + name)
            send('isready')
            read_until('readyok')

        def search(sfen, goal, command, *, with_nodes=False):
            send('setoption name HistoryDfpnGoal value ' + goal)
            send('position sfen ' + sfen)
            send(command)
            lines = read_until('checkmate ')
            result = lines[-1][len('checkmate '):]
            self.assertNotEqual(result, 'nomate')
            if result not in ('none', 'timeout'):
                self.assertTrue(legal_line(sfen, result.split()), result)
            if with_nodes:
                counts = [int(m.group(1)) for line in lines if (m := re.match(r'info time \d+ nodes (\d+)', line))]
                self.assertTrue(counts)
                return result, counts[-1]
            return result

        try:
            send('usi')
            options = read_until('usiok')
            self.assertTrue(any('HistoryDfpnIterativeSfenExperimental' in x for x in options))
            send('setoption name USI_Hash value 32')
            send('setoption name Threads value 1')
            send('setoption name HistoryDfpnTreeNodes value 500000')
            set_solver('HistoryDfpnIterativeSfenExperimental')
            for goal in ('AnyMate', 'PreferShort', 'OptimalLine'):
                result = search(ONE, goal, 'go mate 30000 nodes 10000 depth 21')
                self.assertEqual(len(result.split()), 1)
                self.assertNotIn(result, ('none', 'timeout'))
            self.assertEqual(search(ONE, 'OptimalLine', 'go mate 30000 nodes 1 depth 21'), 'none')
            witness, used = search(HARD, 'AnyMate', 'go mate 30000 nodes 1000000 depth 21', with_nodes=True)
            self.assertNotIn(witness, ('none', 'timeout'))
            self.assertGreater(used, 1)
            limited = f'go mate 30000 nodes {used} depth 21'
            self.assertEqual(search(HARD, 'PreferShort', limited), witness)
            self.assertEqual(search(HARD, 'OptimalLine', limited), 'none')
            search(HARD, 'OptimalLine', 'go mate 1 nodes 1000000 depth 21')
            send('position sfen ' + HARD)
            send('go mate 30000 nodes 10000000 depth 21')
            send('stop')
            stopped = read_until('checkmate ')[-1][len('checkmate '):]
            self.assertNotEqual(stopped, 'nomate')
            if stopped not in ('none', 'timeout'):
                self.assertTrue(legal_line(HARD, stopped.split()))
            set_solver('HistoryDfpnFrontierSfenExperimental')
            self.assertNotIn(search(ONE, 'OptimalLine', 'go mate 30000 nodes 10000 depth 21'), ('none', 'timeout'))
            set_solver('HistoryDfpnIterativeSfenExperimental')
            self.assertNotIn(search(ONE, 'OptimalLine', 'go mate 30000 nodes 10000 depth 21'), ('none', 'timeout'))
            send('quit')
            self.assertEqual(process.wait(timeout=5), 0)
        finally:
            watchdog.cancel()
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdin.close()
            process.stdout.close()


if __name__ == '__main__':
    unittest.main()
