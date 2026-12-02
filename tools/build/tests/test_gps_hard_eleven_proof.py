"""Check a difficult shortest-mate reconstruction at two proof budgets."""

import os
import subprocess
import unittest

from tools.build.tests.gps_shortest_eleven_verify import verify


REFERENCE = os.environ.get("GPS_GRAPH_REFERENCE")
SFEN = "l2gk3l/5sg2/3p1pn2/p3n2pp/1+r7/PB2SP1gP/2KP2N2/5S3/L3P2+rL w Pbgsn7p 102"


@unittest.skipUnless(REFERENCE, "GPS_GRAPH_REFERENCE is not set")
class HardElevenProofTest(unittest.TestCase):
    def solve(self, budget):
        env = dict(os.environ, GPS_CORPUS_HASH_MB="8")
        result = subprocess.run([REFERENCE, "partialdagoracletreeelevenorder", "100000", str(budget)],
                                input=SFEN + "\n", text=True, capture_output=True, check=True,
                                timeout=60, env=env)
        fields = result.stdout.strip().split("\t")
        self.assertEqual(len(fields), 4)
        self.assertEqual(fields[0], "0")
        self.assertEqual(fields[2], "1")
        self.assertRegex(result.stderr, r"tree-descendant-orders=\d+")
        return fields[3].split()

    def test_proof_is_verified_or_left_unresolved_at_small_budget(self):
        small = self.solve(3000000)
        if small != ["none"]:
            self.assertEqual(len(small), 11)
            self.assertEqual(verify(SFEN, small), "exact")
        large = self.solve(10000000)
        self.assertEqual(len(large), 11)
        self.assertEqual(verify(SFEN, large), "exact")


if __name__ == "__main__":
    unittest.main()
