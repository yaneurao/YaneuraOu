"""Verify a nine-ply problem across GPS search and table limits."""

import os
import subprocess
import unittest

from tools.build.tests.gps_shortest_nine_verify import verify


REFERENCE = os.environ.get("GPS_GRAPH_REFERENCE")
SFEN = "l5s1l/6p2/p4k3/2s4Np/5G3/2P1S4/P1N1K1+n1P/2G2P3/6b1L b 2RGL2Pbgsn9p 159"


@unittest.skipUnless(REFERENCE, "GPS_GRAPH_REFERENCE is not set")
class HardNineResourceTest(unittest.TestCase):
    def solve(self, hash_mb):
        env = dict(os.environ, GPS_CORPUS_HASH_MB=str(hash_mb))
        result = subprocess.run([REFERENCE, "partialdagoracletreeelevenorder", "1000000", "3000000"],
                                input=SFEN + "\n", text=True, capture_output=True, check=True,
                                timeout=60, env=env)
        fields = result.stdout.rstrip("\n").split("\t")
        self.assertEqual(len(fields), 4)
        self.assertEqual(fields[0], "0")
        self.assertEqual(fields[2], "1")
        return fields[3].split(), result.stderr

    def test_table_limit_is_unknown_and_larger_table_proves_mate(self):
        small, diagnostic = self.solve(8)
        if small == ["none"]:
            self.assertRegex(diagnostic, r"status=(table-limit|node-limit)")
        else:
            self.assertEqual(len(small), 9)
            self.assertEqual(verify(SFEN, small), "exact")
        large, _ = self.solve(64)
        self.assertEqual(len(large), 9)
        self.assertEqual(verify(SFEN, large), "exact")


if __name__ == "__main__":
    unittest.main()
