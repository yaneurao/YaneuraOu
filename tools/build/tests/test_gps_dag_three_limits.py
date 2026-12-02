"""Check the experimental combined GPS search's short-search limits."""

import os
import subprocess
import unittest


@unittest.skipUnless(os.environ.get("GPS_GRAPH_REFERENCE"), "requires GPS_GRAPH_REFERENCE")
class DagThreeLimitsTest(unittest.TestCase):
    def test_limits_are_applied_and_bad_arguments_rejected(self):
        reference = os.environ["GPS_GRAPH_REFERENCE"]
        root = "9/9/9/6K2/5R3/7k1/4S4/5g3/4S3N b P 1\n"

        def run(*args):
            return subprocess.run([reference, "partialdagoracle3", "5000", *args], input=root,
                                  text=True, capture_output=True, timeout=30)

        default, explicit, limited = run(), run("64", "256"), run("8", "32")
        self.assertEqual(default.returncode, 0)
        self.assertEqual((default.stdout, default.stderr), (explicit.stdout, explicit.stderr))
        self.assertEqual(limited.returncode, 0)
        self.assertNotEqual(limited.stderr, default.stderr)
        self.assertIn("three-calls=", limited.stderr)
        self.assertIn("three-capped=", limited.stderr)
        self.assertEqual(limited.stdout.split("\t")[2:4], ["1", "none\n"])
        self.assertLessEqual(int(limited.stdout.split("\t")[1]), 5000)
        for args in (("8",), ("0", "32"), ("8", "invalid")):
            self.assertNotEqual(run(*args).returncode, 0)


if __name__ == "__main__":
    unittest.main()
