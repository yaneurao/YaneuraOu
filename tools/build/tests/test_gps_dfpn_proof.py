"""Check the GPS/OpenShogiLib proof/disproof representation and ordering."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
COMPILER = os.environ.get("CXX", "c++")


@unittest.skipUnless(shutil.which(COMPILER), "requires a C++ compiler")
class GpsDfpnProofTest(unittest.TestCase):
    def compile_and_run(self, name, extra_flags=()):
        with tempfile.TemporaryDirectory(prefix="gps-dfpn-proof-") as directory:
            executable = Path(directory) / "proof_test"
            subprocess.run([
                COMPILER, *extra_flags, "-std=c++17", "-ffunction-sections", "-fdata-sections",
                "-Wl,--gc-sections", "-DUSE_MAKEFILE", "-DYANEURAOU_MATE_ENGINE",
                "-I", str(ROOT / "source"),
                str(ROOT / "tools/build/tests" / name),
                str(ROOT / "source/memory.cpp"),
                "-o", str(executable),
            ], check=True, timeout=30)
            subprocess.run([str(executable)], check=True, timeout=30)

    def test_proof_disproof(self):
        self.compile_and_run("gps_dfpn_proof_test.cpp")

    def test_bounded_arena(self):
        self.compile_and_run("gps_dfpn_bounded_arena_test.cpp", ["-fno-exceptions"])

    def test_path_encoding(self):
        self.compile_and_run("gps_dfpn_path_test.cpp")

    def test_node_visit(self):
        for bits in (64, 128, 256):
            with self.subTest(bits=bits):
                self.compile_and_run("gps_dfpn_node_visit_test.cpp", [f"-DHASH_KEY_BITS={bits}"])

    def test_path_record(self):
        self.compile_and_run("gps_dfpn_path_record_test.cpp")

    def test_path_table(self):
        for bits in (64, 128, 256):
            with self.subTest(bits=bits):
                self.compile_and_run("gps_dfpn_path_table_test.cpp", [f"-DHASH_KEY_BITS={bits}"])

    def test_record_table(self):
        for bits in (64, 128, 256):
            with self.subTest(bits=bits):
                self.compile_and_run("gps_dfpn_record_table_test.cpp", [f"-DHASH_KEY_BITS={bits}"])

    def test_predecessor(self):
        for bits in (64, 128, 256):
            with self.subTest(bits=bits):
                self.compile_and_run("gps_dfpn_predecessor_test.cpp", [f"-DHASH_KEY_BITS={bits}"])

    def test_grouped_contribution(self):
        self.compile_and_run("gps_dfpn_grouped_contribution_test.cpp")

    def test_move_order(self):
        self.compile_and_run("gps_dfpn_move_order_test.cpp")

    def test_check_drop_phase(self):
        self.compile_and_run("gps_dfpn_check_phase_test.cpp")

    def test_child_mask(self):
        self.compile_and_run("gps_dfpn_child_mask_test.cpp")

    def test_child_selection(self):
        self.compile_and_run("gps_dfpn_child_selection_test.cpp")

    def test_threshold(self):
        self.compile_and_run("gps_dfpn_threshold_test.cpp")

    def test_node_result(self):
        self.compile_and_run("gps_dfpn_node_result_test.cpp")

    def test_record_list(self):
        self.compile_and_run("gps_dfpn_record_list_test.cpp")


if __name__ == "__main__":
    unittest.main()
