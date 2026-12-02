"""Tests for reproducible sampling of a multi-file SFEN archive."""

import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).with_name("gps_select_tsume.py")


class SelectTsumeTest(unittest.TestCase):
    def test_sample_is_reproducible_and_preserves_source_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            archive = base / "positions.zip"
            source = [f"4k4/9/9/9/9/9/9/9/4K4 b - {n}" for n in range(1, 11)]
            with zipfile.ZipFile(archive, "w") as z:
                for ply in (3, 5, 7, 9, 11):
                    z.writestr(f"mate{ply}.sfen", "\r\n".join(source) + "\r\n")
            outputs = [base / "first", base / "second"]
            for output in outputs:
                subprocess.run([sys.executable, str(SCRIPT), str(archive), str(output),
                                "--per-class", "3", "--seed", "42"], check=True, capture_output=True)
            manifests = [json.loads((output / "manifest.json").read_text()) for output in outputs]
            self.assertEqual(manifests[0], manifests[1])
            for name, info in manifests[0]["files"].items():
                positions = (outputs[0] / name).read_text().splitlines()
                self.assertEqual(info["source_count"], 10)
                self.assertEqual(positions, [source[index - 1] for index in info["source_lines"]])
                self.assertEqual((outputs[0] / name).read_bytes(), (outputs[1] / name).read_bytes())
            collision = subprocess.run([sys.executable, str(SCRIPT), str(archive), str(outputs[0]),
                                        "--per-class", "3"], capture_output=True)
            self.assertNotEqual(collision.returncode, 0)
            too_many = subprocess.run([sys.executable, str(SCRIPT), str(archive), str(base / "third"),
                                       "--per-class", "11"], capture_output=True)
            self.assertNotEqual(too_many.returncode, 0)
            self.assertFalse((base / "third").exists())


if __name__ == "__main__":
    unittest.main()
