"""Check that the WebAssembly packaging script reports make failures."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "build" / "wasm_build.js"


class WasmBuildTest(unittest.TestCase):
    def test_failed_build_is_reported_after_clean(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "source").mkdir()
            (root / "source" / "Makefile").touch()
            bindir = root / "bin"
            bindir.mkdir()
            fake_make = bindir / "make"
            fake_make.write_text(
                '#!/bin/sh\n'
                'printf "%s\\n" "$*" >> "$MAKE_LOG"\n'
                'if [ "$1" = clean ]; then exit 0; fi\n'
                # exec()の出力上限を超えても、make本来の終了コードを報告する。
                'yes diagnostic | head -c 1100000 >&2\n'
                'echo intentional-build-failure >&2\n'
                'exit 42\n'
            )
            fake_make.chmod(0o755)
            env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ["PATH"],
                       MAKE_LOG=str(root / "make.log"))
            result = subprocess.run([shutil.which("node"), str(SCRIPT), "material9"], cwd=root,
                                    env=env, text=True, capture_output=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertGreater(len(result.stderr), 1_048_576)
            self.assertIn("intentional-build-failure", result.stderr)
            self.assertIn("exit code 42", result.stderr)
            self.assertNotIn("file not found", result.stderr)
            commands = (root / "make.log").read_text().splitlines()
            self.assertEqual(commands[0].split()[0], "clean")
            self.assertEqual(len(commands), 2)
            self.assertIn("tournament", commands[1])
            self.assertNotIn("clean", commands[1])
            self.assertEqual(commands[0].split()[1:], commands[1].split()[2:])

    def test_failed_clean_does_not_start_build(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "source").mkdir()
            (root / "source" / "Makefile").touch()
            bindir = root / "bin"
            bindir.mkdir()
            fake_make = bindir / "make"
            fake_make.write_text(
                '#!/bin/sh\n'
                'printf "%s\\n" "$*" >> "$MAKE_LOG"\n'
                'echo intentional-clean-failure >&2\n'
                'exit 17\n'
            )
            fake_make.chmod(0o755)
            env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ["PATH"],
                       MAKE_LOG=str(root / "make.log"))
            result = subprocess.run([shutil.which("node"), str(SCRIPT), "material9"], cwd=root,
                                    env=env, text=True, capture_output=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("intentional-clean-failure", result.stderr)
            self.assertNotIn("file not found", result.stderr)
            commands = (root / "make.log").read_text().splitlines()
            self.assertEqual(len(commands), 1)
            self.assertEqual(commands[0].split()[0], "clean")


if __name__ == "__main__":
    unittest.main()
