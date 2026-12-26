"""Check partial move sorting and preservation of full shogi moves."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest


class MovePickerSortTest(unittest.TestCase):
    def test_sort(self):
        root = Path(__file__).resolve().parents[3]
        compiler = os.environ.get('CXX', 'c++')
        if not shutil.which(compiler):
            self.skipTest(f'C++ compiler not found: {compiler}')
        if platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'amd64'):
            self.skipTest('requires x86-64 Linux and linker section garbage collection')
        flags = [('-DUSE_SSE2', '-msse2')]
        features = set(Path('/proc/cpuinfo').read_text().split())
        if 'avx2' in features:
            flags.append(('-DUSE_AVX2', '-mavx2'))
        if {'avx2', 'avx512f', 'avx512bw', 'avx512vl', 'avx512dq', 'bmi1', 'popcnt'} <= features:
            flags.append(('-DUSE_AVX2', '-DUSE_AVX512', '-mavx512f', '-mavx512bw',
                          '-mavx512vl', '-mavx512dq', '-mbmi', '-mpopcnt'))
        with tempfile.TemporaryDirectory() as tmp:
            for defines in flags:
                binary = Path(tmp) / 'movepick_sort_test'
                subprocess.run([compiler, '-std=c++17', '-O2', '-ffunction-sections',
                                '-fdata-sections', '-Wl,--gc-sections',
                                '-DYANEURAOU_ENGINE_MATERIAL', *defines,
                                str(root / 'tools/tests/engine/movepick_sort_test.cpp'),
                                '-o', str(binary)], check=True, timeout=90)
                subprocess.run([str(binary)], check=True, timeout=30)


if __name__ == '__main__':
    unittest.main()
