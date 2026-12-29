"""SFNN2 architecture parsing and integer forward regression tests."""
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

BUILD = Path(__file__).resolve().parents[2] / "build"
ROOT = BUILD.parents[1]
sys.path.insert(0, str(BUILD))
from nnue_dummy_gen import NNUE_FEATURES, parse_arch

ARCH = 'SFNNv20_halfkahm2_1024_16_32_k3k3_progress8'


class Sfnn2Test(unittest.TestCase):
    def test_old_prefix_is_rejected(self):
        old = 'SFNN2_halfkahm2_1024_16_32_k3k3_progress8'
        with self.assertRaisesRegex(ValueError, 'SFNNv20'):
            parse_arch(old)
        with tempfile.TemporaryDirectory(prefix='sfnnv20-reject-') as tmp:
            result = subprocess.run([sys.executable, str(BUILD / 'nnue_arch_gen.py'), old, tmp],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('SFNNv20', result.stderr)
        if shutil.which('make'):
            result = subprocess.run(['make', '-n', 'normal', 'YANEURAOU_EDITION=YANEURAOU_ENGINE_' + old],
                                    cwd=ROOT / 'source', stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('SFNNv20', result.stderr)

    def test_standalone_threat(self):
        for feature in ('ThreatFull', 'ThreatFullSD'):
            for shape in ('1536_16_64_k4k4', '1024_16_32_Progress8'):
                arch = f'SFNNv20_halfkahm2_{feature}_{shape}'
                spec = parse_arch(arch)
                self.assertEqual(spec['arch'], arch.upper())
                self.assertEqual(spec['cyf'], ['THREATFULL', 'SYMDEDUP'] if feature.endswith('SD')
                                 else ['THREATFULL'])
        for invalid in ('ThreatFullSD_NEE', 'ThreatFull_NEE', 'ThreatFullSD_CYF_EK'):
            with self.assertRaises(ValueError):
                parse_arch(f'SFNNv20_halfkahm2_{invalid}_1536_16_64_k4k4')

    def test_architecture_and_variants(self):
        for suffix in ('k4k4', 'king4_by_king4'):
            parsed = parse_arch('SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1536_16_64_' + suffix)
            self.assertEqual((parsed['king_buckets'], parsed['layer_stacks']), (16, 16))
        spec = parse_arch(ARCH)
        self.assertTrue(spec['sfnn2'])
        self.assertEqual((spec['feature'], spec['transformed_dims'], spec['hidden1'],
                          spec['hidden2'], spec['layer_stacks']), ('halfkahm2', 1024, 16, 32, 72))
        for arch in ('SFNNv20_halfkahm2_1024_16_32_k5k5_progress8',
                     'SFNN_halfkahm2_1024_15_32_king5_by_king5_progress8'):
            with self.subTest(arch=arch):
                parsed = parse_arch(arch)
                self.assertEqual(parsed['layer_stacks'], 200)
                self.assertEqual(parsed['king_buckets'], 25)
        self.assertEqual(parse_arch('SFNNv20_halfkahm2_1024_16_32_k5k5')['layer_stacks'], 25)
        self.assertEqual(parse_arch('SFNNv20_halfkahm2_1024_16_32_hand4_k5k5_progress8')['layer_stacks'], 800)
        for arch in ('SFNNv20_halfkahm2_1024_16_32_k8k8_progress8',
                     'SFNN_halfkahm2_1024_15_32_king8_by_king8_progress8'):
            with self.subTest(arch=arch):
                parsed = parse_arch(arch)
                self.assertEqual(parsed['layer_stacks'], 512)
                self.assertEqual(parsed['king_buckets'], 64)
        self.assertEqual(parse_arch('SFNNv20_halfkahm2_1024_16_32_k8k8')['layer_stacks'], 64)
        self.assertEqual(parse_arch('SFNNv20_halfkahm2_1024_16_32_hand4_k8k8_progress8')['layer_stacks'], 2048)
        with self.assertRaises(ValueError):
            parse_arch('SFNNv20_halfkahm2_1024_16_32_k3k3_k5k5')
        for arch in ('SFNNv20_halfkahm2_1024_16_32_progress8',
                     'SFNNv20_halfka2_2304_15_64_k21k21_progress8',
                     'SFNNv20_ka2_66_3_5',
                     'SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_66_3_5_progress8',
                     'SFNNv20_halfkahm2_256_4_5_c0_s64x4'):
            self.assertTrue(parse_arch(arch)['sfnn2'])
        for arch in ('SFNNv20_halfkahm2_1023_16_32_progress8',
                     'SFNNv20_halfkahm2_1024_1_32_progress8',
                     'SFNNv20X_halfkahm2_1024_16_32_k3k3_progress8'):
            with self.subTest(arch=arch), self.assertRaises(ValueError):
                parse_arch(arch)

    @unittest.skipUnless(shutil.which('clang++') or shutil.which('g++'), 'requires a C++ compiler')
    def test_integer_forward_and_parameter_roundtrip(self):
        compiler = shutil.which('clang++') or shutil.which('g++')
        with tempfile.TemporaryDirectory(prefix='sfnn2-forward-') as tmp:
            binary = Path(tmp) / ('test.exe' if os.name == 'nt' else 'test')
            subprocess.run([compiler, '-std=c++17', '-O2', '-DYANEURAOU_ENGINE_SFNN',
                            '-I', str(ROOT / 'source'),
                            str(Path(__file__).resolve().parent / 'sfnn2_forward_test.cpp'), '-o', str(binary)],
                           check=True)
            subprocess.run([str(binary)], check=True)

    @unittest.skipUnless(shutil.which('g++') and Path('/proc/cpuinfo').exists(),
                         'requires g++ and Linux CPU feature information')
    def test_avx2_integer_forward(self):
        import resource
        if 'avx2' not in Path('/proc/cpuinfo').read_text().lower().split():
            self.skipTest('CPU lacks AVX2')
        with tempfile.TemporaryDirectory(prefix='sfnn2-avx2-') as tmp:
            binary = Path(tmp) / 'test'
            subprocess.run([shutil.which('g++'), '-std=c++17', '-O2', '-mavx2',
                            '-DYANEURAOU_ENGINE_SFNN', '-DUSE_AVX2',
                            '-I', str(ROOT / 'source'),
                            str(Path(__file__).resolve().parent / 'sfnn2_forward_test.cpp'),
                            '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)
            for mode in range(8):
                result = subprocess.run([str(binary), str(mode)], stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE,
                                        preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b'SFNN2 network accumulator overflow', result.stderr)

    @unittest.skipUnless(shutil.which('g++') and Path('/proc/cpuinfo').exists(),
                         'requires g++ and Linux CPU feature information')
    def test_avxvnni_integer_forward(self):
        import resource
        if 'avx_vnni' not in Path('/proc/cpuinfo').read_text().lower().split():
            self.skipTest('CPU lacks AVX-VNNI')
        with tempfile.TemporaryDirectory(prefix='sfnn2-avxvnni-') as tmp:
            binary = Path(tmp) / 'test'
            subprocess.run([shutil.which('g++'), '-std=c++17', '-O2', '-march=alderlake',
                            '-DYANEURAOU_ENGINE_SFNN', '-DUSE_AVX2', '-DUSE_VNNI',
                            '-DUSE_AVXVNNI', '-I', str(ROOT / 'source'),
                            str(Path(__file__).resolve().parent / 'sfnn2_forward_test.cpp'),
                            '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)
            for mode in range(8):
                result = subprocess.run([str(binary), str(mode)], stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE,
                                        preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b'SFNN2 network accumulator overflow', result.stderr)

    @unittest.skipUnless(shutil.which('g++') and Path('/proc/cpuinfo').exists(),
                         'requires g++ and Linux CPU feature information')
    def test_avx512_integer_forward(self):
        import resource
        flags = Path('/proc/cpuinfo').read_text().lower()
        if not all(feature in flags for feature in ('avx512f', 'avx512bw', 'avx512vl', 'avx512dq')):
            self.skipTest('CPU lacks AVX512 features')
        variants = [('-mavx512f', '-mavx512bw', '-mavx512vl', '-mavx512dq')]
        if 'avx512_vnni' in flags:
            variants.append((*variants[0], '-mavx512vnni', '-DUSE_VNNI'))
            # SFNN2 keeps VNNI even when the legacy H1=7 switch is present.
            variants.append((*variants[-1], '-DNNUE_SFNN2', '-DNNUE_SFNN_HIDDEN1_7'))
            variants.append((*variants[0], '-mavx512vnni', '-DUSE_VNNI',
                             '-DNNUE_SFNN2', '-DNNUE_CYF_SYMDEDUP'))
        if 'avx512_vbmi2' in flags:
            variants.append((*variants[0], '-mavx512vbmi2', '-DUSE_AVX512ICL'))
        with tempfile.TemporaryDirectory(prefix='sfnn2-avx512-') as tmp:
            binary = Path(tmp) / 'test'
            for variant in variants:
                with self.subTest(flags=variant):
                    subprocess.run([shutil.which('g++'), '-std=c++17', '-O2',
                                    '-DYANEURAOU_ENGINE_SFNN', '-DUSE_AVX512', *variant,
                                    '-I', str(ROOT / 'source'),
                                    str(Path(__file__).resolve().parent / 'sfnn2_forward_test.cpp'),
                                    '-o', str(binary)], check=True)
                    subprocess.run([str(binary)], check=True)
                    for mode in range(8):
                        result = subprocess.run([str(binary), str(mode)], stdout=subprocess.PIPE,
                                                stderr=subprocess.PIPE,
                                                preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)))
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn(b'SFNN2 network accumulator overflow', result.stderr)

    def test_generator_rejects_unimplemented_architecture(self):
        with tempfile.TemporaryDirectory(prefix='sfnn2-header-') as tmp:
            command = [sys.executable, str(BUILD / 'nnue_arch_gen.py')]
            subprocess.run([*command, ARCH, tmp], check=True, stdout=subprocess.PIPE)
            header = (Path(tmp) / f'{ARCH}.h').read_text()
            self.assertIn('#define NNUE_SFNN2', header)
            self.assertIn('using NetworkBase = Sfnn2Network<kInputDims, kHidden1Dims, kHidden2Dims,', header)
            result = subprocess.run([*command, 'SFNNv20_halfkahm2_1023_16_32_progress8', tmp],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertNotEqual(result.returncode, 0)

    def test_variable_shape_and_feature_file_layout(self):
        arch = 'SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_2_3_5_k3k3_progress8'
        spec = parse_arch(arch)
        self.assertEqual(spec['cyf'], ['THREATFULL', 'NEE', 'EK'])
        with tempfile.TemporaryDirectory(prefix='sfnn2-model-') as tmp:
            output = Path(tmp) / 'nn.bin'
            subprocess.run([sys.executable, str(BUILD / 'nnue_dummy_gen.py'),
                            arch, str(output), '--dummy-mode', 'zero'],
                           check=True, stdout=subprocess.PIPE)
            data = output.read_bytes()
            name = arch.upper().encode('ascii')
            self.assertEqual(struct.unpack_from('<III', data), (0x32534659, 0x32534E4E, len(name)))
            self.assertEqual(data[12:12 + len(name)], name)
            rows = NNUE_FEATURES['halfkahm2'].dimensions + 216720 + 1296
            bucket_size = 4 + 4 * 3 + 3 * 2 + 4 * 5 + 5 * 2 * 3 + 4 + 2 * (3 + 5)
            bucket_start = 12 + len(name) + 4 + 2 * 2 + rows * 2
            self.assertEqual(len(data), bucket_start + 72 * bucket_size)
            self.assertEqual(struct.unpack_from('<I', data, bucket_start)[0], 0x32534E4E)


if __name__ == '__main__':
    unittest.main()
