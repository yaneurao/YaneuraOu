"""Check new and legacy CYF headers against a small SFNNv20 engine.

Usage: python3 tools/tests/nnue/sfnnv20_compat_smoke.py /path/to/engine
Build with SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_2_3_5_k3k3_progress8.
"""
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ARCH = 'SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_2_3_5_k3k3_progress8'


def main():
    engine = str(Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory(prefix='sfnnv20-compat-') as tmp:
        root = Path(tmp)
        original = root / 'original'
        subprocess.run([sys.executable, str(ROOT / 'tools/build/nnue_dummy_gen.py'), ARCH,
                        str(original / 'nn.bin'), '--dummy-mode', 'zero'],
                       stdout=subprocess.DEVNULL, check=True)
        data = (original / 'nn.bin').read_bytes()
        size = struct.unpack_from('<I', data, 8)[0]
        name = data[12:12 + size]
        assert name.startswith(b'SFNNV20_')
        for case in ('current', 'legacy', 'mismatch'):
            directory = root / case
            directory.mkdir()
            shutil.copy(original / 'progress.bin', directory / 'progress.bin')
            if case == 'legacy':
                header = b'SFNN2_' + name[len(b'SFNNV20_'):]
            elif case == 'mismatch':
                header = name.replace(b'_NEE_', b'_NEX_')
                assert header != name
            else:
                header = name
            (directory / 'nn.bin').write_bytes(data[:8] + struct.pack('<I', len(header))
                                                + header + data[12 + size:])
            commands = (f'setoption name USI_Hash value 16\nsetoption name BookFile value no_book\n'
                        f'setoption name EvalDir value {directory}\nisready\nposition startpos\neval\nquit\n')
            result = subprocess.run([engine], input=commands, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, timeout=30)
            accepted = result.returncode == 0 and 'Final evaluation:' in result.stdout
            if accepted != (case != 'mismatch'):
                raise AssertionError(f'{case}: unexpected result\n{result.stdout}')
            print(f'{case}: {"accepted" if accepted else "rejected"}')


if __name__ == '__main__':
    main()
