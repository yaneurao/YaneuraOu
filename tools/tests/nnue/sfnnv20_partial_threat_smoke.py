"""Run with an SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1536_16_64_k4k4 engine."""
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from sfnn2_k5k5_smoke import board

ARCH = 'SFNNV20_HALFKAHM2_CYF_THREATFULL_NEE_CYF_EK_1536_16_64_K4K4'
FT = 1536


def header(suffix):
    name = (ARCH + suffix).encode('ascii')
    return struct.pack('<III', 0x32534659, 0x32534E4E, len(name)) + name


def write_net(path, width, compact):
    # Compare the same weights saved in both layouts. Read both ends of each
    # active half via the L1 shortcut. Other columns should contribute zero.
    with path.open('wb') as f:
        f.write(header(f',ThreatWidth={width}' if compact else ''))
        f.write(struct.pack('<I', 0x5F134AB8))
        f.write(struct.pack('<h', 100) * FT)
        f.seek(73305 * FT, 1)
        half = width // 2
        row = bytearray(width if compact else FT)
        if width:
            for start, value in [(0, 2), (len(row) // 2, 5)]:
                row[start] = value
                row[start + half - 1] = value + 1
            for _ in range(216720 // 240):
                f.write(row * 240)
        else:
            f.seek(216720 * FT, 1)
        f.seek(1296 * FT, 1)
        for bucket in range(16):
            f.write(struct.pack('<I', 0x32534E4E))
            f.seek(16 * 4 + 14 * FT, 1)
            l1 = bytearray(FT)
            for i in (0, half - 1, half, FT // 2 - 1):
                l1[i] = 50
            f.write(l1 if width else bytes(FT))
            f.seek(FT + 64 * 4 + 64 * 32, 1)
            f.write(struct.pack('<i', 256 * bucket))
            f.write(bytes(160))


def run(binary, root, commands):
    return subprocess.run([binary], cwd=root, input='\n'.join(commands + ['quit', '']),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, check=True, timeout=90).stdout


def main(binary):
    with tempfile.TemporaryDirectory(prefix='yo-threat-') as tmp:
        root = Path(tmp)
        net = root / 'nn.bin'
        invalid = ['', '0', '1', '513', '1536', '1538', '-2', '512x',
                   '9999999999999999999', '512,ThreatWidth=512']
        for i, value in enumerate(invalid):
            (root / str(i)).write_bytes(header(',ThreatWidth=' + value))
        info = run(binary, root, ['test nn info ' + ' '.join(map(str, range(len(invalid))))])
        assert info.count('failed to read header') == len(invalid), info
        setup = ['usi', 'setoption name BookFile value no_book', 'setoption name FV_SCALE value 16',
                 f'setoption name EvalDir value {root}', 'isready']

        def evaluate(commands):
            text = run(binary, root, setup + commands)
            values = re.findall(r'Final evaluation: .*?, (-?\d+) \(internal units\)', text)
            assert len(values) == commands.count('eval'), text
            return list(map(int, values))

        ranks = [0, 0, 0, 1, 1, 1, 1, 2, 3]
        commands, expected = [], []
        write_net(net, 0, False)
        for br in range(9):
            for wr in range(9):
                for side in ('b', 'w'):
                    a, b = ranks[br], ranks[8 - wr]
                    bucket = 4*a+b if side == 'b' else 4*b+a
                    expected.append(bucket * 256 * 600 // 16384)
                    commands.extend([f'position sfen {board(br, wr)} {side} - 1', 'eval'])
        assert evaluate(commands) == expected
        commands = ['position startpos', 'eval', 'position startpos moves 7g7f 3c3d', 'eval']
        # 1026 also exercises overlapping source and destination in the expansion.
        for width in (512, 1026):
            write_net(net, width, False)
            full = evaluate(commands)
            write_net(net, width, True)
            partial = evaluate(commands)
            assert partial == full and full[0] > (15*256 + 4*50*19)*600//16384, (width, full, partial)
        print('k4k4: 162 rank/side combinations, partial Threat rows and invalid headers passed')


if __name__ == '__main__':
    main(str(Path(sys.argv[1]).resolve()))
