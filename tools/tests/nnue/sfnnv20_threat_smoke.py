"""Compare BulletOu's ThreatFull and ThreatFullSD examples on two k4k4 engines."""
from pathlib import Path
import re
import struct
import sys
import tempfile

from sfnnv20_partial_threat_smoke import FT, run

COUNTS = (72, 324, 112, 328, 416, 816, 1296, 1104, 1552)


def gold_row(side, src, dst):
    # BulletOu orders empty-board targets by oriented square within each source.
    forward = 1 if side else -1
    pairs = [(a, b) for a in range(81) for b in range(81)
             if (abs(a // 9 - b // 9), b % 9 - a % 9)
             in ((1, forward), (1, 0), (0, forward), (0, -forward))]
    assert len(pairs) == COUNTS[4]
    return side * 108360 + sum(COUNTS[:4]) * 18 + COUNTS[4] * (9 * side + 4) + pairs.index((src, dst))


def write_model(net, sd, width):
    name = 'SFNNV20_HALFKAHM2_THREATFULL' + ('SD' if sd else '') + '_1536_16_64_K4K4'
    if width != FT:
        name += f',ThreatWidth={width}'
    with net.open('wb') as f:
        f.write(struct.pack('<III', 0x32534659, 0x32534E4E, len(name)) + name.encode())
        f.write(struct.pack('<I', 0x5F134AB8))
        f.write(struct.pack('<h', 64) * FT)
        f.seek(73305 * FT, 1)
        start = f.tell()
        # Weights depend on attacker class. Vary an unused column by row too
        # so that the incremental test sees changes even within a class.
        for _ in range(2):
            for cls, count in enumerate(COUNTS):
                row = bytearray(width)
                row[0] = 16 if cls in (3, 8) else 8
                block = bytearray()
                for i in range(18 * count):
                    row[1] = i % 127
                    block.extend(row)
                f.write(block)
        # Make the two directions distinguishable in each view. The shortcut
        # reads only the side-to-move accumulator, with its second half at 64.
        for side, a, b in ((0, 16, 25), (1, 55, 64)):
            for src, dst, weight in ((a, b, 16), (b, a, 32)):
                f.seek(start + gold_row(side, src, dst) * width)
                f.write(bytes([weight]))
        f.seek(start + 216720 * width)
        for _ in range(16):
            f.write(struct.pack('<I', 0x32534E4E))
            f.seek(16 * 4 + 14 * FT, 1)
            f.write(bytes([100]))
            f.seek(2 * FT - 1 + 64 * 4 + 64 * 32, 1)
            f.write(bytes(4 + 160))


def main(full, dedup):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        setup = ['usi', 'setoption name BookFile value no_book', 'setoption name FV_SCALE value 16',
                 f'setoption name EvalDir value {root}', 'isready']
        positions = ['k8/9/9/9/9/9/9/6GG1/8K', '8k/9/9/9/9/9/9/1GG6/K8']
        commands = [cmd for pos in positions for turn in 'bw'
                    for cmd in (f'position sfen {pos} {turn} - 1', 'eval')]
        # BulletOu fixtures: pawn to friendly silver, pawn vs opposing silver,
        # rook vs dragon, then the same ray blocked by a pawn.
        for ranks in ('9/9/6S2/6P2', '9/9/6s2/6P2', '6+r2/9/9/9', '6+r2/9/6P2/9'):
            if '+r' in ranks:
                pos = f'k8/{ranks}/6R2/9/9/8K'
            else:
                pos = f'k8/9/{ranks}/9/9/8K'
            commands.extend([f'position sfen {pos} b - 1', 'eval'])
        for sd, binary, other in ((False, full, dedup), (True, dedup, full)):
            for width in (512, FT):
                write_model(root / 'nn.bin', sd, width)
                assert 'failed to read header' in run(other, root, ['test nn info nn.bin'])
                out = run(binary, root, setup + commands + ['test nn test_accumulator 10'])
                scores = re.findall(r'Final evaluation: .*?, (-?\d+) \(internal units\)', out)
                mutual = 10 if sd else 11
                activations = [12 if sd else 14] * 4 + [9, mutual, mutual, 11]
                expected = [v * 100 * 600 // 16384 for v in activations]
                assert list(map(int, scores)) == expected, (scores, expected, out[-500:])
                assert 'test_accumulator passed' in out, out[-500:]
                print(binary, width, scores, 'passed')


if __name__ == '__main__':
    main(*(str(Path(p).resolve()) for p in sys.argv[1:]))
