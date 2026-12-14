"""Verify k8k8 for all king-square pairs and both sides.

Usage: python3 tools/tests/nnue/sfnnv20_k8k8_smoke.py PATH_TO_ENGINE
Build with SFNNv20_halfkahm2_2_3_5_k8k8_progress8.
"""
from pathlib import Path
import math
import re
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
ARCH = 'SFNNv20_halfkahm2_2_3_5_k8k8_progress8'


def board(black, white):
    ranks = []
    for rank in range(9):
        row, empty = '', 0
        for file in range(9):
            piece = 'K' if (file, rank) == black else 'k' if (file, rank) == white else ''
            if piece:
                if empty:
                    row += str(empty)
                    empty = 0
                row += piece
            else:
                empty += 1
        if empty:
            row += str(empty)
        ranks.append(row)
    return '/'.join(ranks)


def bucket(file, rank):
    if rank == 8 and file in (0, 8): return 0
    if rank == 8 and file == 4: return 1
    if rank == 7 and file == 4: return 2
    if rank == 8: return 3
    if rank == 7: return 4
    if rank == 6: return 5
    if rank >= 3: return 6
    return 7


def main(binary):
    with tempfile.TemporaryDirectory(prefix='yane-k8k8-') as directory:
        net = Path(directory) / 'nn.bin'
        subprocess.run([sys.executable, str(ROOT / 'tools/build/nnue_dummy_gen.py'), ARCH,
                        str(net), '--dummy-mode', 'zero'], check=True)
        width, h1, h2, stacks = 2, 3, 5, 512
        layer_size = 4 + h1 * 4 + h1 * width + h2 * 4 + h2 * h1 * 2 + 4 + 2 * (h1 + h2)
        with net.open('r+b') as stream:
            stream.seek(0, 2)
            start = stream.tell() - stacks * layer_size
            for index in range(stacks):
                stream.seek(start + index * layer_size + layer_size - (4 + 2 * (h1 + h2)))
                stream.write(struct.pack('<i', 256 * index))
        commands = ['usi', f'setoption name EvalDir value {directory}',
                    'setoption name USI_Hash value 16', 'setoption name Threads value 1',
                    'setoption name BookFile value no_book', 'setoption name FV_SCALE value 16', 'isready']
        expected = []
        for black_rank in range(9):
            for black_file in range(9):
                black = (black_file, black_rank)
                for white_rank in range(9):
                    for white_file in range(9):
                        white = (white_file, white_rank)
                        # Adjacent kings give check, where eval intentionally reports none.
                        if max(abs(black_file - white_file), abs(black_rank - white_rank)) <= 1:
                            continue
                        black_bucket = bucket(*black)
                        white_bucket = bucket(8 - white_file, 8 - white_rank)
                        for side in ('b', 'w'):
                            king_index = (black_bucket * 8 + white_bucket if side == 'b'
                                          else white_bucket * 8 + black_bucket)
                            index = king_index * 8 + 4  # zero progress weights
                            expected.append((black, white, side, index * 256 * 600 // 16384))
                            commands += [f'position sfen {board(black, white)} {side} - 1', 'eval']
        commands.append('quit')
        result = subprocess.run([str(Path(binary).resolve())], input='\n'.join(commands) + '\n',
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                timeout=120, check=True)
        actual = [int(x) for x in re.findall(r'Final evaluation: .*?, (-?\d+) \(internal units\)', result.stdout)]
        if len(actual) != len(expected):
            raise AssertionError(f'expected {len(expected)} evaluations, got {len(actual)}:\n{result.stdout[-4000:]}')
        for (black, white, side, score), observed in zip(expected, actual):
            if score != observed:
                raise AssertionError(f'{black=} {white=} {side=}: expected {score}, got {observed}')
        print(f'k8k8 progress8: {len(actual)} king-square/side combinations passed')

        # Set all progress weights equal. The 38 non-king slots in each view
        # then yield a constant logit of 76 * weight, independent of position.
        progress = Path(directory) / 'progress.bin'
        count = progress.stat().st_size // 8
        for bucket_index in range(8):
            probability = (bucket_index + 0.5) / 8
            weight = math.log(probability / (1 - probability)) / 76
            progress.write_bytes(struct.pack('<d', weight) * count)
            lines = ['usi', f'setoption name EvalDir value {directory}',
                     'setoption name USI_Hash value 16', 'setoption name Threads value 1',
                     'setoption name BookFile value no_book', 'setoption name FV_SCALE value 16', 'isready']
            for side in ('b', 'w'):
                lines += [f'position sfen {board((4, 8), (0, 0))} {side} - 1', 'eval']
            lines.append('quit')
            result = subprocess.run([str(Path(binary).resolve())], input='\n'.join(lines) + '\n',
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    timeout=30, check=True)
            scores = [int(x) for x in re.findall(r'Final evaluation: .*?, (-?\d+) \(internal units\)', result.stdout)]
            wanted = [((king_index * 8 + bucket_index) * 256 * 600 // 16384)
                      for king_index in (8, 1)]
            if scores != wanted:
                raise AssertionError(f'progress {bucket_index}: expected {wanted}, got {scores}')
        print('k8k8: all 8 progress buckets and both sides passed')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
