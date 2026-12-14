"""Exercise every king-rank pair and side to move with identifiable SFNN2 stacks.

Usage: python3 tools/tests/nnue/sfnn2_k5k5_smoke.py PATH_TO_K5K5_PROGRESS8_ENGINE
"""
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
ARCH = 'SFNNv20_halfkahm2_1024_16_32_k5k5_progress8'


def board(black_rank, white_rank):
    ranks = []
    for rank in range(9):
        squares = [''] * 9
        if rank == black_rank:
            squares[6] = 'K'
        if rank == white_rank:
            squares[2] = 'k'
        row, empty = '', 0
        for piece in squares:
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


def bucket(rank):
    return rank // 3 if rank < 6 else rank - 4


def main(binary):
    with tempfile.TemporaryDirectory(prefix='yane-k5k5-') as directory:
        net = Path(directory) / 'nn.bin'
        subprocess.run([sys.executable, str(ROOT / 'tools/build/nnue_dummy_gen.py'),
                        ARCH, str(net), '--dummy-mode', 'zero'], check=True)
        # Give every stack a distinct output bias; all other weights are zero.
        # Zero progress weights select bucket 4 of 8.
        layer_size = 4 + 16*4 + 16*1024 + 32*4 + 32*16*2 + 4 + 2*(16+32)
        with net.open('r+b') as stream:
            stream.seek(0, 2)
            start = stream.tell() - 200 * layer_size
            for index in range(200):
                stream.seek(start + index * layer_size + layer_size - 100)
                stream.write(struct.pack('<i', 256 * index))
        commands = ['usi', f'setoption name EvalDir value {directory}',
                    'setoption name BookFile value no_book',
                    'setoption name FV_SCALE value 16', 'isready']
        expected = []
        for black_rank in range(9):
            for white_rank in range(9):
                black, white = bucket(black_rank), bucket(8 - white_rank)
                for side in ('b', 'w'):
                    king_index = black * 5 + white if side == 'b' else white * 5 + black
                    index = king_index * 8 + 4
                    expected.append((black_rank, white_rank, side, index * 256 * 600 // 16384))
                    commands += [f'position sfen {board(black_rank, white_rank)} {side} - 1', 'eval']
        commands.append('quit')
        result = subprocess.run([str(Path(binary).resolve())], input='\n'.join(commands) + '\n',
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                timeout=120, check=True)
        actual = [int(x) for x in re.findall(r'Final evaluation: .*?, (-?\d+) \(internal units\)', result.stdout)]
        if len(actual) != len(expected):
            raise AssertionError(f'Expected {len(expected)} evaluations, got {len(actual)}:\n{result.stdout}')
        for (black_rank, white_rank, side, score), observed in zip(expected, actual):
            if score != observed:
                raise AssertionError(f'black rank {black_rank + 1}, white rank {white_rank + 1}, '
                                     f'side {side}: expected {score}, got {observed}')
        print(f'k5k5 progress8: {len(actual)} king-rank/side combinations passed')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
