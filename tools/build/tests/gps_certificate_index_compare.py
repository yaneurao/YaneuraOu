"""Compare bounded certificate lookup with and without its arena-backed index."""

import argparse
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('linear')
    parser.add_argument('indexed')
    parser.add_argument('positions', type=Path, help='11-ply sampled SFEN positions')
    parser.add_argument('--count', type=int, default=200)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('count must be positive')
    positions = args.positions.read_text().splitlines()[:args.count]
    if len(positions) != args.count:
        raise ValueError('insufficient positions')
    data = ''.join(position + '\t\n' for position in positions)
    env = dict(os.environ, GPS_CORPUS_HASH_MB='128')
    expected = None
    times = {'A': [], 'B': []}
    for key in 'ABBAABBA':
        binary = args.linear if key == 'A' else args.indexed
        start = time.monotonic()
        result = subprocess.run([binary, 'historydfpn17frontier', '100000'], input=data,
                                text=True, capture_output=True, check=True, timeout=300, env=env)
        times[key].append(time.monotonic() - start)
        output = (result.stdout, result.stderr)
        if expected is None:
            expected = output
        elif output != expected:
            raise RuntimeError('search results, node counts or statistics differ')
    print(f'{len(positions)} positions: search output, nodes and statistics match')
    for key in ('A', 'B'):
        print(key + ' seconds: ' + ' '.join(f'{elapsed:.3f}' for elapsed in times[key]))


if __name__ == '__main__':
    main()
