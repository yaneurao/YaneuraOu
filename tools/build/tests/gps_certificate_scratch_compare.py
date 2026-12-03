"""Compare vector and arena scratch storage for experimental certificate reuse."""

import argparse
import os
from pathlib import Path
import re
import subprocess


def compare(original, scratch, rows, limit):
    data = ''.join(row + '\n' for row in rows)
    env = dict(os.environ, GPS_CORPUS_HASH_MB='128')
    results = [subprocess.run([binary, 'historydfpn17frontier', str(limit)], input=data,
                              text=True, capture_output=True, check=True, timeout=300, env=env)
               for binary in (original, scratch)]
    old, new = results
    counts = re.findall(r' cert-scratch-capacity=(\d+)', new.stderr)
    if len(counts) != len(rows) or any(int(count) for count in counts):
        raise RuntimeError('scratch allocation was unavailable')
    if old.stdout != new.stdout or old.stderr != re.sub(r' cert-scratch-capacity=\d+', '', new.stderr):
        raise RuntimeError('search results, nodes or statistics differ')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original')
    parser.add_argument('scratch')
    parser.add_argument('positions', type=Path)
    parser.add_argument('--count', type=int, default=200)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('count must be positive')
    for plies in (7, 9, 11):
        rows = (args.positions / f'mate{plies}.sfen').read_text().splitlines()[:args.count]
        if len(rows) != args.count:
            raise ValueError('insufficient positions')
        compare(args.original, args.scratch, [row + '\t' for row in rows], 100000)
        print(f'mate{plies}: {len(rows)} identical searches', flush=True)
    data = Path(__file__).with_name('data')
    for name in ('gps_seventeen_history.tsv', 'gps_seventeen_problem_history_alt.tsv'):
        compare(args.original, args.scratch, [(data / name).read_text().strip()], 2000000)
        print(f'{name}: identical search', flush=True)


if __name__ == '__main__':
    main()
