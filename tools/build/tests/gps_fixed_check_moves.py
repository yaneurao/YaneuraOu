"""Compare fixed-buffer checking moves with the existing generator and order."""

import argparse
import os
from pathlib import Path
import subprocess

import cshogi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary')
    parser.add_argument('positions', type=Path, nargs='+')
    parser.add_argument('--baseline', help='executable built before the fixed-buffer change')
    args = parser.parse_args()
    for path in args.positions:
        rows = path.read_text().splitlines()
        if not rows:
            raise ValueError(f'{path}: empty')
        env = dict(os.environ, GPS_CORPUS_COMPARE_FIXED_CHECKS='1')
        result = subprocess.run([args.binary, 'checks'], input=''.join(row + '\n' for row in rows),
                                text=True, capture_output=True, check=True, timeout=120, env=env)
        if result.stderr.splitlines() != ['fixed-check-ok'] * len(rows) or len(result.stdout.splitlines()) != len(rows):
            raise RuntimeError(f'{path}: missing checking-move comparisons')
        if args.baseline:
            baseline = subprocess.run([args.baseline, 'checks'], input=''.join(row + '\n' for row in rows),
                                      text=True, capture_output=True, check=True, timeout=120)
            if baseline.stdout != result.stdout:
                raise RuntimeError(f'{path}: checking moves differ from the previous executable')
        checked = sum(cshogi.Board(row).is_check() for row in rows)
        print(f'{path.name}: {len(rows)} positions, {checked} in check; order matches', flush=True)


if __name__ == '__main__':
    main()
