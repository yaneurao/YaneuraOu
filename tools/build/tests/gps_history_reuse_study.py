"""Measure repeated exact positions in the history df-pn tree, without reusing proofs."""

import argparse
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instrumented', help='corpus executable built with GPS_DFPN_REUSE_STUDY')
    parser.add_argument('reference', help='corpus executable without instrumentation')
    parser.add_argument('corpus', type=Path)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--nodes', type=int, default=100000)
    args = parser.parse_args()
    if min(args.count, args.nodes) < 1:
        parser.error('limits must be positive')
    for depth in (7, 9, 11):
        positions = (args.corpus / f'mate{depth}.sfen').read_text().splitlines()[:args.count]
        if len(positions) != args.count:
            raise ValueError(f'mate{depth}: insufficient positions')
        data = ''.join(position + '\t\n' for position in positions)
        def run(binary):
            return subprocess.run([binary, 'historydfpn17frontier', str(args.nodes)], input=data,
                                  text=True, capture_output=True, check=True, timeout=300)
        reference, trial = run(args.reference), run(args.instrumented)
        if reference.stdout != trial.stdout:
            raise RuntimeError(f'mate{depth}: instrumentation changed output')
        old, new = reference.stderr.splitlines(), trial.stderr.splitlines()
        if len(old) != args.count or len(new) != args.count:
            raise RuntimeError(f'mate{depth}: unexpected log count')
        stats = []
        for original, observed in zip(old, new):
            match = re.fullmatch(r'(.*) study-unique=(\d+) study-repeated=(\d+) '
                                 r'study-same-depth=(\d+) study-collisions=(\d+) study-omitted=(\d+)', observed)
            if not match or match[1] != original:
                raise RuntimeError(f'mate{depth}: instrumentation changed status: {observed}')
            values = tuple(int(x) for x in match.groups()[1:])
            if values[0] > 100000 or values[2] > values[1]:
                raise RuntimeError(f'mate{depth}: invalid study counts: {observed}')
            stats.append(values)
        total = tuple(sum(row[i] for row in stats) for i in range(5))
        print(f'mate{depth}: unique={total[0]} repeated={total[1]} same-depth={total[2]} '
              f'collisions={total[3]} omitted={total[4]} '
              f'positions-with-repeats={sum(row[1] > 0 for row in stats)}', flush=True)


if __name__ == '__main__':
    main()
