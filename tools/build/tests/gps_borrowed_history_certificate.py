"""Compare owned and borrowed history certificate verification on real positions."""

import argparse
from collections import Counter
import os
from pathlib import Path

from gps_certificate_reuse_independent import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus_binary')
    parser.add_argument('positions', type=Path)
    parser.add_argument('--count', type=int, default=50)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('count must be positive')
    # The test executable checks the two verifier results, node counts and
    # restored context before printing this marker.
    os.environ['GPS_CORPUS_VERIFY_BORROWED'] = '1'
    cases = []
    for plies in (7, 9, 11):
        positions = (args.positions / f'mate{plies}.sfen').read_text().splitlines()[:args.count]
        if len(positions) != args.count:
            raise ValueError('insufficient sampled positions')
        cases.extend((position, [], 100000) for position in positions)
    data = Path(__file__).with_name('data')
    for name in ('gps_seventeen_history.tsv', 'gps_seventeen_problem_history_alt.tsv'):
        sfen, history = (data / name).read_text().strip().split('\t')
        cases.append((sfen, history.split(), 2000000))
    counts = Counter()
    for sfen, history, limit in cases:
        status, proof, log = run(args.corpus_binary, sfen, history, limit)
        counts[status] += 1
        if proof:
            if 'borrowed-verify=verified' not in log:
                raise RuntimeError('borrowed-history verifier was not exercised')
            counts['independently-verified'] += 1
    print(' '.join(f'{name}={value}' for name, value in sorted(counts.items())), flush=True)


if __name__ == '__main__':
    main()
