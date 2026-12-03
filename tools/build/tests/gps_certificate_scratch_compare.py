"""Compare vector and arena scratch storage for experimental certificate reuse."""

import argparse
import os
from pathlib import Path
import re
import subprocess


def compare(original, scratch, rows, limit, adopting=False):
    data = ''.join(row + '\n' for row in rows)
    env = dict(os.environ, GPS_CORPUS_HASH_MB='128')
    results = [subprocess.run([binary, 'historydfpn17frontier', str(limit)], input=data,
                              text=True, capture_output=True, check=True, timeout=300, env=env)
               for binary in (original, scratch)]
    old, new = results
    counts = re.findall(r' cert-scratch-capacity=(\d+)', new.stderr)
    if len(counts) != len(rows) or any(int(count) for count in counts):
        raise RuntimeError('scratch allocation was unavailable')
    log = new.stderr
    total_adopted = 0
    if adopting:
        lines = new.stderr.splitlines()
        for line in lines:
            stored = re.search(r'\bcert-stored=(\d+)', line)
            adopted = re.search(r'\bcert-scratch-adopted=(\d+)', line)
            if not stored or not adopted or int(stored[1]) != int(adopted[1]):
                raise RuntimeError('not every stored certificate was adopted')
            total_adopted += int(adopted[1])
        log = re.sub(r' cert-scratch-adopted=\d+', '', log)
    else:
        log = re.sub(r' cert-scratch-capacity=\d+', '', log)
    if old.stdout != new.stdout or old.stderr != log:
        raise RuntimeError('search results, nodes or statistics differ')
    return total_adopted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original')
    parser.add_argument('scratch')
    parser.add_argument('positions', type=Path)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--adopting', action='store_true', help='compare copying against arena ownership transfer')
    args = parser.parse_args()
    if args.count < 1:
        parser.error('count must be positive')
    for plies in (7, 9, 11):
        rows = (args.positions / f'mate{plies}.sfen').read_text().splitlines()[:args.count]
        if len(rows) != args.count:
            raise ValueError('insufficient positions')
        adopted = compare(args.original, args.scratch, [row + '\t' for row in rows], 100000, args.adopting)
        print(f'mate{plies}: {len(rows)} identical searches, {adopted} adopted certificates', flush=True)
    data = Path(__file__).with_name('data')
    for name in ('gps_seventeen_history.tsv', 'gps_seventeen_problem_history_alt.tsv'):
        adopted = compare(args.original, args.scratch, [(data / name).read_text().strip()], 2000000, args.adopting)
        print(f'{name}: identical search, {adopted} adopted certificates', flush=True)


if __name__ == '__main__':
    main()
