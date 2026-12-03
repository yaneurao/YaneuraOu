"""Compare node-local and external tracking of certificate reuse diagnostics."""

import argparse
from collections import Counter
import os
from pathlib import Path
import re
import subprocess


def compare(old_binary, new_binary, rows, limit):
    env = dict(os.environ, GPS_CORPUS_HASH_MB='128', GPS_CORPUS_NODE_BYTES='1')
    data = ''.join(row + '\n' for row in rows)
    old, new = [subprocess.run([binary, 'historydfpn17frontier', str(limit)], input=data,
                               text=True, capture_output=True, check=True, timeout=300, env=env)
                for binary in (old_binary, new_binary)]
    lines = new.stderr.splitlines()
    if len(lines) != len(rows):
        raise RuntimeError('missing results')
    counts = Counter()
    for line in lines:
        if 'cert-node-pending=1' not in line:
            raise RuntimeError('node-local pending mode was not enabled')
        for field in ('cert-node-bytes', 'cert-hits', 'cert-confirmed', 'cert-applied'):
            match = re.search(r'\b' + field + r'=(\d+)', line)
            if not match:
                raise RuntimeError(f'missing {field}')
            if field == 'cert-node-bytes':
                counts['node-bytes'] = int(match[1])
            else:
                counts[field] += int(match[1])
    if old.stdout != new.stdout or old.stderr != new.stderr.replace(' cert-node-pending=1', ''):
        raise RuntimeError('node-local pending changed search or statistics')
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old')
    parser.add_argument('new')
    parser.add_argument('positions', type=Path)
    parser.add_argument('--count', type=int, default=200)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('count must be positive')
    total = Counter()
    for plies in (7, 9, 11):
        positions = (args.positions / f'mate{plies}.sfen').read_text().splitlines()[:args.count]
        if len(positions) != args.count:
            raise ValueError('insufficient positions')
        counts = compare(args.old, args.new, [position + '\t' for position in positions], 100000)
        print(f'mate{plies}: {len(positions)} identical searches, '
              + ' '.join(f'{k}={v}' for k, v in sorted(counts.items())), flush=True)
        total.update({k: v for k, v in counts.items() if k != 'node-bytes'})
    data = Path(__file__).with_name('data')
    for name in ('gps_seventeen_history.tsv', 'gps_seventeen_problem_history_alt.tsv'):
        counts = compare(args.old, args.new, [(data / name).read_text().strip()], 2000000)
        print(f'{name}: identical search, ' + ' '.join(f'{k}={v}' for k, v in sorted(counts.items())), flush=True)
        total.update({k: v for k, v in counts.items() if k != 'node-bytes'})
    if not total['cert-hits']:
        raise RuntimeError('no certificate hit was tested')


if __name__ == '__main__':
    main()
