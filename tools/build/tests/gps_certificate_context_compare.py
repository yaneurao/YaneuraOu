"""Compare proof reuse with copied and borrowed current histories."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import time


def compare(original, borrowed, rows, nodes):
    data = ''.join(row + '\n' for row in rows)
    env = dict(os.environ, GPS_CORPUS_HASH_MB='128')
    results = []
    for binary in (original, borrowed):
        results.append(subprocess.run([binary, 'historydfpn17frontier', str(nodes)], input=data,
                                      text=True, capture_output=True, check=True, timeout=300, env=env))
    old, new = results
    lines = new.stderr.splitlines()
    if len(lines) != len(rows):
        raise RuntimeError('incorrect result count')
    total = 0
    for line in lines:
        probes = re.search(r'\bcert-probes=(\d+)', line)
        contexts = re.search(r'\bcert-borrowed-probes=(\d+)', line)
        if not probes or not contexts or int(probes[1]) != int(contexts[1]):
            raise RuntimeError('borrowed verifier was not used for every probe')
        total += int(contexts[1])
    normalized = re.sub(r' cert-borrowed-probes=\d+', '', new.stderr)
    if old.stdout != new.stdout or old.stderr != normalized:
        raise RuntimeError('search output, node counts or statistics differ')
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original')
    parser.add_argument('borrowed')
    parser.add_argument('positions', type=Path)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--timing', action='store_true', help='also time the 11-ply set in ABBA order')
    args = parser.parse_args()
    if args.count < 1:
        parser.error('count must be positive')
    for plies in (7, 9, 11):
        rows = (args.positions / f'mate{plies}.sfen').read_text().splitlines()[:args.count]
        if len(rows) != args.count:
            raise ValueError('insufficient positions')
        probes = compare(args.original, args.borrowed, [row + '\t' for row in rows], 100000)
        print(f'mate{plies}: {len(rows)} identical searches, {probes} borrowed probes', flush=True)
    if args.timing:
        rows = (args.positions / 'mate11.sfen').read_text().splitlines()[:args.count]
        payload = ''.join(row + '\t\n' for row in rows)
        env = dict(os.environ, GPS_CORPUS_HASH_MB='128')
        elapsed = {'A': [], 'B': []}
        expected = None
        for variant in 'ABBAABBA':
            binary = args.original if variant == 'A' else args.borrowed
            started = time.monotonic()
            result = subprocess.run([binary, 'historydfpn17frontier', '100000'], input=payload,
                                    text=True, capture_output=True, check=True, timeout=300, env=env)
            elapsed[variant].append(time.monotonic() - started)
            output = (result.stdout, re.sub(r' cert-borrowed-probes=\d+', '', result.stderr))
            if expected is None:
                expected = output
            elif output != expected:
                raise RuntimeError('timing runs changed results or statistics')
        for variant in ('A', 'B'):
            print(f'{variant} seconds: ' + ' '.join(f'{value:.3f}' for value in elapsed[variant]), flush=True)
    data = Path(__file__).with_name('data')
    for name in ('gps_seventeen_history.tsv', 'gps_seventeen_problem_history_alt.tsv'):
        row = (data / name).read_text().strip()
        print(f'{name}: identical search, {compare(args.original, args.borrowed, [row], 2000000)} borrowed probes', flush=True)


if __name__ == '__main__':
    main()
