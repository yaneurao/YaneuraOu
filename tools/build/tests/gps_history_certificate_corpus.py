"""Check exported history-dfpn certificates without changing the search results."""

import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess


def compare(binary, rows, nodes, depth=17):
    data = ''.join(row + '\n' for row in rows)
    results = []
    for mode in (f'historydfpn{depth}frontier', f'historydfpn{depth}certificate'):
        results.append(subprocess.run([binary, mode, str(nodes)], input=data, text=True,
                                      capture_output=True, check=True, timeout=300))
    plain, certificate = results
    if plain.stdout != certificate.stdout:
        raise RuntimeError('certificate extraction changed search output or node counts')
    base, logs = plain.stderr.splitlines(), certificate.stderr.splitlines()
    if len(base) != len(rows) or len(logs) != len(rows):
        raise RuntimeError('unexpected result count')
    counts, largest = Counter(), 0
    for original, observed in zip(base, logs):
        match = re.fullmatch(r'(.*) certificate-export=([\w-]+) certificate-verify=([\w-]+) '
                             r'certificate-nodes=(\d+) certificate-bound=(-?\d+)', observed)
        if not match or original != match[1]:
            raise RuntimeError(f'certificate extraction changed status: {observed}')
        export, verification, visited_text, bound_text = match.groups()[1:]
        visited, bound = int(visited_text), int(bound_text)
        status_match = re.search(r'\bstatus=([\w-]+)', original)
        if not status_match:
            raise RuntimeError(f'missing search status: {original}')
        status = status_match[1]
        if status == 'mate':
            if export != 'complete' or verification != 'verified' or not visited or not 1 <= bound <= depth or bound % 2 != 1:
                raise RuntimeError(f'proved mate certificate was not verified: {observed}')
            counts['verified'] += 1
            largest = max(largest, visited)
        else:
            if export != 'unavailable' or verification != 'not-attempted' or visited or bound != -1:
                raise RuntimeError(f'unresolved search exported a certificate: {observed}')
            counts[status] += 1
    return counts, largest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary')
    parser.add_argument('corpus', type=Path)
    parser.add_argument('--depth', type=int, choices=(17, 19), default=17)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--nodes', type=int, default=100000)
    args = parser.parse_args()
    if min(args.count, args.nodes) < 1:
        parser.error('limits must be positive')
    for plies in (7, 9, 11):
        positions = (args.corpus / f'mate{plies}.sfen').read_text().splitlines()[:args.count]
        if len(positions) != args.count:
            raise ValueError(f'mate{plies}: insufficient positions')
        counts, largest = compare(args.binary, [position + '\t' for position in positions], args.nodes, args.depth)
        print(f'mate{plies}: {dict(sorted(counts.items()))}, largest certificate={largest}', flush=True)
    data = Path(__file__).with_name('data')
    for name in ('gps_seventeen_history.tsv', 'gps_seventeen_problem_history.tsv',
                 'gps_seventeen_problem_history_alt.tsv', 'gps_history_sensitive_sfen.tsv'):
        rows = ['\t'.join(line.split('\t')[:2]) for line in (data / name).read_text().splitlines()]
        counts, largest = compare(args.binary, rows, args.nodes, args.depth)
        print(f'{name}: {dict(sorted(counts.items()))}, largest certificate={largest}', flush=True)


if __name__ == '__main__':
    main()
