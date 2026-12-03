"""Compare reuse with and without the diagnostic saved-history copies."""

import argparse
from collections import Counter
import os
from pathlib import Path
import re
import subprocess

from gps_verify_certificate_cshogi import verify_certificate


def run(binary, sfen, history, limit):
    result = subprocess.run([binary, 'historydfpn19certificateexport', str(limit)],
                            input=sfen + '\t' + ' '.join(history) + '\n', text=True,
                            capture_output=True, check=True, timeout=120,
                            env=dict(os.environ, GPS_CORPUS_HASH_MB='128'))
    stats = re.search(r'cert-history-positions=(\d+) cert-history-position-bytes=(\d+) cert-history-tracked=(\d+)', result.stderr)
    if not stats:
        raise RuntimeError('missing history accounting')
    fields = result.stdout.splitlines()
    if not fields or len(fields[0].split('\t')) != 5:
        raise RuntimeError('malformed result')
    tree = []
    for line in fields[1:]:
        cells = line.split('\t')
        if len(cells) < 3 or cells[0] != 'certificate' or int(cells[1]) != len(tree):
            raise RuntimeError('malformed certificate')
        tree.append((cells[2], [int(child) for child in cells[3:]]))
    state = re.search(r'\bstatus=([\w-]+)', result.stderr)
    if not state:
        raise RuntimeError('missing search status')
    if state[1] == 'mate':
        if 'certificate-export=complete' not in result.stderr or 'certificate-verify=verified' not in result.stderr:
            raise RuntimeError('missing complete proof')
        verify_certificate(sfen, tree, 19, history=history)
    elif tree or fields[0].split('\t')[3:] != ['none', 'none']:
        raise RuntimeError('unresolved search returned a proof')
    # These fields are diagnostic only; all other status and statistics must match.
    log = re.sub(r'cert-different-history=\d+', 'cert-different-history=omitted', result.stderr)
    log = re.sub(r'cert-history-positions=\d+ cert-history-position-bytes=\d+ cert-history-tracked=\d+',
                 'cert-history=omitted', log)
    return result.stdout, log, tuple(map(int, stats.groups())), state[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tracked')
    parser.add_argument('compact')
    parser.add_argument('corpus', type=Path)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--nodes', type=int, default=100000)
    args = parser.parse_args()
    if min(args.count, args.nodes) < 1:
        parser.error('count and nodes must be positive')
    cases = []
    for depth in (7, 9, 11):
        positions = (args.corpus / f'mate{depth}.sfen').read_text().splitlines()[:args.count]
        if len(positions) != args.count:
            raise ValueError('insufficient positions')
        cases.extend((position, []) for position in positions)
    data = Path(__file__).with_name('data')
    for name in ('gps_seventeen_history.tsv', 'gps_seventeen_problem_history_alt.tsv'):
        sfen, moves = (data / name).read_text().strip().split('\t')
        cases.append((sfen, moves.split()))
    counts = Counter()
    for sfen, history in cases:
        before = run(args.tracked, sfen, history, args.nodes)
        after = run(args.compact, sfen, history, args.nodes)
        if before[:2] != after[:2] or before[2][2] != 1 or after[2][0] != 0 or after[2][2] != 0:
            raise RuntimeError('compact mode changed search or diagnostic accounting')
        counts[after[3]] += 1
        counts['tracked-history-max'] = max(counts['tracked-history-max'], before[2][0])
        counts['tracked-payload-max'] = max(counts['tracked-payload-max'], before[2][0] * before[2][1])
    print(' '.join(f'{key}={value}' for key, value in sorted(counts.items())))


if __name__ == '__main__':
    main()
