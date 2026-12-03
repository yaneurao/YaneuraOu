"""Independently verify proof trees produced with experimental certificate reuse."""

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
    lines = result.stdout.splitlines()
    log = result.stderr
    match = re.search(r'\bstatus=([\w-]+)', log)
    if not lines or not match:
        raise RuntimeError(f'malformed result: {log}')
    fields = lines[0].split('\t')
    if len(fields) != 5 or fields[2] != '1' or int(fields[1]) > limit:
        raise RuntimeError(f'malformed output: {lines[0]}')
    state = match[1]
    if state != 'mate':
        if fields[3:] != ['none', 'none'] or len(lines) != 1:
            raise RuntimeError('unresolved search returned a certificate')
        return state, None, log
    if 'certificate-export=complete' not in log or 'certificate-verify=verified' not in log:
        raise RuntimeError(f'proof tree unavailable: {log}')
    tree = []
    for line in lines[1:]:
        cells = line.split('\t')
        if len(cells) < 3 or cells[0] != 'certificate' or int(cells[1]) != len(tree):
            raise RuntimeError('malformed certificate node')
        tree.append((cells[2], [int(child) for child in cells[3:]]))
    count, bound = verify_certificate(sfen, tree, 19, history=history)
    if not tree[0][1] or tree[tree[0][1][0]][0] != fields[3].split()[0]:
        raise RuntimeError('certificate and witness have different first moves')
    return state, (count, bound), log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('normal')
    parser.add_argument('reuse', help='build with one-, three- and five-ply reuse enabled')
    parser.add_argument('corpus', type=Path)
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--nodes', type=int, default=100000)
    args = parser.parse_args()
    if min(args.count, args.nodes) < 1:
        parser.error('count and nodes must be positive')
    fixtures = Path(__file__).with_name('data')
    cases = []
    for plies in (7, 9, 11):
        positions = (args.corpus / f'mate{plies}.sfen').read_text().splitlines()[:args.count]
        if len(positions) != args.count:
            raise ValueError('insufficient positions')
        cases.extend((f'mate{plies}:{i}', sfen, []) for i, sfen in enumerate(positions, 1))
    for name in ('gps_seventeen_history.tsv', 'gps_seventeen_problem_history_alt.tsv'):
        sfen, moves = (fixtures / name).read_text().strip().split('\t')
        cases.append((name, sfen, moves.split()))
    totals = Counter()
    for name, sfen, history in cases:
        normal, normal_proof, _ = run(args.normal, sfen, history, args.nodes)
        reuse, proof, log = run(args.reuse, sfen, history, args.nodes)
        if {normal, reuse} == {'mate', 'refuted-within-depth'}:
            raise RuntimeError(f'{name}: contradictory results')
        match = re.search(r'\bcert-applied-five=(\d+)', log)
        if not match:
            raise RuntimeError('experimental reuse statistics missing')
        applied = int(match[1])
        history_stats = re.search(r'\bcert-history-positions=(\d+) cert-history-position-bytes=(\d+)', log)
        if not history_stats:
            raise RuntimeError('certificate history memory statistics missing')
        copies = re.search(r'\bcert-copied=(\d+)', log)
        one_hits = re.search(r'\bcert-hit-1=(\d+)', log)
        if not copies or not one_hits:
            raise RuntimeError('certificate copy statistics missing')
        totals['copied-certificates'] += int(copies[1])
        totals['one-ply-hits'] += int(one_hits[1])
        positions, item_size = map(int, history_stats.groups())
        totals['history-positions-max'] = max(totals['history-positions-max'], positions)
        totals['history-payload-bytes-max'] = max(totals['history-payload-bytes-max'], positions * item_size)
        if normal != reuse:
            print(f'{name}: normal={normal} reuse={reuse} five-reuses={applied} '
                  f'normal-proof={normal_proof} reuse-proof={proof}', flush=True)
        totals['five-reuses'] += applied
        totals['cases-with-five-reuse'] += applied > 0
        totals['normal-' + normal] += 1
        totals['reuse-' + reuse] += 1
        if normal_proof:
            totals['normal-verified'] += 1
        if proof:
            totals['reuse-verified'] += 1
            totals['reuse-proof-nodes'] += proof[0]
    if not totals['five-reuses']:
        raise RuntimeError('no five-ply reuse was exercised')
    print(' '.join(f'{key}={value}' for key, value in sorted(totals.items())), flush=True)


if __name__ == '__main__':
    main()
