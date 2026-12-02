"""Compare the one-ply certificate reuse experiment with the unmodified search."""

import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess

from gps_history_dfpn_compare import check_witness
from gps_verify_history_mate import HistoryVerifier


def compare(experimental, reference, rows, limit):
    data = ''.join(row + '\n' for row in rows)
    outputs = []
    for binary in (reference, experimental):
        run = subprocess.run([binary, 'historydfpn17frontier', str(limit)], input=data,
                             text=True, capture_output=True, check=True, timeout=300)
        if len(run.stdout.splitlines()) != len(rows) or len(run.stderr.splitlines()) != len(rows):
            raise RuntimeError('unexpected output count')
        outputs.append(run)
    plain, reuse = outputs
    counts = [Counter(), Counter()]
    optimal = [0, 0]
    applied = 0
    for index, (row, before, after, oldlog, newlog) in enumerate(zip(
            rows, plain.stdout.splitlines(), reuse.stdout.splitlines(), plain.stderr.splitlines(), reuse.stderr.splitlines())):
        fields = [before.split('\t'), after.split('\t')]
        statuses = [re.search(r'\bstatus=([\w-]+)', log) for log in (oldlog, newlog)]
        if any(not status for status in statuses):
            raise RuntimeError(f'line {index + 1}: missing status')
        states = [status[1] for status in statuses]
        for group in range(2):
            if (len(fields[group]) != 5 or fields[group][0] != str(index) or fields[group][2] != '1'
                    or int(fields[group][1]) > limit):
                raise RuntimeError(f'line {index + 1}: invalid result')
            counts[group][states[group]] += 1
            optimal[group] += 'optimal=1' in (oldlog, newlog)[group]
        if set(states) == {'mate', 'refuted-within-depth'}:
            raise RuntimeError(f'line {index + 1}: contradictory search outcomes')
        match = re.search(r'\bcert-hits=(\d+).*?\bcert-applied=(\d+)', newlog)
        if not match or int(match[2]) > int(match[1]):
            raise RuntimeError(f'line {index + 1}: invalid reuse statistics')
        applied += int(match[2])
        if states[1] == 'mate':
            sfen, history = row.split('\t')
            root = HistoryVerifier(sfen, history.split(), 1).board.sfen()
            if not check_witness(root, fields[1][3].split(), 17):
                raise RuntimeError(f'line {index + 1}: illegal or nonmating witness')
    return counts, optimal, applied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experimental')
    parser.add_argument('reference')
    parser.add_argument('corpus', type=Path)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--nodes', type=int, default=100000)
    parser.add_argument('--require-applied', action='store_true', help='require at least one actual reuse')
    args = parser.parse_args()
    if min(args.count, args.nodes) < 1:
        parser.error('limits must be positive')
    total_applied = 0
    def report(name, rows):
        nonlocal total_applied
        counts, optimal, applied = compare(args.experimental, args.reference, rows, args.nodes)
        total_applied += applied
        print(f'{name}: baseline={dict(sorted(counts[0].items()))} reuse={dict(sorted(counts[1].items()))} '
              f'optimal={optimal[0]}/{optimal[1]} applied={applied}', flush=True)
    for depth in (7, 9, 11):
        positions = (args.corpus / f'mate{depth}.sfen').read_text().splitlines()[:args.count]
        if len(positions) != args.count:
            raise ValueError(f'mate{depth}: insufficient positions')
        report(f'mate{depth}', [position + '\t' for position in positions])
    fixtures = Path(__file__).with_name('data')
    for name in ('gps_seventeen_history.tsv', 'gps_seventeen_problem_history.tsv',
                 'gps_seventeen_problem_history_alt.tsv', 'gps_history_sensitive_sfen.tsv'):
        rows = ['\t'.join(row.split('\t')[:2]) for row in (fixtures / name).read_text().splitlines()]
        report(name, rows)
    if args.require_applied and not total_applied:
        raise RuntimeError('no certificate was actually reused')


if __name__ == '__main__':
    main()
