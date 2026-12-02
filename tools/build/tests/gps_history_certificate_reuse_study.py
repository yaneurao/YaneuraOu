"""Observe history-validated certificate hits without changing search decisions."""

import argparse
from pathlib import Path
import re
import subprocess


PATTERN = (r' cert-probes=(\d+) cert-hits=(\d+) cert-different-history=(\d+) cert-applied=(\d+) cert-applied-three=(\d+) cert-confirmed=(\d+) cert-contradicted=(\d+)'
           r' cert-rejected=(\d+) cert-limited=(\d+)'
           r' cert-stored=(\d+) cert-store-failed=(\d+) cert-probe-nodes=(\d+) cert-store-nodes=(\d+)'
           r' cert-hit-1=(\d+) cert-hit-3=(\d+) cert-hit-5=(\d+) cert-hit-long=(\d+) cert-partial-guard=(\d+)'
           r' cert-three-tree-limit=(\d+) cert-three-arena-limit=(\d+)')


def compare(instrumented, reference, rows, nodes):
    data = ''.join(row + '\n' for row in rows)
    result = []
    for binary in (reference, instrumented):
        result.append(subprocess.run([binary, 'historydfpn17frontier', str(nodes)], input=data,
                                     text=True, capture_output=True, check=True, timeout=300))
    plain, study = result
    stats = [tuple(map(int, groups)) for groups in re.findall(PATTERN, study.stderr)]
    if (plain.stdout != study.stdout or plain.stderr != re.sub(PATTERN, '', study.stderr)
            or len(stats) != len(rows)):
        raise RuntimeError('study changed search results, node counts or status')
    for probes, hits, different, applied, applied_three, confirmed, contradicted, rejected, limited, stored, failed, probe_nodes, store_nodes, hit1, hit3, hit5, hitlong, guard, tree_limit, arena_limit in stats:
        if (different > hits or applied_three > applied or applied + confirmed + contradicted > hits or contradicted
                or hits + rejected + limited > probes or stored > 1024 or hit1 + hit3 + hit5 + hitlong != hits):
            raise RuntimeError('invalid study statistics')
    return tuple(sum(row[i] for row in stats) for i in range(20))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instrumented', help='corpus executable built with GPS_DFPN_CERTIFICATE_STUDY')
    parser.add_argument('reference', help='corpus executable without instrumentation')
    parser.add_argument('corpus', type=Path)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--nodes', type=int, default=100000)
    args = parser.parse_args()
    if min(args.count, args.nodes) < 1:
        parser.error('limits must be positive')
    def report(name, rows):
        x = compare(args.instrumented, args.reference, rows, args.nodes)
        print(f'{name}: probes={x[0]} hits={x[1]} different-history={x[2]} applied={x[3]} applied-three={x[4]} confirmed={x[5]} '
              f'pending={x[1] - x[3] - x[5] - x[6]} rejected={x[7]} limited={x[8]} '
              f'stored={x[9]} store-failed={x[10]} probe-nodes={x[11]} store-nodes={x[12]} '
              f'bound-1={x[13]} bound-3={x[14]} bound-5={x[15]} bound-long={x[16]} partial-guard={x[17]} '
              f'three-tree-limit={x[18]} three-arena-limit={x[19]}', flush=True)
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


if __name__ == '__main__':
    main()
