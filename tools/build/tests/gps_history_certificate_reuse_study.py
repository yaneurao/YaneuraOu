"""Observe history-validated certificate hits without changing search decisions."""

import argparse
from pathlib import Path
import re
import subprocess


PATTERN = (r' cert-probes=(\d+) cert-hits=(\d+) cert-different-history=(\d+) cert-applied=(\d+) cert-applied-three=(\d+) cert-applied-five=(\d+) cert-confirmed=(\d+) cert-contradicted=(\d+)'
           r' cert-rejected=(\d+) cert-limited=(\d+)'
           r' cert-stored=(\d+) cert-store-failed=(\d+) cert-probe-nodes=(\d+) cert-store-nodes=(\d+)'
           r' cert-hit-1=(\d+) cert-hit-3=(\d+) cert-hit-5=(\d+) cert-hit-long=(\d+) cert-partial-guard=(\d+)'
           r' cert-three-tree-limit=(\d+) cert-three-arena-limit=(\d+) cert-five-tree-limit=(\d+) cert-five-arena-limit=(\d+) cert-five-guard=(\d+)')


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
    for probes, hits, different, applied, applied_three, applied_five, confirmed, contradicted, rejected, limited, stored, failed, probe_nodes, store_nodes, hit1, hit3, hit5, hitlong, guard, tree_limit, arena_limit, five_tree, five_arena, five_guard in stats:
        if (five_guard > guard or different > hits or applied_three + applied_five > applied or applied + confirmed + contradicted > hits or contradicted
                or hits + rejected + limited > probes or stored > 1024 or hit1 + hit3 + hit5 + hitlong != hits):
            raise RuntimeError('invalid study statistics')
    return tuple(sum(row[i] for row in stats) for i in range(24))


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
        print(f'{name}: probes={x[0]} hits={x[1]} different-history={x[2]} applied={x[3]} applied-three={x[4]} applied-five={x[5]} confirmed={x[6]} '
              f'pending={x[1] - x[3] - x[6] - x[7]} rejected={x[8]} limited={x[9]} '
              f'stored={x[10]} store-failed={x[11]} probe-nodes={x[12]} store-nodes={x[13]} '
              f'bound-1={x[14]} bound-3={x[15]} bound-5={x[16]} bound-long={x[17]} partial-guard={x[18]} '
              f'three-tree-limit={x[19]} three-arena-limit={x[20]} five-tree-limit={x[21]} five-arena-limit={x[22]} five-guard={x[23]}', flush=True)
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
