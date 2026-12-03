"""Verify df-pn mate certificates against legal move and repetition history."""

import argparse
import os
from pathlib import Path
import subprocess

from gps_verify_certificate_cshogi import verify_certificate


def read_certificate(corpus, row, *, mode='historydfpn19certificateexport', nodes=2000000, env_extra=None):
    env = dict(os.environ, GPS_CORPUS_HASH_MB='128')
    if env_extra:
        env.update(env_extra)
    result = subprocess.run([corpus, mode, str(nodes)],
                            input=row + '\n', text=True, capture_output=True, check=True,
                            timeout=120, env=env)
    if 'certificate-export=complete' not in result.stderr or 'certificate-verify=verified' not in result.stderr:
        raise RuntimeError(f'no complete certificate: {result.stderr}')
    lines = result.stdout.splitlines()
    if not lines or len(lines[0].split('\t')) != 5:
        raise RuntimeError('malformed result')
    tree = []
    for line in lines[1:]:
        fields = line.split('\t')
        if len(fields) < 3 or fields[0] != 'certificate' or int(fields[1]) != len(tree):
            raise RuntimeError('malformed certificate node')
        tree.append((fields[2], [int(child) for child in fields[3:]]))
    return tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', help='GPS_ENGINE_INTERFACE_CORPUS executable')
    parser.add_argument('--long-holdout', action='store_true', help='also check two additional history fixtures')
    args = parser.parse_args()
    data = Path(__file__).with_name('data')
    for name in ('gps_seventeen_history.tsv', 'gps_seventeen_problem_history_alt.tsv'):
        row = (data / name).read_text().strip()
        sfen, history = row.split('\t')
        tree = read_certificate(args.corpus, row)
        count, depth = verify_certificate(sfen, tree, 19, history=history.split())
        print(f'{name}: verified {count} nodes, mate bound {depth}, history {len(history.split())}', flush=True)
        try:
            verify_certificate(sfen, tree, 19, history=history.split()[1:])
        except ValueError:
            pass
        else:
            raise RuntimeError('certificate accepted with illegal history')

    # The first indicated move checks and produces a fourth occurrence when
    # the supplied history is retained; an isolated SFEN cannot reveal this.
    sfen, history, line = (data / 'gps_history_sensitive_sfen.tsv').read_text().splitlines()[0].split('\t')
    cycle = [('root', [1]), (line.split()[0], [])]
    try:
        verify_certificate(sfen, cycle, 19, history=history.split())
    except ValueError as exc:
        if 'history repeats' not in str(exc):
            raise RuntimeError(f'repetition was not detected: {exc}') from exc
    else:
        raise RuntimeError('repeating certificate was accepted')
    print('history-dependent fourth occurrence rejected', flush=True)
    if args.long_holdout:
        rows = (data / 'gps_iterative_long_holdout.tsv').read_text().splitlines()[:2]
        for index, row in enumerate(rows, 1):
            sfen, history = row.split('\t')
            tree = read_certificate(args.corpus, row, mode='historydfpn21certificate', nodes=10000000,
                                    env_extra={'GPS_CORPUS_HISTORY_TREE_BYTES': str(128 * 1024 * 1024),
                                               'GPS_CORPUS_HISTORY_TREE_NODES': '2000000'})
            count, depth = verify_certificate(sfen, tree, 21, history=history.split())
            print(f'long holdout {index}: verified {count} certificate nodes, mate bound {depth}', flush=True)


if __name__ == '__main__':
    main()
