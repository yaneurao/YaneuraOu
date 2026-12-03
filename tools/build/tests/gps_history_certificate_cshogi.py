"""Verify df-pn mate certificates against legal move and repetition history."""

import argparse
import os
from pathlib import Path
import subprocess

from gps_verify_certificate_cshogi import verify_certificate


def read_certificate(corpus, row):
    result = subprocess.run([corpus, 'historydfpn19certificateexport', '2000000'],
                            input=row + '\n', text=True, capture_output=True, check=True,
                            timeout=120, env=dict(os.environ, GPS_CORPUS_HASH_MB='128'))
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


if __name__ == '__main__':
    main()
