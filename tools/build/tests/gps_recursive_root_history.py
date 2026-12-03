#!/usr/bin/env python3
"""Verify recursive root proofs with replayed histories and conservative guards."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('engine', help='MATE_ENGINE_INSTANCE_SMOKE executable')
    args = parser.parse_args()
    data = Path(__file__).with_name('data')
    corpus = Path(__file__).with_name('gps_recursive_root_corpus.py')
    for name, count in (('gps_recursive_root_histories.tsv', 3), ('gps_recursive_root_long_history.tsv', 2)):
        subprocess.run([sys.executable, str(corpus), args.engine, str(data / name), '--count', str(count),
                        '--study-depth', '3'], check=True)
    sfen = 'k8/9/9/9/4R4/9/9/9/8K b P 1'
    cycle = '1i1h 9a9b 1h1i 9b9a'
    rows = [sfen + '\t9a9b', sfen + '\t0000', sfen + '\t' + ' '.join([cycle] * 3)]
    result = subprocess.run([args.engine, '--gps-root-corpus', '3', '20000'],
                            input='\n'.join(rows) + '\n', text=True, capture_output=True, check=True)
    fields = [line.split('\t') for line in result.stdout.splitlines()]
    if (len(fields) != 3 or fields[0][0] != 'invalid' or fields[1][0] != 'invalid'
            or fields[2][:2] != ['unknown', '-']):
        raise RuntimeError(f'history guard mismatch: {result.stdout}')
    print('illegal and null-move histories rejected; fourth occurrence remains unknown')


if __name__ == '__main__':
    main()
