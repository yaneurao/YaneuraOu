"""Verify a five-ply reuse guard and optimal play with game history."""

import argparse
import os
from pathlib import Path
import re
import subprocess

from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experimental', help='corpus executable with five-ply certificate reuse enabled')
    args = parser.parse_args()
    row = (Path(__file__).with_name('data') / 'gps_seventeen_problem_history_alt.tsv').read_text().strip()
    sfen, history = row.split('\t')
    env = dict(os.environ, GPS_CORPUS_HASH_MB='128')

    def run(limit):
        return subprocess.run([args.experimental, 'historydfpn17frontier', str(limit)],
                              input=row + '\n', text=True, capture_output=True,
                              check=True, timeout=180, env=env)

    limited = run(1)
    if limited.stdout.strip().split('\t')[3:] != ['none', 'none'] or 'status=node-limit' not in limited.stderr:
        raise RuntimeError(f'node limit returned a proof: {limited.stdout} {limited.stderr}')
    result = run(10000000)
    fields = result.stdout.strip().split('\t')
    reused = re.search(r'\bcert-applied-five=(\d+)', result.stderr)
    guard = re.search(r'\bcert-five-guard=(\d+)', result.stderr)
    if (len(fields) != 5 or fields[2] != '1' or int(fields[1]) > 10000000
            or 'status=mate ' not in result.stderr or 'optimal=1' not in result.stderr
            or not reused or int(reused[1]) == 0 or not guard or int(guard[1]) == 0):
        raise RuntimeError(f'five-ply guard not exercised: {result.stdout} {result.stderr}')
    line = fields[4].split()
    verifier = HistoryVerifier(sfen, history.split(), 10000000, prune_longer_attacks=True)
    if len(line) != 17 or verifier.verify(line) != 'exact':
        raise RuntimeError(f'result is not an independently verified 17-ply optimal line: {verifier.nodes}')
    print(f'five-ply reuse and optimality guard: {reused[1]} reuses, {guard[1]} guards, '
          f'{verifier.nodes} independent nodes', flush=True)


if __name__ == '__main__':
    main()
