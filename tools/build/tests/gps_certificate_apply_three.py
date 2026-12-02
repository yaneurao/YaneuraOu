"""Verify optimal play after reusing a three-ply certificate."""

import argparse
from pathlib import Path
import re
import subprocess

from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experimental', help='corpus executable with three-ply certificate reuse enabled')
    args = parser.parse_args()
    position = (Path(__file__).with_name('data') / 'gps_certificate_apply_three_11.sfen').read_text().strip()

    def run(limit):
        return subprocess.run([args.experimental, 'historydfpn17frontier', str(limit)],
                              input=position + '\t\n', text=True, capture_output=True,
                              check=True, timeout=120)

    limited = run(1)
    if limited.stdout.strip().split('\t')[3:] != ['none', 'none'] or 'status=node-limit' not in limited.stderr:
        raise RuntimeError(f'node limit returned a proof: {limited.stdout} {limited.stderr}')
    result = run(100000)
    fields = result.stdout.strip().split('\t')
    reused = re.search(r'\bcert-applied-three=(\d+)', result.stderr)
    guard = re.search(r'\bcert-partial-guard=(\d+)', result.stderr)
    if (len(fields) != 5 or fields[2] != '1' or int(fields[1]) > 100000
            or 'status=mate ' not in result.stderr or 'optimal=1' not in result.stderr
            or not reused or int(reused[1]) == 0 or not guard or int(guard[1]) == 0):
        raise RuntimeError(f'three-ply reuse or optimality guard not exercised: {result.stdout} {result.stderr}')
    line = fields[4].split()
    verifier = HistoryVerifier(position, [], 1000000, prune_longer_attacks=True)
    if len(line) != 11 or verifier.verify(line) != 'exact':
        raise RuntimeError('result is not an independently verified 11-ply optimal line')
    print(f'three-ply reuse and optimality guard: {reused[1]} reuses, {guard[1]} guards, '
          f'{verifier.nodes} independent nodes', flush=True)


if __name__ == '__main__':
    main()
