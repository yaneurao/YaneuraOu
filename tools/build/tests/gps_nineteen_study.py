"""Check the 19-ply experiment without mistaking a proof for optimal play."""

import argparse
import os
from pathlib import Path
import re
import subprocess

from gps_history_dfpn_compare import check_witness
from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experimental', help='corpus executable built with GPS_DFPN_NINETEEN_STUDY')
    args = parser.parse_args()
    row = (Path(__file__).with_name('data') / 'gps_seventeen_problem_history_alt.tsv').read_text().strip()
    sfen, history = row.split('\t')
    env = dict(os.environ, GPS_CORPUS_HASH_MB='128')

    def run(mode, limit):
        result = subprocess.run([args.experimental, mode, str(limit)], input=row + '\n',
                                text=True, capture_output=True, check=True, timeout=180, env=env)
        fields = result.stdout.strip().split('\t')
        if len(fields) != 5 or fields[2] != '1' or int(fields[1]) > limit:
            raise RuntimeError(f'{mode}: invalid result: {result.stdout} {result.stderr}')
        return fields, result.stderr

    limited, log = run('historydfpn19frontier', 1)
    if limited[3:] != ['none', 'none'] or 'status=node-limit' not in log:
        raise RuntimeError('node limit returned a proof')
    proof, log = run('historydfpn19certificate', 10000000)
    match = re.search(r'certificate-bound=(\d+)', log)
    if ('status=mate ' not in log or 'optimal=0' not in log or proof[4] != 'none'
            or 'certificate-export=complete' not in log or 'certificate-verify=verified' not in log
            or not match or int(match[1]) > 19):
        raise RuntimeError(f'19-ply certificate or optimality: {proof} {log}')
    witness = proof[3].split()
    root = HistoryVerifier(sfen, history.split(), 1).board.sfen()
    if len(witness) != 19 or not check_witness(root, witness, 19):
        raise RuntimeError('19-ply witness is incomplete or illegal')
    optimal, log = run('historydfpn17frontier', 10000000)
    line = optimal[4].split()
    if 'status=mate ' not in log or 'optimal=1' not in log or len(line) != 17:
        raise RuntimeError(f'17-ply proof not complete: {optimal} {log}')
    verifier = HistoryVerifier(sfen, history.split(), 10000000, prune_longer_attacks=True)
    if verifier.verify(line) != 'exact':
        raise RuntimeError(f'17-ply line not independently verified: {verifier.nodes} nodes')
    print(f'19-ply proof certificate verified; 17-ply optimal line independently verified '
          f'({verifier.nodes} nodes); 19-ply witness is not an optimal line', flush=True)


if __name__ == '__main__':
    main()
