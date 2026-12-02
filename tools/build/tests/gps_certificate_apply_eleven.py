"""Independently check a move discovered by experimental certificate reuse."""

import argparse
from pathlib import Path
import re
import subprocess

from gps_history_dfpn_compare import check_witness
from gps_shortest_five_verify import legal_move
from gps_verify_history_mate import HistoryVerifier, UNKNOWN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experimental', help='corpus executable with one-ply certificate reuse enabled')
    args = parser.parse_args()
    position = (Path(__file__).with_name('data') / 'gps_certificate_apply_11.sfen').read_text().strip()
    output = subprocess.run([args.experimental, 'historydfpn17certificate', '100000'],
                            input=position + '\t\n', text=True, capture_output=True, check=True, timeout=120)
    fields = output.stdout.strip().split('\t')
    applied = re.search(r'\bcert-applied=(\d+)', output.stderr)
    if (len(fields) != 5 or fields[2] != '1' or int(fields[1]) > 100000
            or 'status=mate ' not in output.stderr or 'certificate-export=complete' not in output.stderr
            or 'certificate-verify=verified' not in output.stderr or 'certificate-bound=17' not in output.stderr
            or not applied or int(applied[1]) == 0):
        raise RuntimeError(f'experimental proof missing: {output.stdout} {output.stderr}')
    witness = fields[3].split()
    if not check_witness(position, witness, 17) or witness[0] != '2c3b+':
        raise RuntimeError(f'unexpected witness: {witness}')
    verifier = HistoryVerifier(position, [], 1000000, prune_longer_attacks=True)
    move = legal_move(verifier.board, witness[0])
    if move is None:
        raise RuntimeError('initial move is illegal')
    verifier.push(move)
    result = verifier.search(10)
    if result is UNKNOWN or result != 10:
        raise RuntimeError(f'initial move not independently verified: {result}, nodes={verifier.nodes}')
    print(f'initial move forces mate within 11 plies: {verifier.nodes} independent nodes', flush=True)


if __name__ == '__main__':
    main()
