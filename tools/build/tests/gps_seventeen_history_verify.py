"""Cross-check a 17-ply game-history mate and the independent verifier's pruning."""

import argparse
from pathlib import Path
import subprocess

from gps_verify_history_mate import HistoryVerifier


def check_pruning():
    data = Path(__file__).with_name('data') / 'gps_history_sensitive_sfen.tsv'
    for row in data.read_text(encoding='utf-8').splitlines():
        sfen, moves, known = row.split('\t')
        history = moves.split()
        old = HistoryVerifier(sfen, history, 1000000)
        new = HistoryVerifier(sfen, history, 1000000, prune_longer_attacks=True)
        if old.search(7) is not None or new.search(7) is not None:
            raise RuntimeError('history-aware refutation mismatch')
        fresh = old.board.sfen()
        for pruning in (False, True):
            verifier = HistoryVerifier(fresh, [], 1000000, prune_longer_attacks=pruning)
            if verifier.verify(known.split()) != 'exact':
                raise RuntimeError('history-free mate verification mismatch')
    print('pruned and full verifier agree on five history-sensitive positions', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', help='GPS_ENGINE_INTERFACE_CORPUS executable')
    args = parser.parse_args()
    check_pruning()
    # Derived from the first 98 legal moves of gps_thirteen_history.tsv,
    # followed by four different legal moves from that position.
    fixture = Path(__file__).with_name('data') / 'gps_seventeen_history.tsv'
    row = fixture.read_text(encoding='utf-8').strip()
    sfen, history = row.split('\t')
    outputs = []
    for mode in ('historybounded17full', 'historyguided17'):
        result = subprocess.run([args.reference, mode, '10000000'], input=row + '\n',
                                text=True, capture_output=True, check=True, timeout=180)
        fields = result.stdout.strip().split('\t')
        if len(fields) != 4 or fields[2] != '1' or len(fields[3].split()) != 17:
            raise RuntimeError(f'{mode}: incomplete result: {result.stdout} {result.stderr}')
        outputs.append(fields[3])
        print(f'{mode}: {fields[1]} nodes', flush=True)
    if outputs[0] != outputs[1]:
        raise RuntimeError('bounded and guided searches disagree')
    verifier = HistoryVerifier(sfen, history.split(), 10000000, prune_longer_attacks=True)
    verdict = verifier.verify(outputs[0].split())
    if verdict != 'exact':
        raise RuntimeError(f'independent verifier: {verdict}, {verifier.nodes} nodes')
    print(f'independently verified optimal 17-ply line: {verifier.nodes} nodes', flush=True)


if __name__ == '__main__':
    main()
