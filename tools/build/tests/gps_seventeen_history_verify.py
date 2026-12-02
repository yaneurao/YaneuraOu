"""Cross-check a 17-ply game-history mate and the independent verifier's pruning."""

import argparse
import os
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
    data = Path(__file__).with_name('data')
    # The first fixture extends a game history; the second starts at a
    # problem-set SFEN because any earlier history is unavailable.
    for name in ('gps_seventeen_history.tsv', 'gps_seventeen_problem_history.tsv',
                 'gps_seventeen_problem_history_alt.tsv'):
        row = (data / name).read_text(encoding='utf-8').strip()
        sfen, history = row.split('\t')
        for pruning in (False, True):
            limited = HistoryVerifier(sfen, history.split(), 1, prune_longer_attacks=pruning)
            if limited.verify(['P*5e'] * 17) != 'unresolved':
                raise RuntimeError(f'{name}: exhausted verifier must remain unresolved')
        outputs = []
        for mode in ('historybounded17full', 'historyguided17'):
            result = subprocess.run([args.reference, mode, '10000000'], input=row + '\n',
                                    text=True, capture_output=True, check=True, timeout=180)
            fields = result.stdout.strip().split('\t')
            if len(fields) != 4 or fields[2] != '1' or len(fields[3].split()) != 17:
                raise RuntimeError(f'{name} {mode}: incomplete: {result.stdout} {result.stderr}')
            outputs.append(fields[3])
            print(f'{name} {mode}: {fields[1]} nodes', flush=True)
        if outputs[0] != outputs[1]:
            raise RuntimeError(f'{name}: bounded and guided searches disagree')
        env = dict(os.environ, GPS_CORPUS_HASH_MB='128')
        dfpn = subprocess.run([args.reference, 'historydfpn17frontier', '10000000'],
                              input=row + '\n', text=True, capture_output=True,
                              check=True, timeout=180, env=env)
        fields = dfpn.stdout.strip().split('\t')
        if (len(fields) != 5 or fields[2] != '1' or len(fields[4].split()) != 17
                or 'status=mate' not in dfpn.stderr or 'optimal=1' not in dfpn.stderr):
            raise RuntimeError(f'{name}: df-pn incomplete: {dfpn.stdout} {dfpn.stderr}')
        if fields[4].split() != outputs[0].split():
            raise RuntimeError(f'{name}: df-pn and bounded searches disagree')
        print(f'{name} historydfpn17frontier: {fields[1]} nodes', flush=True)
        verifier = HistoryVerifier(sfen, history.split(), 10000000, prune_longer_attacks=True)
        verdict = verifier.verify(outputs[0].split())
        if verdict != 'exact':
            raise RuntimeError(f'{name}: independent verifier: {verdict}, {verifier.nodes} nodes')
        print(f'{name}: independently verified optimal line, {verifier.nodes} nodes', flush=True)



if __name__ == '__main__':
    main()
