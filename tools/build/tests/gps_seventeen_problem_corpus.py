"""Check 17-ply frontier df-pn on fresh SFENs from the sampled problem set."""

import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess

from gps_history_dfpn_compare import check_witness
from gps_shortest_five_verify import legal_move
from gps_verify_history_mate import HistoryVerifier, UNKNOWN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference')
    parser.add_argument('corpus', type=Path)
    parser.add_argument('--count', type=int, default=50)
    parser.add_argument('--nodes', type=int, default=100000)
    parser.add_argument('--verify-nodes', type=int, default=1000000)
    args = parser.parse_args()
    if min(args.count, args.nodes, args.verify_nodes) < 1:
        parser.error('limits must be positive')
    for plies in (7, 9, 11):
        positions = (args.corpus / f'mate{plies}.sfen').read_text().splitlines()[:args.count]
        if len(positions) != args.count:
            raise ValueError(f'mate{plies}: insufficient positions')
        result = subprocess.run([args.reference, 'historydfpn17frontier', str(args.nodes)],
                                input=''.join(p + '\t\n' for p in positions), text=True,
                                capture_output=True, check=True, timeout=300)
        rows, logs = result.stdout.splitlines(), result.stderr.splitlines()
        if len(rows) != len(positions) or len(logs) != len(positions):
            raise RuntimeError(f'mate{plies}: unexpected result count')
        outcomes, checks = Counter(), Counter()
        for index, (position, row, log) in enumerate(zip(positions, rows, logs)):
            fields = row.split('\t')
            status = re.match(r'line=(\d+) status=([\w-]+).*?optimal=(\d+)', log)
            if (len(fields) != 5 or fields[0] != str(index) or fields[2] != '1'
                    or int(fields[1]) > args.nodes or not status or int(status[1]) != index + 1):
                raise RuntimeError(f'mate{plies} line {index + 1}: malformed result: {row} {log}')
            state, optimal = status[2], status[3] == '1'
            outcomes[state] += 1
            witness, line = fields[3].split(), fields[4].split()
            if state != 'mate':
                if witness != ['none'] or line != ['none'] or optimal:
                    raise RuntimeError(f'mate{plies} line {index + 1}: unresolved search returned proof')
                if state == 'refuted-within-depth':
                    raise RuntimeError(f'mate{plies} line {index + 1}: refuted a problem-set position')
                continue
            if not check_witness(position, witness, 17):
                raise RuntimeError(f'mate{plies} line {index + 1}: invalid witness')
            if not optimal:
                if line != ['none']:
                    raise RuntimeError(f'mate{plies} line {index + 1}: uncertified optimal line')
                checks['witness-only'] += 1
                verifier = HistoryVerifier(position, [], min(args.verify_nodes, 100000),
                                           prune_longer_attacks=True)
                verifier.push(legal_move(verifier.board, witness[0]))
                # A displayed witness may use a non-optimal defense, so allow
                # progressively longer defenses before declaring it invalid.
                forced = None
                for depth in range(plies - 1, 17, 2):
                    forced = verifier.search(depth)
                    if forced is not None:
                        break
                if forced is None:
                    raise RuntimeError(f'mate{plies} line {index + 1}: witness move does not force mate')
                checks['witness-unresolved' if forced is UNKNOWN else 'witness-proven'] += 1
                continue
            verifier = HistoryVerifier(position, [], args.verify_nodes, prune_longer_attacks=True)
            verdict = verifier.verify(line)
            if verdict not in ('exact', 'unresolved'):
                raise RuntimeError(f'mate{plies} line {index + 1}: optimal line {verdict}')
            checks[verdict] += 1
        print(f'mate{plies}: search={dict(sorted(outcomes.items()))} '
              f'optimal_verification={dict(sorted(checks.items()))}', flush=True)


if __name__ == '__main__':
    main()
