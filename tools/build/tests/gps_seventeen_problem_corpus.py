"""Check 17- or 19-ply frontier df-pn on sampled problem positions."""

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
    parser.add_argument('--offset', type=int, default=0, help='skip this many sample positions')
    parser.add_argument('--lines', type=int, nargs='+', help='one-based source lines to check; requires one category')
    parser.add_argument('--nodes', type=int, default=100000)
    parser.add_argument('--depth', type=int, choices=(17, 19), default=17)
    parser.add_argument('--verbose', action='store_true', help='report each position as verification completes')
    parser.add_argument('--verify-nodes', type=int, default=1000000)
    parser.add_argument('--witness-verify-nodes', type=int,
                        help='independent node limit per first-move proof (default: min of --verify-nodes and 100000)')
    parser.add_argument('--plies', type=int, choices=(7, 9, 11), nargs='+', default=(7, 9, 11),
                        help='problem-set categories to verify')
    args = parser.parse_args()
    if args.witness_verify_nodes is None:
        args.witness_verify_nodes = min(args.verify_nodes, 100000)
    if args.offset < 0:
        parser.error('offset must be nonnegative')
    if args.lines and (len(args.plies) != 1 or args.offset or min(args.lines) < 1
                       or len(set(args.lines)) != len(args.lines)):
        parser.error('--lines requires one category, unique positive line numbers and no offset')
    if min(args.count, args.nodes, args.verify_nodes, args.witness_verify_nodes) < 1:
        parser.error('limits must be positive')
    for plies in args.plies:
        all_positions = (args.corpus / f'mate{plies}.sfen').read_text().splitlines()
        indexes = [line - 1 for line in args.lines] if args.lines else list(range(args.offset, args.offset + args.count))
        if not indexes or max(indexes) >= len(all_positions):
            raise ValueError(f'mate{plies}: insufficient positions')
        positions = [all_positions[index] for index in indexes]
        result = subprocess.run([args.reference, f'historydfpn{args.depth}frontier', str(args.nodes)],
                                input=''.join(p + '\t\n' for p in positions), text=True,
                                capture_output=True, check=True, timeout=300)
        rows, logs = result.stdout.splitlines(), result.stderr.splitlines()
        if len(rows) != len(positions) or len(logs) != len(positions):
            raise RuntimeError(f'mate{plies}: unexpected result count')
        outcomes, checks = Counter(), Counter()
        unresolved_witness, unresolved_optimal = [], []
        for index, (position, row, log) in enumerate(zip(positions, rows, logs)):
            source_line = indexes[index] + 1
            fields = row.split('\t')
            status = re.match(r'line=(\d+) status=([\w-]+).*?optimal=(\d+)', log)
            if (len(fields) != 5 or fields[0] != str(index) or fields[2] != '1'
                    or int(fields[1]) > args.nodes or not status or int(status[1]) != index + 1):
                raise RuntimeError(f'mate{plies} line {source_line}: malformed result: {row} {log}')
            state, optimal = status[2], status[3] == '1'
            outcomes[state] += 1
            witness, line = fields[3].split(), fields[4].split()
            if state != 'mate':
                if witness != ['none'] or line != ['none'] or optimal:
                    raise RuntimeError(f'mate{plies} line {source_line}: unresolved search returned proof')
                if state == 'refuted-within-depth':
                    raise RuntimeError(f'mate{plies} line {source_line}: refuted a problem-set position')
                if args.verbose:
                    print(f'mate{plies} line={source_line} search={state}', flush=True)
                continue
            if not check_witness(position, witness, args.depth):
                raise RuntimeError(f'mate{plies} line {source_line}: invalid witness')
            if not optimal:
                if line != ['none']:
                    raise RuntimeError(f'mate{plies} line {source_line}: uncertified optimal line')
                checks['witness-only'] += 1
                verifier = HistoryVerifier(position, [], args.witness_verify_nodes,
                                           prune_longer_attacks=True, any_mate=True)
                verifier.push(legal_move(verifier.board, witness[0]))
                # A displayed witness may use a non-optimal defense, so allow
                # progressively longer defenses before declaring it invalid.
                forced = None
                for depth in range(plies - 1, args.depth, 2):
                    forced = verifier.search(depth)
                    if forced is not None:
                        break
                if forced is None:
                    raise RuntimeError(f'mate{plies} line {source_line}: witness move does not force mate')
                checks['witness-unresolved' if forced is UNKNOWN else 'witness-proven'] += 1
                if forced is UNKNOWN:
                    unresolved_witness.append(source_line)
                if args.verbose:
                    print(f'mate{plies} line={source_line} first_move='
                          f'{"unresolved" if forced is UNKNOWN else "proven"} nodes={verifier.nodes}', flush=True)
                continue
            verifier = HistoryVerifier(position, [], args.verify_nodes, prune_longer_attacks=True)
            verdict = verifier.verify(line)
            if verdict not in ('exact', 'unresolved'):
                raise RuntimeError(f'mate{plies} line {source_line}: optimal line {verdict}')
            checks[verdict] += 1
            if verdict == 'unresolved':
                unresolved_optimal.append(source_line)
            if args.verbose:
                print(f'mate{plies} line={source_line} optimal={verdict} nodes={verifier.nodes}', flush=True)
        print(f'mate{plies}: search={dict(sorted(outcomes.items()))} '
              f'optimal_verification={dict(sorted(checks.items()))} '
              f'witness_unresolved_lines={unresolved_witness} optimal_unresolved_lines={unresolved_optimal}', flush=True)


if __name__ == '__main__':
    main()
