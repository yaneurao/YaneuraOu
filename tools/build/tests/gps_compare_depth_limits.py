"""Compare AnyMate and OptimalLine at two depth limits for the same positions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics

from gps_compare_mate_lines import legal_line, read_results
from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', type=Path)
    parser.add_argument('any_mate', type=Path)
    parser.add_argument('any_diagnostics', type=Path)
    parser.add_argument('deep_optimal', type=Path)
    parser.add_argument('shallow_optimal', type=Path)
    parser.add_argument('--verify-nodes', type=int, default=1000000)
    args = parser.parse_args()
    if args.verify_nodes < 1:
        parser.error('verify-nodes must be positive')
    positions = args.corpus.read_text().splitlines()
    if not positions or any(not sfen.strip() for sfen in positions):
        parser.error('corpus must contain nonempty SFEN lines')
    any_results, deep, shallow = (read_results(path, len(positions)) for path in
                                  (args.any_mate, args.deep_optimal, args.shallow_optimal))
    diagnostics = [json.loads(line) for line in args.any_diagnostics.read_text().splitlines()]
    if len(diagnostics) != len(positions):
        raise ValueError('diagnostic and position counts differ')
    counts = Counter()
    proof_nodes = []
    for index, (sfen, any_result, deep_result, shallow_result, record) in enumerate(
            zip(positions, any_results, deep, shallow, diagnostics), 1):
        lines = record.get('output', [])
        if record.get('line') != index or not lines or lines[-1] != 'checkmate ' + any_result:
            raise ValueError(f'line {index}: diagnostics differ from result')
        if any_result in ('none', 'timeout', 'nomate'):
            raise ValueError(f'line {index}: AnyMate did not return a proof')
        if not legal_line(sfen, any_result.split()):
            raise ValueError(f'line {index}: illegal AnyMate witness')
        node_counts = [int(match.group(1)) for line in lines
                       if (match := re.search(r'^info time \d+ nodes (\d+)', line))]
        if not node_counts:
            raise ValueError(f'line {index}: missing node count')
        proof_nodes.append(node_counts[-1])
        counts['deep-' + ('none' if deep_result == 'none' else 'other')] += 1
        if shallow_result in ('none', 'timeout', 'nomate'):
            counts['shallow-' + shallow_result] += 1
            continue
        moves = shallow_result.split()
        if not legal_line(sfen, moves):
            raise ValueError(f'line {index}: illegal OptimalLine')
        verifier = HistoryVerifier(sfen, [], args.verify_nodes, prune_longer_attacks=True)
        verdict = verifier.verify(moves)
        if verdict not in ('exact', 'unresolved'):
            raise ValueError(f'line {index}: {verdict}')
        counts['shallow-' + verdict] += 1
        print(f'line {index}: {verdict}', flush=True)
    print(' '.join(f'{key}={value}' for key, value in sorted(counts.items())))
    print(f'AnyMate nodes: min={min(proof_nodes)} median={statistics.median(proof_nodes):g} max={max(proof_nodes)}')


if __name__ == '__main__':
    main()
