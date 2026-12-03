"""Compare fixed and depth-dependent retry caps on an SFEN corpus."""

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess

from gps_compare_mate_lines import classify
from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path, help='GPS_ENGINE_INTERFACE_CORPUS executable')
    parser.add_argument('corpus', type=Path, help='one SFEN per line')
    parser.add_argument('--nodes', type=int, default=1000000)
    parser.add_argument('--hash-mb', type=int, default=32)
    parser.add_argument('--tree-nodes', type=int, default=500000)
    parser.add_argument('--history-tsv', action='store_true', help='read SFEN and its move history as tab-separated fields')
    parser.add_argument('--mid-window', action='store_true', help='limit the larger retry budget to depths 11 and 13')
    parser.add_argument('--verify-changes', action='store_true',
                        help='independently verify every changed completed optimal line')
    parser.add_argument('--verify-all', action='store_true', help='independently verify every distinct completed line')
    parser.add_argument('--verify-nodes', type=int, default=10000000)
    args = parser.parse_args()
    if min(args.nodes, args.hash_mb, args.tree_nodes, args.verify_nodes) < 1:
        parser.error('limits must be positive')
    positions = args.corpus.read_text().splitlines()
    if not positions or any(not line.strip() for line in positions):
        parser.error('corpus must contain nonempty SFEN lines')
    histories = []
    for index, line in enumerate(positions, 1):
        fields = line.split('\t') if args.history_tsv else [line, '']
        if len(fields) != 2:
            parser.error(f'line {index}: expected SFEN and move history')
        histories.append((fields[0], fields[1].split()))
    env = dict(os.environ, GPS_CORPUS_HASH_MB=str(args.hash_mb),
               GPS_CORPUS_HISTORY_TREE_BYTES=str(args.hash_mb * 1024 * 1024),
               GPS_CORPUS_HISTORY_TREE_NODES=str(args.tree_nodes))
    rows = []
    alternative = 'historydfpn21iterativemid' if args.mid_window else 'historydfpn21iterativelate'
    for mode in ('historydfpn21iterative', alternative):
        completed = subprocess.run([str(args.binary), mode, str(args.nodes)],
                                   input=''.join(s + ('\n' if args.history_tsv else '\t\n') for s in positions),
                                   capture_output=True, text=True, check=True, timeout=600, env=env)
        lines = completed.stdout.splitlines()
        if len(lines) != len(positions):
            raise RuntimeError(f'{mode}: wrong row count: {len(lines)}')
        parsed = []
        for index, line in enumerate(lines):
            fields = line.split('\t')
            if (len(fields) != 5 or fields[0] != str(index) or fields[2] != '1'
                    or not 0 <= int(fields[1]) <= args.nodes):
                raise RuntimeError(f'{mode}: invalid row {index + 1}: {line}')
            parsed.append((int(fields[1]), fields[3].strip(), fields[4].strip()))
        rows.append(parsed)
        print(f'{mode}: {len(parsed)} positions, {sum(row[0] for row in parsed)} nodes', flush=True)
    counts = Counter()
    for index, ((sfen, history), fixed, late) in enumerate(zip(histories, *rows), 1):
        fixed_line, late_line = fixed[2], late[2]
        counts[(fixed_line != 'none', late_line != 'none')] += 1
        if args.verify_all or (args.verify_changes and fixed_line != late_line):
            checked = set()
            for label, line in (('fixed', fixed_line), ('late', late_line)):
                if line != 'none':
                    if line in checked:
                        continue
                    checked.add(line)
                    if history or len(line.split()) > 11:
                        verifier = HistoryVerifier(sfen, history, args.verify_nodes, prune_longer_attacks=True)
                        verdict = verifier.verify(line.split())
                    else:
                        verdict = classify(sfen, line)
                    if verdict != 'exact':
                        raise RuntimeError(f'line {index} {label}: independent verification {verdict}')
        if fixed_line == late_line:
            continue
        print(f'line {index}: fixed={fixed_line} late={late_line}', flush=True)
    print(' '.join(f'fixed={int(a)},late={int(b)}:{n}' for (a, b), n in sorted(counts.items())))


if __name__ == '__main__':
    main()
