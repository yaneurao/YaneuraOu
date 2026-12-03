"""Cross-check native bounded-refutation verification on history-sensitive positions."""

import argparse
import os
from pathlib import Path
import subprocess

from gps_verify_refutation_cshogi import verify_refutation
from gps_verify_history_mate import HistoryVerifier
from gps_shortest_five_verify import legal_move


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', help='corpus built with GPS_DFPN_REFUTATION_STUDY')
    args = parser.parse_args()
    fixture = (Path(__file__).with_name('data') / 'gps_history_sensitive_sfen.tsv').read_text().splitlines()
    positions = ['\t'.join(row.split('\t')[:2]) for row in fixture]
    positions += ['4k4/9/9/9/9/9/9/9/4K4 b - 1\t',
                  '4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1\t']
    env = dict(os.environ, GPS_CORPUS_HASH_MB='32', GPS_CORPUS_HISTORY_TREE_BYTES='33554432',
               GPS_CORPUS_HISTORY_TREE_NODES='500000')

    def run(corpus, limit):
        return subprocess.run([args.binary, 'historydfpn7refutationverify', str(limit)], input=corpus,
                              text=True, capture_output=True, env=env, check=True, timeout=120)

    limited = run(positions[0] + '\n', 1)
    if 'status=node-limit' not in limited.stderr or 'refutation-export=unavailable' not in limited.stderr:
        raise RuntimeError(f'one-node limit: {limited.stderr}')
    result = run(''.join(row + '\n' for row in positions), 1000000)
    logs = result.stderr.splitlines()
    if len(logs) != len(positions):
        raise RuntimeError('unexpected log count')
    trees = []
    current = None
    for line in result.stdout.splitlines():
        cells = line.split('\t')
        if cells[0] == 'refutation':
            if current is None or int(cells[1]) != len(current):
                raise RuntimeError('malformed refutation')
            current.append((cells[2], [int(child) for child in cells[3:]]))
        else:
            if current is not None:
                trees.append(current)
            if len(cells) != 5 or cells[2] != '1':
                raise RuntimeError(f'position was not restored: {line}')
            current = []
    if current is not None:
        trees.append(current)
    if len(trees) != len(positions):
        raise RuntimeError('unexpected result count')
    for i, (row, log, tree) in enumerate(zip(positions, logs, trees), 1):
        if i == len(positions):
            if 'status=mate' not in log or tree:
                raise RuntimeError(f'mating position incorrectly refuted: {log}')
            continue
        if ('status=refuted-within-depth' not in log or 'refutation-export=complete' not in log
                or 'refutation-verify=verified' not in log):
            raise RuntimeError(f'native verification failed: {log}')
        sfen, history = row.split('\t')
        count, depth = verify_refutation(sfen, tree, 7, history=history.split())
        if i <= len(fixture):
            path = HistoryVerifier(sfen, history.split(), 1)
            repetitions = [0]
            def visit(index):
                if path.fourfold() == 'not-mate':
                    repetitions[0] += 1
                for child in tree[index][1]:
                    move = legal_move(path.board, tree[child][0])
                    if move is None:
                        raise RuntimeError(f'case {i}: invalid move after verification')
                    path.push(move)
                    visit(child)
                    path.pop()
            visit(0)
            if not repetitions[0]:
                raise RuntimeError(f'case {i}: refutation did not exercise fourfold handling')
        else:
            repetitions = [0]
        print(f'case {i}: native and cshogi agree, {count} nodes, deepest {depth}, '
              f'fourfold leaves {repetitions[0]}', flush=True)


if __name__ == '__main__':
    main()
