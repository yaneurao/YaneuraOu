"""Check one-ply proof verification and shared node-limit boundaries."""

import os
import re
import subprocess
import sys

from gps_compare_mate_lines import legal_line
from gps_verify_certificate_cshogi import verify_certificate


POSITION = '4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1'


def main():
    env = dict(os.environ, GPS_CORPUS_HISTORY_TREE_BYTES='33554432',
               GPS_CORPUS_HISTORY_TREE_NODES='500000')

    def run(depth, limit):
        result = subprocess.run([sys.argv[1], 'historydfpnpairedauto', str(limit)],
                                input=POSITION + '\t\n', text=True, capture_output=True,
                                env=dict(env, GPS_CORPUS_PAIR_DEPTH=str(depth)), timeout=30, check=True)
        lines = result.stdout.splitlines()
        fields = lines[0].split('\t')
        if len(fields) != 5 or fields[2] != '1' or int(fields[1]) > limit:
            raise AssertionError(result.stderr)
        return result.stderr, fields, lines[1:]

    for depth in (1, 3):
        log, complete, rows = run(depth, 10000)
        match = re.search(r'mate-check-nodes=(\d+) refutation-check-nodes=(\d+).*'
                          r'mate-nodes=(\d+) refutation-nodes=(\d+)', log)
        if not match or 'final-candidate-depth=1' not in log:
            raise AssertionError(log)
        check, ref_check, search, ref_search = map(int, match.groups())
        if (check, ref_check, ref_search) != (2, 0, 0) or int(complete[1]) != search + check:
            raise AssertionError(log)
        tree = []
        for row in rows:
            cells = row.split('\t')
            if cells[0] != 'paired-mate' or int(cells[1]) != len(tree):
                raise AssertionError(row)
            tree.append((cells[2], [int(child) for child in cells[3:]]))
        if verify_certificate(POSITION, tree, 1) != (2, 1):
            raise AssertionError(tree)
        line = complete[4].split()
        if len(line) != 1 or not legal_line(POSITION, line):
            raise AssertionError(complete)
        for limit in (search, search + 1):
            _, partial, extra = run(depth, limit)
            if int(partial[1]) != limit or partial[3] == 'none' or partial[4] != 'none' or extra:
                raise AssertionError((limit, partial))
        _, boundary, _ = run(depth, search + check)
        if boundary[4] != complete[4]:
            raise AssertionError(boundary)
        print(f'upper bound {depth}: search={search}, verification={check}; boundaries passed')

    result = subprocess.run([sys.argv[1], 'historydfpnpairedauto', '10000'],
                            input='4k4/9/9/9/9/9/9/9/4K4 b - 1\t\n', text=True,
                            capture_output=True, env=dict(env, GPS_CORPUS_PAIR_DEPTH='1'), timeout=30, check=True)
    fields = result.stdout.splitlines()[0].split('\t')
    if fields[3:] != ['none', 'none'] or 'paired=unresolved' not in result.stderr:
        raise AssertionError(result.stderr)


if __name__ == '__main__':
    main()
