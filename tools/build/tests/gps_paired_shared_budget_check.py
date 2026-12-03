"""Check shared search and certificate verification limits on mate fixtures."""

import os
from pathlib import Path
import re
import subprocess
import sys


def main():
    auto = '--auto-eleven' in sys.argv[2:]
    eleven = auto or '--eleven' in sys.argv[2:]
    fixture = ('gps_certificate_apply_11.sfen' if eleven else
               'gps_twenty_three_one_king.sfen' if '--one-king' in sys.argv[2:] else 'gps_twenty_three_added_king.sfen')
    position = (Path(__file__).with_name('data') / fixture).read_text().strip()
    env = dict(os.environ, GPS_CORPUS_HASH_MB='512', GPS_CORPUS_HISTORY_TREE_BYTES='536870912',
               GPS_CORPUS_HISTORY_TREE_NODES='12000000')
    if eleven:
        env['GPS_CORPUS_PAIR_DEPTH'] = '13' if auto else '11'

    def run(limit):
        mode = 'historydfpnpairedauto' if auto else 'historydfpnpairedbudget' if eleven else 'historydfpn23pairedbudget'
        result = subprocess.run([sys.argv[1], mode, str(limit)],
                                input=position + '\t\n', text=True, capture_output=True,
                                env=env, timeout=120, check=True)
        fields = result.stdout.splitlines()[0].split('\t')
        match = re.search(r'mate-check-nodes=(\d+) refutation-check-nodes=(\d+).*'
                          r'mate-nodes=(\d+) refutation-nodes=(\d+)', result.stderr)
        if len(fields) != 5 or fields[2] != '1' or not match:
            raise AssertionError(result.stderr)
        counts = tuple(map(int, match.groups()))
        extra = re.search(r'shorter-search-nodes=(\d+)', result.stderr) if auto else None
        if auto and not extra:
            raise AssertionError(result.stderr)
        extra_nodes = int(extra.group(1)) if extra else 0
        total = int(fields[1])
        if total != sum(counts) + extra_nodes or total > limit:
            raise AssertionError((limit, total, counts, extra_nodes))
        return fields, counts, extra_nodes

    complete, counts, shorter = run(30000000)
    mate_check, ref_check, mate_search, ref_search = counts
    if not all(counts) or complete[4] == 'none':
        raise AssertionError((complete, counts))
    if auto:
        if not shorter:
            raise AssertionError('shorter proof was not searched')
        for limit in (mate_search, mate_search + 1, mate_search + shorter):
            partial = subprocess.run([sys.argv[1], 'historydfpnpairedauto', str(limit)],
                                     input=position + '\t\n', text=True, capture_output=True,
                                     env=env, timeout=120, check=True)
            fields = partial.stdout.splitlines()[0].split('\t')
            if (len(fields) != 5 or int(fields[1]) > limit or fields[2] != '1'
                    or fields[3] == 'none' or fields[4] != 'none'):
                raise AssertionError((limit, partial.stderr, fields))
            if limit == mate_search + shorter and len(fields[3].split()) != 11:
                raise AssertionError('shorter mating witness was not preserved')
    search = mate_search + shorter + ref_search
    for limit in (search, search + 1, search + mate_check, search + mate_check + 1,
                  search + mate_check + ref_check - 1):
        fields, partial, _ = run(limit)
        if fields[3] == 'none' or fields[4] != 'none' or int(fields[1]) != limit:
            raise AssertionError((limit, fields, partial))
    boundary, boundary_counts, boundary_shorter = run(search + mate_check + ref_check)
    if boundary[4] != complete[4] or boundary_counts != counts or boundary_shorter != shorter:
        raise AssertionError((boundary, boundary_counts))
    print(f'shared budget: search={search}, mate verification={mate_check}, '
          f'refutation verification={ref_check}; boundaries passed')


if __name__ == '__main__':
    main()
