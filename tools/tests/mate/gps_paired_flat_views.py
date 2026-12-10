"""Compare flat-arena and vector certificate verification in the corpus harness.

Usage: python3 tools/tests/mate/gps_paired_flat_views.py GPS_CORPUS_BINARY [--direct] [--long]
The binary needs GPS_ENGINE_INTERFACE_CORPUS=1 and both GPS_DFPN_REFUTATION_STUDY
and GPS_DFPN_LONG_DEPTH_STUDY.
"""
import os
from pathlib import Path
import subprocess
import sys

DATA = Path(__file__).parent / 'data'
ONE = '4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1'


def main(binary, direct=False, long_test=False):
    cases = [(ONE, 3, 1),
             ((DATA / 'gps_certificate_apply_11.sfen').read_text().strip(), 13, 11),
             ((DATA / 'gps_nineteen_okamoto.sfen').read_text().strip(), 21, 19)]
    if long_test:
        cases += [((DATA / name).read_text().strip(), 23, 23) for name in
                  ('gps_twenty_three_added_king.sfen', 'gps_twenty_three_one_king.sfen')]
    for position, upper, expected in cases:
        env = dict(os.environ, GPS_CORPUS_PAIRED_FLAT_VIEW='1',
                   GPS_CORPUS_HISTORY_TREE_BYTES='134217728',
                   GPS_CORPUS_HISTORY_TREE_NODES='1000000', GPS_CORPUS_PAIR_DEPTH=str(upper))
        if long_test and expected == 23:
            env['GPS_CORPUS_HISTORY_TREE_BYTES'] = '536870912'
            env['GPS_CORPUS_HISTORY_TREE_NODES'] = '10000000'
        if direct:
            env['GPS_CORPUS_PAIRED_DIRECT_FLAT'] = '1'
        result = subprocess.run([binary, 'historydfpnpairedauto', '10000000'],
                                input=position + '\t\n', text=True, capture_output=True,
                                env=env, timeout=120, check=True)
        fields = result.stdout.splitlines()[0].split('\t')
        if ('flat-view=verified' not in result.stderr or len(fields) != 5
                or len(fields[4].split()) != expected):
            raise AssertionError(f'flat-view verification failed: {result.stderr}\n{fields}')
        if direct and 'direct-flat=verified' not in result.stderr:
            raise AssertionError(f'direct flat export missing: {result.stderr}')
        print(f'{expected}-ply flat view matches vector verification' + ('; direct export passed' if direct else ''))


if __name__ == '__main__':
    if len(sys.argv) < 2 or any(arg not in ('--direct', '--long') for arg in sys.argv[2:]):
        raise SystemExit(__doc__)
    main(str(Path(sys.argv[1]).resolve()), '--direct' in sys.argv[2:], '--long' in sys.argv[2:])
