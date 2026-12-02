"""Check initial tree/node limits and recovery in the three-ply reuse study."""

import argparse
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experimental', help='corpus executable with three-ply reuse enabled')
    args = parser.parse_args()
    position = (Path(__file__).with_name('data') / 'gps_certificate_apply_three_11.sfen').read_text().strip()

    def run(nodes, **limits):
        env = dict(os.environ)
        env.update({name: str(value) for name, value in limits.items()})
        return subprocess.run([args.experimental, 'historydfpn17frontier', str(nodes)],
                              input=position + '\t\n', text=True, capture_output=True,
                              timeout=120, env=env)

    for nodes, limits, expected in (
        (100000, {'GPS_CORPUS_HISTORY_TREE_NODES': 0}, 'tree-limit'),
        (100000, {'GPS_CORPUS_HISTORY_TREE_BYTES': 0}, 'memory-limit'),
        (1, {}, 'node-limit'),
    ):
        result = run(nodes, **limits)
        fields = result.stdout.strip().split('\t')
        if (result.returncode or len(fields) != 5 or fields[2] != '1' or int(fields[1]) > nodes
                or fields[3:] != ['none', 'none']
                or f'status={expected}' not in result.stderr or 'optimal=0' not in result.stderr):
            raise RuntimeError(f'{expected}: {result.stdout} {result.stderr}')
    for name in ('GPS_CORPUS_HISTORY_TREE_NODES', 'GPS_CORPUS_HISTORY_TREE_BYTES'):
        result = run(100000, **{name: '-1'})
        if result.returncode == 0:
            raise RuntimeError(f'negative {name} was accepted')
    result = run(100000)
    if result.returncode or 'status=mate' not in result.stderr or 'optimal=1' not in result.stderr:
        raise RuntimeError(f'normal search did not recover: {result.stdout} {result.stderr}')
    print('tree, arena and node limits, invalid settings, and normal search passed', flush=True)


if __name__ == '__main__':
    main()
