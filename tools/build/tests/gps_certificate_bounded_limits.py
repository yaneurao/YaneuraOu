"""Check the shared arena budget and proof validation in bounded reuse study."""

import argparse
import os
from pathlib import Path
import re
import subprocess

from gps_verify_certificate_cshogi import verify_certificate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experimental', help='bounded certificate reuse corpus executable')
    parser.add_argument('positions', type=Path, help='11-ply sampled SFEN positions')
    args = parser.parse_args()
    position = args.positions.read_text().splitlines()[4]
    for limit in (0, 128, 1024, 4096, 1024 * 1024, 8 * 1024 * 1024, 32 * 1024 * 1024):
        env = dict(os.environ, GPS_CORPUS_HISTORY_TREE_BYTES=str(limit))
        result = subprocess.run([args.experimental, 'historydfpn19certificateexport', '100000'],
                                input=position + '\t\n', text=True, capture_output=True,
                                check=True, timeout=120, env=env)
        stats = re.search(r'cert-arena-bytes=(\d+) tree-arena-bytes=(\d+)', result.stderr)
        status = re.search(r'\bstatus=([\w-]+)', result.stderr)
        if not stats or not status:
            raise RuntimeError('missing arena statistics')
        certificate_bytes, tree_bytes = map(int, stats.groups())
        if certificate_bytes + tree_bytes > limit or (limit == 0 and (certificate_bytes or tree_bytes)):
            raise RuntimeError(f'arena reservation exceeds {limit} bytes')
        lines = result.stdout.splitlines()
        fields = lines[0].split('\t')
        if len(fields) != 5 or fields[2] != '1' or int(fields[1]) > 100000:
            raise RuntimeError('invalid result')
        if status[1] == 'mate':
            if 'certificate-export=complete' not in result.stderr:
                raise RuntimeError('missing proof certificate')
            tree = []
            for line in lines[1:]:
                parts = line.split('\t')
                if len(parts) < 3 or parts[0] != 'certificate' or int(parts[1]) != len(tree):
                    raise RuntimeError('invalid proof node')
                tree.append((parts[2], [int(child) for child in parts[3:]]))
            verify_certificate(position, tree, 19)
        elif fields[3:] != ['none', 'none'] or len(lines) != 1:
            raise RuntimeError('resource-limited search returned a proof')
        if limit == 0 and status[1] != 'memory-limit':
            raise RuntimeError('zero bytes did not produce a memory limit')
        if limit == 32 * 1024 * 1024:
            reuse = re.search(r'cert-applied-five=(\d+)', result.stderr)
            if status[1] != 'mate' or not reuse or int(reuse[1]) < 1:
                raise RuntimeError('normal memory limit did not exercise proof reuse')
        print(f'limit={limit} tree={tree_bytes} certificates={certificate_bytes} status={status[1]}')


if __name__ == '__main__':
    main()
