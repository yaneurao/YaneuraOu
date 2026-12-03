"""Check bounded scratch exhaustion and recovery while reusing mate certificates."""

import argparse
import os
from pathlib import Path
import re
import subprocess

from gps_verify_certificate_cshogi import verify_certificate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary')
    parser.add_argument('positions', type=Path)
    args = parser.parse_args()
    position = args.positions.read_text().splitlines()[4]
    for cap in (0, 96, 256, 512, 1024, 4096):
        env = dict(os.environ, GPS_CORPUS_HASH_MB='128', GPS_CORPUS_HISTORY_CERTIFICATE_BYTES=str(cap))
        result = subprocess.run([args.binary, 'historydfpn19certificateexport', '100000'],
                                input=position + '\t\n', text=True, capture_output=True, check=True,
                                timeout=120, env=env)
        def number(name):
            match = re.search(r'\b' + name + r'=(\d+)', result.stderr)
            if not match:
                raise RuntimeError('missing ' + name)
            return int(match[1])
        skipped, stored, reserved = (number('cert-scratch-capacity'), number('cert-stored'),
                                     number('cert-arena-bytes'))
        if reserved > cap or (cap == 0 and (not skipped or stored)) or (cap == 4096 and (not skipped or not stored)):
            raise RuntimeError(f'incorrect scratch behavior at {cap} bytes: {result.stderr}')
        rows = result.stdout.splitlines()
        fields = rows[0].split('\t')
        if ('status=mate ' not in result.stderr or 'certificate-export=complete' not in result.stderr
                or len(fields) != 5 or fields[2] != '1' or int(fields[1]) > 100000):
            raise RuntimeError(f'no valid proof at {cap} bytes')
        tree = []
        for row in rows[1:]:
            cells = row.split('\t')
            if len(cells) < 3 or cells[0] != 'certificate' or int(cells[1]) != len(tree):
                raise RuntimeError('malformed certificate')
            tree.append((cells[2], [int(child) for child in cells[3:]]))
        verify_certificate(position, tree, 19)
        print(f'limit={cap} reserved={reserved} skipped={skipped} stored={stored}: proof verified')
    env = dict(os.environ, GPS_CORPUS_HISTORY_CERTIFICATE_BYTES='-1')
    invalid = subprocess.run([args.binary, 'historydfpn19frontier', '1'], input='', text=True,
                             capture_output=True, timeout=10, env=env)
    if invalid.returncode == 0:
        raise RuntimeError('negative certificate limit was accepted')


if __name__ == '__main__':
    main()
