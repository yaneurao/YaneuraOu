"""Select a reproducible sample from one member of the official tsume ZIP.

Example: python3 tools/tests/mate/gps_select_benchmark.py mate3_5_7_9_11.zip /tmp/mate7-10000 --member mate7.sfen --count 10000 --seed 20261211
The output directory must not exist. Its manifest includes the archive and sample hashes and source line numbers.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import tempfile
import zipfile


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--member', required=True, choices=[f'mate{n}.sfen' for n in (3, 5, 7, 9, 11)])
    parser.add_argument('--count', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20261211)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count must be positive')
    if args.output.exists():
        parser.error('output directory already exists')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    selected = []
    total = 0
    with zipfile.ZipFile(args.archive) as archive:
        if archive.namelist().count(args.member) != 1:
            raise ValueError('archive must contain exactly one requested member')
        with archive.open(args.member) as stream:
            for total, raw in enumerate(stream, 1):
                if total <= args.count:
                    selected.append((total, raw))
                else:
                    replacement = rng.randrange(total)
                    if replacement < args.count:
                        selected[replacement] = (total, raw)
    if total < args.count:
        raise ValueError(f'{args.member} has {total} positions, fewer than {args.count}')
    selected.sort(key=lambda item: item[0])
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        directory = Path(temporary)
        sample = directory / args.member
        with sample.open('w', encoding='ascii', newline='\n') as output:
            for number, raw in selected:
                sfen = raw.decode('ascii').strip()
                if len(sfen.split()) != 4:
                    raise ValueError(f'{args.member}:{number}: invalid SFEN fields')
                output.write(sfen + '\n')
        manifest = {'format': 'gps-benchmark-sample-v1', 'archive': args.archive.name,
                    'archive_sha256': file_sha256(args.archive), 'member': args.member, 'seed': args.seed,
                    'source_count': total, 'sample_count': args.count, 'sample_sha256': file_sha256(sample),
                    'source_lines': [number for number, _ in selected]}
        (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        directory.rename(args.output)
    print(f'{args.member}: {args.count} of {total} positions, SHA-256 {manifest["sample_sha256"]}')


if __name__ == '__main__':
    main()
