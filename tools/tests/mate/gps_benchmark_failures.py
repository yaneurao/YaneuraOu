"""Extract unresolved positions and invalid mate lines from a completed mate benchmark.

Usage: python3 tools/tests/mate/gps_benchmark_failures.py POSITIONS.sfen RESULT_DIR OUTPUT.jsonl
The source SFEN file's SHA-256 and every result index must match summary.json.
Existing output files are not overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('positions', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    summary = json.loads((args.results / 'summary.json').read_text(encoding='utf-8'))
    invalid = set(summary['invalid_lines'])
    count = summary['count']
    selected = {}
    expected = 0
    with (args.results / 'results.tsv').open(encoding='utf-8') as f:
        for expected, line in enumerate(f, 1):
            fields = line.rstrip('\n').split('\t')
            if len(fields) != 6 or int(fields[0]) != expected:
                raise ValueError(f'malformed result at line {expected}')
            _, status, elapsed, nodes, moves, reason = fields
            if status != 'mate' or expected in invalid:
                selected[expected] = {'index': expected, 'status': status,
                    'invalid_mate_line': expected in invalid, 'elapsed_ns': int(elapsed),
                    'nodes': int(nodes), 'moves': moves, 'reason': reason}
    if expected != count or not invalid.issubset(selected):
        raise ValueError('result count or invalid line indices do not match summary')
    digest = hashlib.sha256()
    index = 0
    with args.positions.open('rb') as f:
        for source_line, raw in enumerate(f, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            index += 1
            if index in selected:
                selected[index]['sfen'] = raw.decode('utf-8').strip()
                selected[index]['source_line'] = source_line
    if index < count or digest.hexdigest() != summary['positions_sha256']:
        raise ValueError('positions count or SHA-256 does not match summary')
    if any('sfen' not in row for row in selected.values()):
        raise ValueError('missing selected position')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        for row in selected.values():
            row.update(solver=summary['solver'], positions_sha256=summary['positions_sha256'],
                       engine_sha256=summary['engine_sha256'])
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'{summary["solver"]}: {len(selected)} exceptional positions saved to {args.output}')


if __name__ == '__main__':
    main()
