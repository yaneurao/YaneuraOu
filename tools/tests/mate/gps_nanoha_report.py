"""Create a per-problem table from gps_nanoha_benchmark.py results.

Optional later result directories override earlier results for the same case
and thread count, e.g. when repeating a measurement affected by interference.
"""
import argparse
from collections import Counter
import json
import os
import re
from pathlib import Path

from gps_nanoha_benchmark import audit_line


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directories', nargs='+', type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--threads', type=int, nargs=2, default=[1, 4])
    p.add_argument('--cases-from-last', action='store_true')
    args = p.parse_args()
    cases_dir = args.directories[-1] if args.cases_from_last else args.directories[0]
    cases = json.loads((cases_dir / 'cases.json').read_text(encoding='utf-8'))
    metadata = json.loads((args.directories[0] / 'metadata.json').read_text(encoding='utf-8'))
    results = {}
    for directory in args.directories:
        meta = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        if any(meta[k] != metadata[k] for k in ('engine_sha256', 'hash_mib', 'timeout_ms')):
            raise ValueError(f'incompatible benchmark: {directory}')
        for line in (directory / 'results.jsonl').read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            if row['status'] == 'mate':
                row['line_validation'] = audit_line(row['sfen'], row['moves'])
            results[(row['id'], row['threads'])] = row
    selected = {case['id'] for case in cases}
    results = {key: value for key, value in results.items() if key[0] in selected and key[1] in args.threads}
    counts = {t: Counter() for t in args.threads}
    invalid, mismatched = [], []

    def render(case, threads):
        result = results.get((case['id'], threads))
        if not result:
            counts[threads]['pending'] += 1
            return '計測中'
        status = result['status']
        counts[threads][status] += 1
        elapsed = result.get('elapsed_ns')
        seconds = f'{elapsed // 1_000_000_000}秒' if elapsed is not None else '時間不明'
        if status == 'mate':
            valid = result.get('line_validation') == 'legal_mate_line'
            matches = result.get('reference_first_move')
            if not valid:
                invalid.append((case['id'], threads, result.get('line_validation')))
            if matches is False or '不詰み' in case['reference']:
                mismatched.append((case['id'], threads))
            mark = '※' if matches is False or '不詰み' in case['reference'] else ''
            return f"{'詰み手順' if valid else '手順異常'}{mark}（{seconds}）"
        label = {'timeout': '時間切れ', 'none': '未確定', 'nomate': '不詰応答',
                 'engine_error': 'エラー', 'malformed': '応答異常'}.get(status, status)
        return f'{label}（{seconds}）'

    def nodes(case, threads):
        result = results.get((case['id'], threads))
        if not result:
            return '—'
        count = result.get('nodes')
        if count is None:  # 古い結果形式にも最終infoが残る。
            values = [int(match.group(1)) for line in result.get('lines', []) if line.startswith('info ')
                      if (match := re.search(r'\bnodes (\d+)', line))]
            count = values[-1] if values else None
        return f'{count:,}' if count is not None else '不明'

    lines = ['# なのは詰め付属問題の計測', '',
             f"局面数: {len(cases)}。USI_Hash {metadata['hash_mib']} MiB、各局面 {metadata['timeout_ms'] // 1000} 秒上限。",
             '秒未満は切り捨て。ノード数は探索完了・停止後の最終USI infoによる。探索は逐次実行。',
             '「詰み手順」は返された手順の合法性・王手・終局を確認した結果で、全応手に対する詰みの独立証明ではない。',
             '「未確定」と「時間切れ」は不詰を意味しない。※は付属解答の初手と異なるか、付属資料が不詰とする局面。',
             '該当局面は後から指定した再計測の結果を採用。個別の詳細は下記のデータに残す。',
             '', f'| 問題 | 付属解答の初手 | {args.threads[0]}スレッド | ノード数 | {args.threads[1]}スレッド | ノード数 |', '|---|---|---|---:|---|---:|']
    for case in cases:
        ref = '、'.join(case['reference']) or '記載なし'
        first, second = args.threads
        one, other = render(case, first), render(case, second)
        lines.append(f"| {case['id']} | {ref} | {one} | {nodes(case, first)} | {other} | {nodes(case, second)} |")
    lines.extend(['', f"集計（{args.threads[0]}スレッド）: {dict(counts[args.threads[0]])}", '', f"集計（{args.threads[1]}スレッド）: {dict(counts[args.threads[1]])}",
                  '', f"手順異常: {invalid or 'なし'}", '', f"付属資料と異なる応答: {mismatched or 'なし'}", '',
                  '入力局面: [cases.json](' + os.path.relpath(cases_dir / 'cases.json', args.output.parent) + ')', '',
                  '結果データ: ' + '、'.join('[%s](%s)' % (directory.name, os.path.relpath(directory / 'results.jsonl', args.output.parent))
                                            for directory in args.directories), ''])
    args.output.write_text('\n'.join(lines), encoding='utf-8')
    print(f"cases={len(cases)} completed={len(results)} invalid={len(invalid)} mismatched={len(mismatched)}")


if __name__ == '__main__':
    main()
