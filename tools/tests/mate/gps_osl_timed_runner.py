"""Run upstream OSL df-pn once per selected position with a hard timeout.

The caller supplies a cases.json from gps_nanoha_benchmark.py. Each process is
reaped on timeout, memory limit or SIGTERM. Logs and results are preserved.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from gps_nanoha_benchmark import audit_line


def memory(pid):
    try:
        lines = Path(f'/proc/{pid}/status').read_text().splitlines()
        values = {line.split(':', 1)[0]: line.split(':', 1)[1].strip() for line in lines if ':' in line}
        return int(values['VmRSS'].split()[0]) * 1024, int(values['Threads'])
    except (FileNotFoundError, ProcessLookupError, KeyError):
        return 0, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('driver', type=Path)
    parser.add_argument('cases', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--timeout', type=int, default=900)
    parser.add_argument('--rss-mib', type=int, default=4096)
    parser.add_argument('--include', nargs='+', required=True)
    args = parser.parse_args()
    if args.output.exists() or min(args.threads, args.timeout, args.rss_mib) <= 0:
        parser.error('output must not exist and limits must be positive')
    all_cases = json.loads(args.cases.read_text(encoding='utf-8'))
    by_id = {case['id']: case for case in all_cases}
    cases = [by_id[name] for name in args.include if name in by_id]
    if {c['id'] for c in cases} != set(args.include):
        parser.error('unknown case')
    args.output.mkdir(parents=True)
    (args.output / 'cases.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2) + '\n')
    metadata = {'engine': 'OpenShogiLib DfpnParallel', 'commit': '3528a3f32230b4595ce9c383d3e19a8d3c662377',
                'driver_sha256': hashlib.sha256(args.driver.read_bytes()).hexdigest(), 'threads': args.threads,
                'timeout_seconds': args.timeout, 'rss_limit_mib': args.rss_mib,
                'depth_limit': 1600, 'node_limit': 'size_t max per worker',
                'memory_note': 'OSL memory-use setting 4096 MiB; RSS guard applies to total process, not just TT'}
    (args.output / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, interrupted)
    with (args.output / 'results.jsonl').open('w', encoding='utf-8', buffering=1) as results:
        for case in cases:
            path = args.output / (case['id'] + '.log')
            start = time.monotonic()
            peak = 0
            max_threads = 0
            reason = None
            proc = None
            try:
                with path.open('w', encoding='utf-8', buffering=1) as output:
                    proc = subprocess.Popen([str(args.driver), str(args.threads)], stdin=subprocess.PIPE,
                                            stdout=output, stderr=subprocess.STDOUT, text=True,
                                            start_new_session=True)
                    proc.stdin.write(case['sfen'] + '\n'); proc.stdin.close()
                    next_progress = 60
                    while proc.poll() is None:
                        rss, count = memory(proc.pid)
                        peak = max(peak, rss)
                        max_threads = max(max_threads, count)
                        elapsed = time.monotonic() - start
                        if rss >= args.rss_mib * 1024 * 1024:
                            reason = 'memory_limit'; break
                        if elapsed >= args.timeout:
                            reason = 'timeout'; break
                        if elapsed >= next_progress:
                            print(f"{case['id']}: {int(elapsed)}秒、RSS {peak // (1024 * 1024)} MiB、{count}スレッド", flush=True)
                            next_progress += 60
                        time.sleep(min(0.01, args.timeout - elapsed))
                    if reason and proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try: proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL); proc.wait()
                    else:
                        proc.wait()
                elapsed = time.monotonic() - start
                text = path.read_text(encoding='utf-8', errors='replace')
                matches = [line.split('\t') for line in text.splitlines() if line.startswith('result\t')]
                row = {'id': case['id'], 'sfen': case['sfen'], 'reference': case['reference'],
                       'elapsed_seconds': elapsed, 'max_rss_bytes': peak, 'max_process_threads': max_threads,
                       'exit_code': proc.returncode, 'status': reason or ('error' if proc.returncode else 'missing_result')}
                if not reason and proc.returncode == 0 and matches:
                    fields = matches[-1]
                    row.update(status=fields[1], engine_ms=int(fields[2]), nodes=int(fields[3]),
                               moves=fields[4].split() if len(fields) > 4 else [])
                    if row['status'] == 'mate':
                        row['line_validation'] = audit_line(case['sfen'], row['moves'])
                        row['reference_first_move'] = bool(row['moves'] and row['moves'][0] in case['first_moves'])
                results.write(json.dumps(row, ensure_ascii=False) + '\n')
                print(f"{case['id']}: {row['status']}、{int(elapsed)}秒", flush=True)
            finally:
                if proc is not None and proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try: proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL); proc.wait()


if __name__ == '__main__': main()
