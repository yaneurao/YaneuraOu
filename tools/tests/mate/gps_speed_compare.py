"""Compare a move-counted OSL driver and a research USI engine, sequentially.

Linux only: each engine is stopped if its RSS exceeds the configured limit.
Input is one `label<TAB>SFEN` per line. Results, including failures, are JSONL.
Requires python-shogi. See the mate test README for driver and build requirements.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import tempfile
import threading
import time

from gps_position_parallel_corpus import verify_line


class GuardedProcess:
    def __init__(self, command, rss_kib):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, bufsize=1,
                                        start_new_session=True)
        self.lines = queue.Queue()
        self.output = []
        self.peak_kib = 0
        self.memory_limit = False
        self.stop_monitor = threading.Event()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.monitor = threading.Thread(target=self._monitor, args=(rss_kib,), daemon=True)
        self.reader.start()
        self.monitor.start()

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(line.rstrip())
        self.lines.put(None)

    def _monitor(self, limit):
        status = Path(f'/proc/{self.process.pid}/status')
        while not self.stop_monitor.wait(0.02):
            try:
                rss = next((int(line.split()[1]) for line in status.read_text().splitlines()
                            if line.startswith('VmRSS:')), 0)
            # The process can exit before open (ENOENT) or during read (ESRCH).
            except (FileNotFoundError, ProcessLookupError):
                return
            self.peak_kib = max(self.peak_kib, rss)
            if rss > limit:
                self.memory_limit = True
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                return

    def send(self, line):
        self.process.stdin.write(line + '\n')
        self.process.stdin.flush()

    def read_until(self, prefix):
        while True:
            line = self.lines.get()
            if line is None:
                raise RuntimeError('engine exited before ' + prefix)
            self.output.append(line)
            if line.startswith(prefix):
                return line

    def read_to_end(self):
        while True:
            line = self.lines.get()
            if line is None:
                return
            self.output.append(line)

    def close(self, quit_usi=False):
        if not quit_usi and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif quit_usi and self.process.poll() is None:
            try:
                self.send('quit')
            except (BrokenPipeError, OSError):
                pass
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait()
        self.stop_monitor.set()
        self.monitor.join()
        self.reader.join()
        self.process.stdin.close()
        self.process.stdout.close()


def run_one(engine, label, sfen, executable, hash_mib, rss_kib, temp_dir):
    if engine == 'GPS':
        case = temp_dir / 'case.sfen'
        case.write_text(sfen + '\n', encoding='utf-8')
        command = [str(executable), '1', str(case), '1']
    else:
        command = [str(executable)]
    process = GuardedProcess(command, rss_kib)
    usi_finished = False
    result = {'label': label, 'engine': engine, 'status': 'error'}
    try:
        if engine == 'GPS':
            process.process.stdin.close()
            process.read_to_end()
            summary = next((x.split() for x in process.output if x.startswith('summary ')), None)
            response = next((x for x in process.output if x.startswith('1\t')), None)
            count = next((int(x.split()[1]) for x in process.output if x.startswith('MOVE_COUNT ')), None)
            if not summary or not response or count is None or summary[3:5] != ['1', '0']:
                raise RuntimeError('missing successful OSL result or move count')
            moves = response.split('\t', 1)[1].split()
            result.update(seconds=float(summary[-1]), nodes=int(summary[-2]), move_count=count)
        else:
            process.send('usi')
            process.read_until('usiok')
            process.send('setoption name SolverType value GPSPositionParallelExperimental')
            process.send('setoption name Threads value 1')
            process.send(f'setoption name USI_Hash value {hash_mib}')
            process.send('setoption name PvInterval value 0')
            process.send('isready')
            process.read_until('readyok')
            if not any(x.startswith('info string USI_Hash limits GPS table arenas;') for x in process.output):
                raise RuntimeError('research solver was not activated')
            start = time.perf_counter_ns()
            process.send('position sfen ' + sfen)
            process.send('go mate infinite')
            response = process.read_until('checkmate ')
            usi_finished = True
            elapsed = (time.perf_counter_ns() - start) / 1e9
            moves = response.split()[1:]
            nodes = [int(m.group(1)) for line in process.output if (m := re.search(r'\bnodes (\d+)', line))]
            count = next((int(x.rsplit(' ', 1)[-1]) for x in process.output
                          if x.startswith('info string GPS_MOVE_COUNT ')), None)
            if not nodes or count is None:
                raise RuntimeError('missing search nodes or move count')
            result.update(seconds=elapsed, nodes=nodes[-1], move_count=count)
        # A completed USI reply can report no line, including 'none' after stop.
        if usi_finished and len(moves) == 1 and moves[0] in ('none', 'nomate', 'timeout', 'notimplemented'):
            result.update(moves=[], status=moves[0])
        else:
            result['moves'] = moves
            result['status'] = verify_line(sfen, moves)
    except (RuntimeError, ValueError, TypeError, IndexError, BrokenPipeError, OSError, AssertionError) as error:
        result['error'] = str(error)
    finally:
        process.close(quit_usi=usi_finished)
        result.update(peak_kib=process.peak_kib, memory_limit=process.memory_limit,
                      exit_code=process.process.returncode)
        if process.memory_limit:
            result['status'] = 'memory_limit'
        if result['status'] != 'verified line' or result['exit_code'] != 0:
            result['output_tail'] = process.output[-30:]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--yane', type=Path, required=True)
    parser.add_argument('--osl', type=Path, required=True)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--hash-mib', type=int, default=4096)
    parser.add_argument('--rss-kib', type=int, default=900000)
    args = parser.parse_args()
    if args.hash_mib < 1 or args.rss_kib < 1 or not Path('/proc/self/status').exists():
        parser.error('Linux /proc and positive hash and RSS limits are required')
    cases = [line.split('\t', 1) for line in args.cases.read_text(encoding='utf-8').splitlines() if line]
    if not cases or any(len(case) != 2 for case in cases) or len({x[0] for x in cases}) != len(cases):
        parser.error('cases must contain unique label<TAB>SFEN lines')
    args.yane, args.osl = args.yane.resolve(), args.osl.resolve()
    # SIGTERMもfinallyを通し、実行中のエンジンを終了・回収する。
    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    with tempfile.TemporaryDirectory(prefix='gps-speed-') as temp, args.output.open('x', encoding='utf-8') as out:
        for i, (label, sfen) in enumerate(cases):
            order = ('GPS', 'YaneuraOu') if i % 2 == 0 else ('YaneuraOu', 'GPS')
            for engine in order:
                print('START', label, engine, flush=True)
                try:
                    row = run_one(engine, label, sfen, args.osl if engine == 'GPS' else args.yane,
                                  args.hash_mib, args.rss_kib, Path(temp))
                except (KeyboardInterrupt, SystemExit):
                    out.write(json.dumps({'label': label, 'engine': engine, 'status': 'interrupted'}) + '\n')
                    out.flush()
                    raise
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
                out.flush()
                print('DONE', label, engine, row['status'], row.get('seconds'), flush=True)
    rows = [json.loads(line) for line in args.output.read_text(encoding='utf-8').splitlines()]
    if any(row['status'] != 'verified line' or row['exit_code'] != 0 for row in rows):
        raise SystemExit(1)
    for engine in ('GPS', 'YaneuraOu'):
        group = [row for row in rows if row['engine'] == engine]
        seconds = sum(row['seconds'] for row in group)
        moves = sum(row['move_count'] for row in group)
        print(f'{engine}: {len(group)} cases, {seconds:.3f} s, {moves} moves, {moves / seconds:.0f} moves/s')


if __name__ == '__main__':
    main()
