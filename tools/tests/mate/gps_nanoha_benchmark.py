"""Measure GPS USI on Nanoha's MAL files, retaining every result and response.

Requires python-shogi 1.1.1. Times are wall time from go to checkmate, exclude
engine setup and line validation. A legal line is not a proof of all defenses.
"""
import argparse
import hashlib
import json
from pathlib import Path
import queue
import re
import signal
import subprocess
import threading
import time

import shogi
import shogi.KIF

SOLVER_READY_PREFIX = {
    'GPSHistoryExperimental': 'info string USI_Hash limits GPS record table;',
    'GPSPositionParallelExperimental': 'info string USI_Hash limits GPS table arenas;',
}


def first_moves(text):
    result = []
    kinds = {'歩':'P', '香':'L', '桂':'N', '銀':'S', '金':'G', '角':'B', '飛':'R'}
    for raw in text:
        move = raw.strip()
        if not move or move == '不詰み':
            continue
        m = re.fullmatch(r'([1-9])([1-9])([歩香桂銀金角飛玉と杏圭全馬龍竜])(成|不成)?(打|\(([1-9])([1-9])\))', move)
        if not m:
            raise ValueError(f'unknown answer notation: {move}')
        file, rank, piece, promotion, how, origin_file, origin_rank = m.groups()
        to_square = file + chr(ord('a') + int(rank) - 1)
        if how == '打':
            result.append(kinds[piece] + '*' + to_square)
        else:
            result.append(origin_file + chr(ord('a') + int(origin_rank) - 1) + to_square + ('+' if promotion == '成' else ''))
    return result


def audit_line(sfen, moves):
    try:
        board = shogi.Board(sfen)
        if not moves or len(moves) % 2 != 1:
            return 'invalid_length'
        seen = {board.sfen().rsplit(' ', 1)[0]}
        for i, token in enumerate(moves):
            move = shogi.Move.from_usi(token)
            if not board.is_legal(move):
                return f'illegal_move_{i + 1}'
            board.push(move)
            position = board.sfen().rsplit(' ', 1)[0]
            if position in seen:
                return f'repetition_{i + 1}'
            seen.add(position)
            if i % 2 == 0 and not board.is_check():
                return f'noncheck_{i + 1}'
        return 'legal_mate_line' if board.is_checkmate() else 'not_mate'
    except Exception as exc:
        return 'validation_error:' + str(exc)


class Engine:
    def __init__(self, path, threads, hash_mib, solver):
        self.path, self.threads, self.hash_mib, self.solver = path, threads, hash_mib, solver
        self.process = None
        self.reader = None
        try:
            self.start()
        except BaseException:
            self.close()
            raise

    def start(self):
        self.close()
        self.process = subprocess.Popen([str(self.path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, bufsize=1)
        self.lines = queue.Queue()
        process, lines = self.process, self.lines
        def reader():
            for line in process.stdout:
                lines.put(line.rstrip())
            lines.put(None)
        self.reader = threading.Thread(target=reader, daemon=True)
        self.reader.start()
        self.send('usi')
        options = self.until('usiok', 60)
        if not any(line.startswith('option name SolverType type combo ')
                   and self.solver in line.split(' var ')[1:] for line in options):
            raise RuntimeError(f'engine does not advertise {self.solver} in SolverType')
        self.send(f'setoption name SolverType value {self.solver}')
        self.send(f'setoption name USI_Hash value {self.hash_mib}')
        self.send(f'setoption name Threads value {self.threads}')
        self.send('isready')
        ready = self.until('readyok', 60)
        if not any(line.startswith(SOLVER_READY_PREFIX[self.solver]) for line in ready):
            raise RuntimeError(f'engine did not activate {self.solver}')

    def close(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            try:
                self.process.stdin.write('quit\n')
                self.process.stdin.flush()
                self.process.wait(timeout=3)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
        # poll() also reaps an exited child; wait explicitly in every path.
        self.process.wait()
        if self.reader is not None:
            self.reader.join(timeout=5)
            self.reader = None
        if self.process.stdin:
            self.process.stdin.close()
        if self.process.stdout:
            self.process.stdout.close()
        self.process = None

    def send(self, command):
        self.process.stdin.write(command + '\n')
        self.process.stdin.flush()

    def until(self, prefix, timeout):
        lines = []
        deadline = time.monotonic() + timeout
        while True:
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise queue.Empty
                line = self.lines.get(timeout=remaining)
            except queue.Empty as exc:
                raise TimeoutError('no engine response; received: ' + repr(lines[-5:])) from exc
            if line is None:
                raise RuntimeError(f'engine exited {self.process.poll()}: {lines[-5:]}')
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def search(self, sfen, timeout_ms):
        self.send('position sfen ' + sfen)
        start = time.monotonic_ns()
        self.send(f'go mate {timeout_ms}')
        lines = self.until('checkmate ', timeout_ms / 1000 + 30)
        elapsed = time.monotonic_ns() - start
        result = lines[-1].split()[1:]
        if not result:
            return {'status': 'malformed', 'response': lines[-1], 'elapsed_ns': elapsed, 'lines': lines}
        status = result[0] if result[0] in ('none', 'nomate', 'timeout') else 'mate'
        # mateエンジンはcheckmateの直前に最終infoを出す。表示がなければ不明とする。
        node_counts = [int(match.group(1)) for line in lines if line.startswith('info ')
                       if (match := re.search(r'\bnodes (\d+)', line))]
        return {'status': status, 'moves': result if status == 'mate' else [],
                'nodes': node_counts[-1] if node_counts else None,
                'elapsed_ns': elapsed, 'lines': lines}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', type=Path)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path, help='new output directory')
    parser.add_argument('--timeout-ms', type=int, default=60000)
    parser.add_argument('--hash-mib', type=int, default=4096)
    parser.add_argument('--solver', choices=SOLVER_READY_PREFIX, default='GPSHistoryExperimental')
    parser.add_argument('--threads', type=int, nargs='+', default=[1, 4], help='thread counts to test')
    parser.add_argument('--include', nargs='+', help='measure only the given case IDs')
    parser.add_argument('--first-each', type=int, help='take this many files from each collection')
    args = parser.parse_args()
    if (args.output.exists() or args.timeout_ms <= 0 or args.hash_mib <= 0
            or any(t <= 0 for t in args.threads) or len(set(args.threads)) != len(args.threads)):
        parser.error('output must not exist; limits must be positive; thread counts must be unique')
    paths = sorted((args.input / 'tsumeshogi').glob('*/*.mal'))
    if args.first_each is not None:
        if args.first_each <= 0 or args.include:
            parser.error('--first-each must be positive and cannot be combined with --include')
        grouped = {}
        for p in paths:
            grouped.setdefault(p.parent.name, []).append(p)
        paths = [p for group in sorted(grouped) for p in grouped[group][:args.first_each]]
    if args.include:
        wanted = set(args.include)
        paths = [p for p in paths if p.stem in wanted]
        if {p.stem for p in paths} != wanted:
            parser.error('unknown case ID')
    answers = {}
    for line in (args.input / 'Kaitou.txt').read_bytes().decode('cp932').splitlines():
        fields = line.lstrip('#').split('\t')
        if fields[0].endswith('.mal'):
            answers[fields[0]] = {'reference': [v.strip() for v in fields[1:] if v.strip()],
                                  'first_moves': first_moves(fields[1:]), 'commented': line.startswith('#')}
    cases = []
    for p in paths:
        parsed = shogi.KIF.Parser.parse_str(p.read_bytes().decode('cp932'))[0]
        board = shogi.Board(parsed['sfen'])
        if parsed['moves'] or p.name not in answers:
            raise ValueError(f'unsupported input or missing answer: {p}')
        ref = answers[p.name]
        for token in ref['first_moves']:
            if not board.is_legal(shogi.Move.from_usi(token)):
                raise ValueError(f'illegal reference {p.name} {token}')
        cases.append({'id': p.stem, 'file': str(p), 'sfen': parsed['sfen'], **ref})
    args.output.mkdir(parents=True)
    (args.output / 'cases.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2) + '\n')
    metadata = {'engine': str(args.engine.resolve()), 'engine_sha256': hashlib.sha256(args.engine.read_bytes()).hexdigest(),
                'hash_mib': args.hash_mib, 'timeout_ms': args.timeout_ms, 'case_count': len(cases),
                'solver': args.solver,
                'threads': args.threads,
                'timing': 'wall time from go to checkmate; one engine process at a time; thread order alternates by problem',
                'validation': 'returned line legality and mate only; reference records first moves, not full proof'}
    (args.output / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    # SIGTERM / Ctrl-Cでもfinallyを通し、起動したエンジンを終了・回収する。
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    with (args.output / 'results.jsonl').open('w', encoding='utf-8', buffering=1) as output:
        for i, case in enumerate(cases):
            order = args.threads if i % 2 == 0 else list(reversed(args.threads))
            for threads in order:
                engine = None
                start = time.monotonic_ns()
                try:
                    engine = Engine(args.engine, threads, args.hash_mib, args.solver)
                    result = engine.search(case['sfen'], args.timeout_ms)
                except (BrokenPipeError, TimeoutError, RuntimeError) as exc:
                    result = {'status': 'engine_error', 'error': str(exc), 'moves': [],
                              'elapsed_ns': time.monotonic_ns() - start}
                finally:
                    if engine is not None:
                        engine.close()
                result.update({'id': case['id'], 'threads': threads, 'sfen': case['sfen'],
                              'reference': case['reference']})
                if result['status'] == 'mate':
                    result['line_validation'] = audit_line(case['sfen'], result['moves'])
                    result['reference_first_move'] = (result['moves'][0] in case['first_moves']
                                                      if case['first_moves'] else None)
                output.write(json.dumps(result, ensure_ascii=False) + '\n')
            print(f"{i + 1}/{len(cases)} {case['id']}", flush=True)


if __name__ == '__main__':
    main()
