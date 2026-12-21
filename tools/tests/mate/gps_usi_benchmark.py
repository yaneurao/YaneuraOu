"""Measure USI mate solving without running a verifier in the timed section.

Example: python3 tools/tests/mate/gps_usi_benchmark.py ENGINE POSITIONS.sfen OUTPUT_DIR --solver GPSdfpn --count 10000 --expected-plies 7
The output directory must not exist. Solution-line legality is checked after timing; it is not a proof of all responses.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import queue
import re
import subprocess
import threading
import time

import cshogi


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def audit(sfen, moves):
    board = cshogi.Board(sfen)
    if not board.is_ok() or not moves or len(moves) % 2 != 1:
        return False
    attacker = board.turn
    seen = Counter([board.sfen().rsplit(' ', 1)[0]])
    for text in moves:
        try:
            move = board.move_from_usi(text)
        except (ValueError, RuntimeError):
            return False
        if not board.is_legal(move):
            return False
        attacking = board.turn == attacker
        board.push(move)
        seen[board.sfen().rsplit(' ', 1)[0]] += 1
        if (attacking and not board.is_check()) or seen[board.sfen().rsplit(' ', 1)[0]] >= 4:
            return False
    return board.is_check() and not any(board.legal_moves)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', type=Path)
    parser.add_argument('positions', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--solver', required=True,
                        choices=('32bitNodeSolver', '64bitNodeSolver', 'GPSHistoryExperimental',
                                 'GPSdfpn', 'TanukiMate'))
    parser.add_argument('--count', type=int, default=10000)
    parser.add_argument('--hash-mib', type=int, default=4096)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--timeout-ms', type=int, default=30000)
    parser.add_argument('--nodes', type=int, default=0, help='0 leaves the node count unrestricted')
    parser.add_argument('--depth', type=int, default=0, help='send go mate depth N (0 leaves depth unrestricted)')
    parser.add_argument('--expected-plies', type=int, default=0, help='problem-file label; 0 omits length statistics')
    parser.add_argument('--cpu', type=int, help='pin the engine process to this Linux CPU')
    args = parser.parse_args()
    if min(args.count, args.hash_mib, args.timeout_ms, args.threads) < 1 or min(args.warmup, args.nodes, args.expected_plies, args.depth) < 0:
        parser.error('invalid limit')
    if args.depth and args.solver == 'TanukiMate':
        parser.error('TanukiMate ignores depth limits')
    if args.output.exists():
        parser.error('output directory already exists')
    if args.cpu is not None and (not hasattr(os, 'sched_setaffinity') or args.cpu not in os.sched_getaffinity(0)):
        parser.error('requested CPU affinity is unavailable')
    positions = [line.strip() for line in args.positions.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(positions) < args.count:
        raise ValueError('not enough positions')
    positions = positions[:args.count]
    if any(not cshogi.Board(sfen).is_ok() for sfen in positions):
        raise ValueError('all positions must be legal two-king SFENs')
    args.output.mkdir(parents=True)
    affinity = (lambda: os.sched_setaffinity(0, {args.cpu})) if args.cpu is not None else None
    process = None
    messages = None

    def reader(engine_process, output_queue):
        for line in engine_process.stdout:
            output_queue.put(line.rstrip())
        output_queue.put(None)

    def send(command):
        process.stdin.write(command + '\n')
        process.stdin.flush()

    def until(prefix, timeout=60):
        lines = []
        while True:
            line = messages.get(timeout=timeout)
            if line is None:
                raise RuntimeError(f'engine exited: {lines[-10:]}')
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def search(sfen):
        send('position sfen ' + sfen)
        nodes = f' nodes {args.nodes}' if args.nodes else ''
        depth = f' depth {args.depth}' if args.depth else ''
        send(f'go mate {args.timeout_ms}' + nodes + depth)
        lines = until('checkmate ', max(60, args.timeout_ms / 1000 + 30))
        moves = lines[-1].split()[1:]
        status = moves[0] if moves in (['none'], ['nomate'], ['timeout']) else 'mate'
        node_matches = [m for line in lines if re.match(r'info\s+time\s+', line)
                        if (m := re.search(r'\bnodes (\d+)', line))]
        if not node_matches:
            node_matches = [m for line in lines if (m := re.search(r'\bnodes_searched (\d+)', line))]
        diagnostics = [line.removeprefix('info string ').replace('\t', ' ') for line in lines
                       if line.startswith('info string ')]
        return (status, moves if status == 'mate' else [], int(node_matches[-1].group(1)) if node_matches else -1,
                ' | '.join(diagnostics) if diagnostics else '-')

    def start_engine():
        nonlocal process, messages
        messages = queue.Queue()
        process = subprocess.Popen([str(args.engine)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1, preexec_fn=affinity)
        threading.Thread(target=reader, args=(process, messages), daemon=True).start()
        send('usi')
        advertised = until('usiok')
        if args.solver == 'TanukiMate':
            if not any(line.lower().startswith('id name ') and 'tanuki' in line.lower() for line in advertised):
                raise RuntimeError('selected TanukiMate but the executable is not a tanuki mate engine')
        elif not any(line.startswith('option name SolverType ') and f' var {args.solver}' in line
                     for line in advertised):
            raise RuntimeError(f'engine does not advertise solver {args.solver}')
        for option in (f'Threads value {args.threads}', f'USI_Hash value {args.hash_mib}'):
            send('setoption name ' + option)
        if args.solver != 'TanukiMate':
            send('setoption name SolverType value ' + args.solver)
        send('isready')
        until('readyok')

    results = []
    try:
        start_engine()
        for sfen in positions[:min(args.warmup, len(positions))]:
            search(sfen)
        # ウォームアップで残った置換表を消してから本計測する。
        send('isready')
        until('readyok')
        start = time.perf_counter_ns()
        with (args.output / 'results.tsv').open('w', encoding='utf-8') as output, \
             (args.output / 'problems.tsv').open('w', encoding='utf-8') as problems:
            for index, sfen in enumerate(positions, 1):
                before = time.perf_counter_ns()
                restart = False
                try:
                    status, moves, nodes, diagnostics = search(sfen)
                except (RuntimeError, BrokenPipeError, queue.Empty) as error:
                    status = 'crash' if process.poll() is not None else 'unresponsive'
                    moves, nodes = [], -1
                    diagnostics = str(error).replace('\t', ' ').replace('\n', ' ') or status
                    restart = True
                elapsed = time.perf_counter_ns() - before
                results.append((status, moves, nodes, elapsed))
                output.write(f'{index}\t{status}\t{elapsed}\t{nodes}\t{" ".join(moves) or "-"}\t{diagnostics}\n')
                if status != 'mate':
                    problems.write(f'{index}\t{status}\t{sfen}\t{diagnostics}\n')
                    problems.flush()
                if restart:
                    if process.poll() is None: process.kill()
                    process.wait(timeout=10)
                    start_engine()
                if index % 1000 == 0:
                    output.flush()
                    print(f'{args.solver} ({args.threads} threads): {index}/{len(positions)}', flush=True)
        elapsed_total = time.perf_counter_ns() - start
        send('quit')
        if process.wait(timeout=10):
            raise RuntimeError('engine exited with an error')
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=10)
    counts = Counter(status for status, _, _, _ in results)
    lengths = Counter(len(moves) for status, moves, _, _ in results if status == 'mate')
    invalid = [i for i, (sfen, (status, moves, _, _)) in enumerate(zip(positions, results), 1)
               if status == 'mate' and ((args.depth and len(moves) > args.depth) or not audit(sfen, moves))]
    if invalid:
        with (args.output / 'problems.tsv').open('a', encoding='utf-8') as problems:
            for index in invalid:
                problems.write(f'{index}\tinvalid-line\t{positions[index - 1]}\t{" ".join(results[index - 1][1])}\n')
    summary = {'solver': args.solver, 'engine': str(args.engine), 'engine_sha256': sha256(args.engine),
               'positions': str(args.positions), 'positions_sha256': sha256(args.positions),
               'count': len(positions), 'hash_mib': args.hash_mib, 'threads': args.threads, 'cpu': args.cpu,
               'warmup': min(args.warmup, len(positions)), 'timeout_ms': args.timeout_ms, 'nodes_limit': args.nodes,
               'depth_limit': args.depth, 'expected_plies': args.expected_plies, 'elapsed_ns': elapsed_total, 'statuses': dict(counts),
               'nodes_reported': sum(max(nodes, 0) for _, _, nodes, _ in results),
               'missing_node_counts': sum(nodes < 0 for _, _, nodes, _ in results),
               'mate_line_lengths': dict(sorted(lengths.items())), 'invalid_lines': invalid,
               'platform': platform.platform(), 'machine': platform.machine(),
               'depth_note': 'GPS solvers are bounded by MAX_PLY and available position-history capacity'}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'{args.solver}: {len(results)} positions, {dict(counts)}, {elapsed_total / 1e9:.3f}s, '
          f'invalid lines {len(invalid)}', flush=True)
    if invalid:
        raise SystemExit('invalid mate line found')


if __name__ == '__main__':
    main()
