"""Study bounded shallow retries after obtaining a mating witness via USI.

This is a comparison tool, not a solver: each retry starts a new search and
unknown shallow results are never treated as proofs of no mate.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import threading

import cshogi

from gps_compare_mate_lines import legal_line
from gps_shortest_five_verify import legal_move


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', type=Path)
    parser.add_argument('corpus', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--history-tsv', action='store_true',
                        help='read initial SFEN and a legal move history separated by a tab')
    parser.add_argument('--nodes', type=int, default=1000000)
    parser.add_argument('--initial-nodes', type=int, help='initial search cap; defaults to the total budget')
    parser.add_argument('--retry-nodes', type=int, default=50000)
    parser.add_argument('--late-retry-nodes', type=int, help='retry cap from --late-depth onward')
    parser.add_argument('--late-depth', type=int, default=11)
    parser.add_argument('--late-max-depth', type=int, help='last depth to use --late-retry-nodes')
    parser.add_argument('--depth', type=int, default=21)
    parser.add_argument('--hash-mb', type=int, default=32)
    parser.add_argument('--tree-nodes', type=int, default=500000)
    parser.add_argument('--mate-ms', type=int, default=30000)
    parser.add_argument('--watchdog-seconds', type=int, default=300)
    args = parser.parse_args()
    if (min(args.nodes, args.retry_nodes, args.late_depth, args.depth, args.hash_mb, args.tree_nodes,
            args.mate_ms, args.watchdog_seconds) < 1
            or any(value is not None and value < 1
                   for value in (args.initial_nodes, args.late_retry_nodes, args.late_max_depth))):
        parser.error('all limits must be positive')
    if args.late_max_depth is not None and args.late_max_depth < args.late_depth:
        parser.error('late-max-depth must not be less than late-depth')
    initial_nodes = args.nodes if args.initial_nodes is None else min(args.initial_nodes, args.nodes)
    rows = args.corpus.read_text().splitlines()
    if not rows or any(not row.strip() for row in rows) or args.output.exists():
        parser.error('corpus must be nonempty and output must not already exist')
    positions = []
    for index, row in enumerate(rows, 1):
        if args.history_tsv:
            fields = row.split('\t')
            if len(fields) != 2:
                parser.error(f'line {index}: expected SFEN and move history')
            sfen, history = fields
            board = cshogi.Board(sfen)
            if not board.is_ok():
                parser.error(f'line {index}: invalid initial position')
            moves = history.split()
            for token in moves:
                move = legal_move(board, token)
                if move is None:
                    parser.error(f'line {index}: illegal history move {token}')
                board.push(move)
            positions.append(('sfen ' + sfen + (' moves ' + ' '.join(moves) if moves else ''), board.sfen()))
        else:
            positions.append(('sfen ' + row, row))
    engine = subprocess.Popen([str(args.engine)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(args.watchdog_seconds, engine.kill)
    watchdog.start()

    def send(line):
        engine.stdin.write(line + '\n')
        engine.stdin.flush()

    def read_until(prefix):
        lines = []
        for line in engine.stdout:
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines
        raise RuntimeError('engine exited while waiting for ' + prefix)

    def search(position, root_sfen, goal, depth, nodes):
        send('setoption name HistoryDfpnGoal value ' + goal)
        send('position ' + position)
        send(f'go mate {args.mate_ms} nodes {nodes} depth {depth}')
        lines = read_until('checkmate ')
        counts = [int(m.group(1)) for line in lines
                  if (m := re.match(r'info time \d+ nodes (\d+)', line))]
        if not counts or counts[-1] > nodes:
            raise RuntimeError('missing node count or exceeded node limit')
        result = lines[-1][len('checkmate '):]
        if result not in ('none', 'timeout', 'nomate') and not legal_line(root_sfen, result.split()):
            raise RuntimeError('engine returned an illegal witness')
        return {'goal': goal, 'depth': depth, 'limit': nodes, 'nodes': counts[-1], 'result': result}

    try:
        send('usi')
        options = read_until('usiok')
        for name in ('SolverType', 'HistoryDfpnGoal', 'HistoryDfpnTreeNodes'):
            if not any(line.startswith('option name ' + name + ' type ') for line in options):
                raise RuntimeError('missing option ' + name)
        for option in (f'USI_Hash value {args.hash_mb}', 'Threads value 1',
                       'SolverType value HistoryDfpnFrontierSfenExperimental',
                       f'HistoryDfpnTreeNodes value {args.tree_nodes}'):
            send('setoption name ' + option)
        send('isready')
        read_until('readyok')
        results = []
        for index, (position, root_sfen) in enumerate(positions, 1):
            steps = [search(position, root_sfen, 'AnyMate', args.depth, initial_nodes)]
            used = steps[0]['nodes']
            best = steps[0]['result']
            optimal = None
            attempted_optimal = False
            if best not in ('none', 'timeout', 'nomate'):
                for depth in range(1, min(args.depth, len(best.split())) + 1, 2):
                    if used >= args.nodes:
                        break
                    retry_limit = (args.late_retry_nodes if args.late_retry_nodes is not None
                                   and depth >= args.late_depth
                                   and (args.late_max_depth is None or depth <= args.late_max_depth)
                                   else args.retry_nodes)
                    step = search(position, root_sfen, 'AnyMate', depth, min(retry_limit, args.nodes - used))
                    steps.append(step)
                    used += step['nodes']
                    if step['result'] in ('none', 'timeout', 'nomate'):
                        continue
                    if len(step['result'].split()) < len(best.split()):
                        best = step['result']
                    if used < args.nodes:
                        step = search(position, root_sfen, 'OptimalLine', depth, args.nodes - used)
                        attempted_optimal = True
                        steps.append(step)
                        used += step['nodes']
                        if step['result'] not in ('none', 'timeout', 'nomate'):
                            optimal = step['result']
                    break
                # 浅い探索がすべて未確定でも、確保済みの手順を上限に最善性を確認する。
                if not attempted_optimal and used < args.nodes:
                    step = search(position, root_sfen, 'OptimalLine', len(best.split()), args.nodes - used)
                    steps.append(step)
                    used += step['nodes']
                    if step['result'] not in ('none', 'timeout', 'nomate'):
                        optimal = step['result']
            results.append({'line': index, 'nodes': used, 'witness': best, 'optimal': optimal, 'steps': steps})
        send('quit')
        if engine.wait(timeout=5) != 0:
            raise RuntimeError('engine exited with an error')
        args.output.write_text(''.join(json.dumps(record) + '\n' for record in results))
    finally:
        watchdog.cancel()
        if engine.poll() is None:
            engine.kill()
            engine.wait()


if __name__ == '__main__':
    main()
