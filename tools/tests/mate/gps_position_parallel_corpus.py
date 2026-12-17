"""Check returned lines from research GPS parallel solver, including one-king SFENs.

Usage: python3 tools/tests/mate/gps_position_parallel_corpus.py ENGINE POSITIONS --output RESULTS
POSITIONS contains one SFEN per line, optionally prefixed by a label and a tab.
Requires python-shogi. Runs one engine process and searches positions sequentially.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import shogi


def verify_line(sfen, moves):
    """Validate the supplied line, not the entire forced-mate proof."""
    board = shogi.Board(sfen)
    attack = board.turn
    seen = {board.sfen().rsplit(' ', 1)[0]}
    for token in moves:
        move = shogi.Move.from_usi(token)
        if not board.is_legal(move):
            return 'illegal move: ' + token
        attacking = board.turn == attack
        board.push(move)
        if attacking and not board.is_check():
            return 'non-checking attack: ' + token
        state = board.sfen().rsplit(' ', 1)[0]
        if state in seen:
            return 'repetition'
        seen.add(state)
    if len(moves) % 2 != 1 or not board.is_checkmate():
        return 'line does not end in mate'
    return 'verified line'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('positions', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--hash-mib', type=int, default=64)
    parser.add_argument('--nodes', type=int, default=0, help='total search-node limit; 0 means unlimited')
    parser.add_argument('--repeat', type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.threads <= 32 or args.hash_mib < 1 or args.nodes < 0 or args.repeat < 1:
        parser.error('threads must be 1..32, hash and repeat positive, nodes nonnegative')
    if args.positions.resolve() == args.output.resolve():
        parser.error('output must differ from input')
    positions = []
    for index, raw in enumerate(args.positions.read_text(encoding='utf-8').splitlines(), 1):
        if not raw.strip():
            continue
        label, sfen = raw.split('\t', 1) if '\t' in raw else (str(index), raw)
        sfen = sfen.strip()
        shogi.Board(sfen)  # Reject malformed input before starting the engine.
        positions.append((label, sfen))
    if not positions:
        parser.error('positions file is empty')

    process = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)

    def send(command):
        process.stdin.write(command + '\n')
        process.stdin.flush()

    def until(prefix):
        output = []
        for raw in process.stdout:
            line = raw.rstrip()
            output.append(line)
            if line.startswith(prefix):
                return output
        raise RuntimeError(f'engine exited ({process.poll()}): {output[-10:]}')

    failed = False
    try:
        send('usi')
        options = until('usiok')
        if not any('GPSPositionParallelExperimental' in line for line in options):
            raise RuntimeError('GPSPositionParallelExperimental requires a research build')
        send('setoption name SolverType value GPSPositionParallelExperimental')
        send(f'setoption name Threads value {args.threads}')
        send(f'setoption name USI_Hash value {args.hash_mib}')
        send('setoption name PvInterval value 0')
        send('isready')
        until('readyok')
        with args.output.open('w', encoding='utf-8') as output_file:
            for repetition in range(args.repeat):
                for label, sfen in positions:
                    send('position sfen ' + sfen)
                    send('go mate infinite' + (f' nodes {args.nodes}' if args.nodes else ''))
                    lines = until('checkmate ')
                    moves = lines[-1].split()[1:]
                    if not moves or moves[0] in ('none', 'nomate', 'timeout', 'notimplemented'):
                        status = moves[0] if moves else 'empty response'
                    else:
                        try:
                            status = verify_line(sfen, moves)
                        except (ValueError, IndexError, TypeError, AssertionError) as error:
                            status = 'invalid line: ' + str(error)
                    observed = [int(m.group(1)) for line in lines if (m := re.search(r'\bnodes (\d+)', line))]
                    if not observed:
                        status = 'missing node count'
                    elif args.nodes and max(observed) > args.nodes:
                        status = 'node limit exceeded'
                    if status not in ('verified line', 'none', 'nomate', 'timeout'):
                        failed = True
                    record = dict(label=label, sfen=sfen, repetition=repetition + 1, threads=args.threads,
                                  status=status, nodes=observed[-1] if observed else None, moves=moves,
                                  diagnostics=[line for line in lines if line.startswith('info string')])
                    output_file.write(json.dumps(record, ensure_ascii=False) + '\n')
                    output_file.flush()
                    print(label, repetition + 1, status, record['nodes'], flush=True)
    finally:
        if process.poll() is None:
            try:
                send('quit')
            except (BrokenPipeError, OSError):
                pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
