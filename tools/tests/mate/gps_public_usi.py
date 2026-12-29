"""Exercise public SolverType switching, current-position search and GPS mate output.

Usage: python3 tools/tests/mate/gps_public_usi.py MATE_ENGINE
Requires cshogi and a YANEURAOU_MATE_ENGINE build.
"""
from pathlib import Path
import queue
import subprocess
import sys
import threading

import cshogi


def main():
    engine, = sys.argv[1:]
    process = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    output = queue.Queue()

    def reader():
        for line in process.stdout:
            output.put(line.rstrip())
        output.put(None)

    threading.Thread(target=reader, daemon=True).start()

    def send(text):
        process.stdin.write(text + '\n')
        process.stdin.flush()

    def until(prefix):
        lines = []
        while True:
            line = output.get(timeout=60)
            if line is None:
                raise RuntimeError(f'engine exited: {lines[-10:]}')
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def select(name):
        send('setoption name SolverType value ' + name)
        send('isready')
        lines = until('readyok')
        if name == 'GPSdfpn' and not any('USI_Hash limits GPS table arenas' in s for s in lines):
            raise AssertionError(f'GPS position table was not configured: {lines}')

    def mate(position):
        board = cshogi.Board(position)
        send('position sfen ' + position)
        send('go mate 10000 depth 1')
        result = until('checkmate ')[-1].split()[1:]
        if len(result) != 1 or result[0] in ('none', 'nomate', 'timeout'):
            raise AssertionError(f'expected one-ply mate: {result}')
        move = board.move_from_usi(result[0])
        if not board.is_legal(move):
            raise AssertionError(f'illegal result: {result}')
        board.push(move)
        if not board.is_check() or any(board.legal_moves):
            raise AssertionError(f'not mate: {result}')
        return result[0]

    try:
        send('usi')
        lines = until('usiok')
        solver = [line for line in lines if line.startswith('option name SolverType ')]
        if len(solver) != 1 or solver[0].split(' var ')[1:] != [
                '32bitNodeSolver', '64bitNodeSolver', 'GPSdfpn']:
            raise AssertionError(f'unexpected public solver choices: {solver}')
        if not solver[0].startswith('option name SolverType type combo default GPSdfpn var '):
            raise AssertionError(f'unexpected solver default: {solver}')
        if 'option name MateGoal type combo default AnyMate var AnyMate var OptimalLine var IntendedLine' not in lines:
            raise AssertionError('unexpected mate goal default')
        send('setoption name USI_Hash value 8')
        send('setoption name Threads value 1')
        simple = '4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1'
        # Exercise the actual default before sending a SolverType option.
        send('isready')
        if not any('USI_Hash limits GPS table arenas' in line for line in until('readyok')):
            raise AssertionError('default GPSdfpn table was not configured')
        mate(simple)
        select('32bitNodeSolver')
        mate(simple)
        send('setoption name Threads value 4')
        select('GPSdfpn')
        mate(simple)
        select('64bitNodeSolver')
        mate(simple)
        select('GPSdfpn')
        mate(simple)
        history = (Path(__file__).parent / 'data' / 'gps_history_sensitive_118.moves').read_text().split()
        if len(history) != 118:
            raise AssertionError('invalid history fixture')
        board = cshogi.Board()
        for token in history[:100]:
            board.push_usi(token)
        # Black obtains the mating gold by capturing on 4b.
        capture_line = 'sfen ' + board.sfen() + ' moves ' + ' '.join(history[100:])
        for token in history[100:]:
            board.push_usi(token)
        # A repetition before the root does not invalidate the current puzzle.
        for goal in ('OptimalLine', 'AnyMate'):
            send('setoption name MateGoal value ' + goal)
            expected = mate(board.sfen())
            if expected != 'G*4b':
                raise AssertionError((goal, expected))
            for position in ('startpos moves ' + ' '.join(history), capture_line,
                             'sfen ' + board.sfen() + ' moves pass pass'):
                send('position ' + position)
                send('go mate 10000 depth 1')
                response = until('checkmate ')
                if response[-1] != 'checkmate ' + expected:
                    raise AssertionError((goal, position, response))
        send('position sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1')
        send('go mate 10000 depth 1')
        if until('checkmate ')[-1] != 'checkmate none':
            raise AssertionError('bounded refutation was reported as unbounded nomate')
        send('position sfen ' + simple)
        send('go mate 10000 nodes 1 depth 1')
        if until('checkmate ')[-1] != 'checkmate none':
            raise AssertionError('node-limited search returned a completed result')
        send('position startpos')
        send('go mate 10000 depth 19')
        send('stop')
        until('checkmate ')
        send('position sfen 4k4/9/9/9/9/9/9/9/4K4 b 2R2B4G4S4N4L18P 1')
        send('go mate 10000 depth 19')
        select('32bitNodeSolver')
        select('GPSdfpn')
        mate(simple)
        send('quit')
        if process.wait(timeout=10):
            raise RuntimeError('engine exited with an error')
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
    print('public solver choices, table switching, SFEN and moves from startpos: passed')


if __name__ == '__main__':
    main()
