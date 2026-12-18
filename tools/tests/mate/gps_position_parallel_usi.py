"""USI smoke test for GPSPositionParallelExperimental (research builds only).

Usage: python3 tools/tests/mate/gps_position_parallel_usi.py /path/to/engine
Requires cshogi for independent mate-line validation.
"""
import queue
import re
import subprocess
import sys
import threading

from gps_public_corpus import validate
from gps_position_parallel_corpus import verify_line

engine = subprocess.Popen([sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1)
lines = queue.Queue()


def read_lines():
    for line in engine.stdout:
        lines.put(line.strip())
    lines.put(None)


reader = threading.Thread(target=read_lines, daemon=True)
reader.start()


def send(command):
    engine.stdin.write(command + '\n')
    engine.stdin.flush()


def until(prefix, timeout=60):
    result = []
    while True:
        line = lines.get(timeout=timeout)
        if line is None:
            raise AssertionError(f'engine exited: {result[-10:]}')
        result.append(line)
        if line.startswith(prefix):
            return result


def nodes(output):
    return [int(m.group(1)) for line in output if (m := re.search(r'\bnodes (\d+)', line))]


try:
    send('usi')
    options = until('usiok')
    if not any('GPSPositionParallelExperimental' in line for line in options):
        raise AssertionError('research solver option is unavailable')
    send('setoption name SolverType value GPSPositionParallelExperimental')
    send('setoption name USI_Hash value 8')
    send('setoption name PvInterval value 1')
    positions = (
        ('4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1', 1),
        ('8k/9/6G2/9/4B4/9/9/9/K8 b - 1', 3),
    )
    for count in (1, 4, 16):
        send(f'setoption name Threads value {count}')
        send('isready')
        until('readyok')
        for sfen, depth in positions:
            for _ in range(3):
                send('position sfen ' + sfen)
                send(f'go mate 10000 nodes 10000 depth {depth}')
                output = until('checkmate ')
                moves = output[-1].split()[1:]
                observed = nodes(output)
                if not moves or moves[0] in ('none', 'timeout', 'nomate'):
                    raise AssertionError((count, sfen, output))
                if validate(sfen, moves, depth, 100000) != 'verified':
                    raise AssertionError((count, sfen, output))
                if not observed or max(observed) > 10000:
                    raise AssertionError((count, 'nodes', output))
        send('position sfen ' + positions[1][0])
        send('go mate 10000 nodes 1 depth 3')
        output = until('checkmate ')
        if output[-1] != 'checkmate none' or not nodes(output) or max(nodes(output)) > 1:
            raise AssertionError((count, 'node limit', output))
        send('position sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1')
        send('go mate 10000 nodes 10000')
        output = until('checkmate ')
        if output[-1] != 'checkmate nomate':
            raise AssertionError((count, 'no mate', output))
        send('position startpos moves 7g7f')
        send('go mate 10000 nodes 10000')
        output = until('checkmate ')
        if output[-1] != 'checkmate none' or not any('prior history is unsupported' in line for line in output):
            raise AssertionError((count, 'history', output))
        send('position startpos')
        send('go mate infinite')
        send('stop')
        until('checkmate ')
        # 進捗を受け取った後の停止と、その後の再探索も確認する。
        send('position sfen ln3+P1+PK/1rk4+B1/3p1+L1+S1/p1p2p1+B1/3+r3s1/7s1/4p1+n+pp/+p3+n2p+p/1+p3+p+p+p+p b 2GN2L2gsp 1')
        send('go mate infinite')
        progress = []
        while True:
            line = lines.get(timeout=60)
            if line is None or line.startswith('checkmate '):
                raise AssertionError((count, 'no live progress', progress, line))
            progress.append(line)
            if line.startswith('info time ') and nodes([line]) and nodes([line])[-1] >= 100:
                usage = re.search(r'\bhashfull (\d+)', line)
                if usage and 0 < int(usage.group(1)) <= 1000:
                    break
        send('stop')
        until('checkmate ')
        send('position sfen ' + positions[0][0])
        send('go mate 10000 nodes 10000 depth 1')
        output = until('checkmate ')
        moves = output[-1].split()[1:]
        if not moves or validate(positions[0][0], moves, 1, 100000) != 'verified':
            raise AssertionError((count, 'restart', output))
    # 同じプロセスで公開ソルバーと往復し、プール破棄・再作成も確認する。
    for solver in ('GPSHistoryExperimental', 'GPSPositionParallelExperimental'):
        send('setoption name SolverType value ' + solver)
        send('isready')
        until('readyok')
        send('position sfen ' + positions[0][0])
        send('go mate 10000 nodes 10000 depth 1')
        output = until('checkmate ')
        moves = output[-1].split()[1:]
        if not moves or validate(positions[0][0], moves, 1, 100000) != 'verified':
            raise AssertionError((solver, 'solver switch', output))
    # This position needs more than the former 100,000-node proof traversal
    # limit. No timeout is imposed on the unlimited search by this test.
    hard = '5g1ks/2l1s1p1p/3N1p3/4P1G1L/5N1p1/4G1N1+p/+B3+R3B/1R7/5L2L b N2P1g2s10p 1'
    send('setoption name Threads value 1')
    send('setoption name USI_Hash value 4096')
    send('isready')
    until('readyok')
    send('position sfen ' + hard)
    send('go mate infinite')
    output = until('checkmate ', None)
    moves = output[-1].split()[1:]
    if not moves or moves[0] in ('none', 'nomate', 'timeout') or verify_line(hard, moves) != 'verified line':
        raise AssertionError(('unlimited proof traversal', output[-5:]))
    # A fixed proof graph can finish within this shared node budget where
    # the former full-tree reconstruction exhausted it. One worker makes
    # the search order deterministic; the returned line is still checked.
    bounded = '3s5/2k1p4/2B2p3/+R1P3lp1/1B+P+p5/3SP2Sg/3g1P2p/2S1N3N/5R1G1 b 1g2n3l9p 1'
    send('position sfen ' + bounded)
    send('go mate infinite nodes 200000')
    output = until('checkmate ', None)
    moves = output[-1].split()[1:]
    observed = nodes(output)
    if (not moves or moves[0] in ('none', 'nomate', 'timeout')
            or verify_line(bounded, moves) != 'verified line'
            or not observed or max(observed) > 200000):
        raise AssertionError(('bounded proof graph', output[-5:]))
    print('GPS position parallel USI smoke passed')
finally:
    if engine.poll() is None:
        try:
            send('quit')
        except (BrokenPipeError, OSError):
            pass
    try:
        engine.wait(timeout=10)
    except subprocess.TimeoutExpired:
        engine.kill()
        engine.wait()
    reader.join(timeout=10)
