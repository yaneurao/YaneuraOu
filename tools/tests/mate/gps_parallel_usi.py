"""Check parallel GPS mate results, global node limit, and stop/restart via USI."""
import queue
import re
import subprocess
import sys
import threading

from gps_public_corpus import validate

ENGINE = sys.argv[1]
POSITIONS = (
    ('4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1', 1),
    ('8k/9/6G2/9/4B4/9/9/9/K8 b - 1', 3),
)
# These positions require more than the serial pilot's 512 nodes and therefore
# exercise concurrent workers. A failed restart experiment left some unresolved.
PARALLEL_POSITIONS = (
    '9/1r6l/3pk2g1/1+bP1nN1g1/5p1pp/KP7/1G7/4s4/1+l5RL w BG2S2NLPs11p 138',
    'ln6l/2kg1+P3/p1bpNp1G1/1Sp1p2pp/1P4g2/P8/NsP+n1+s+pPP/2bS4R/L3G1K1L w R4p 126',
    'lr5nl/2p3gk1/9/p1PgppPP1/3PS1+b1p/1p1s1B3/PP3PN1P/3K1G3/LN3S1+r1 w GN2Psl2p 112',
)
p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, bufsize=1)
lines = queue.Queue()
def reader():
    for line in p.stdout:
        lines.put(line.strip())
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
def send(command):
    p.stdin.write(command + '\n')
    p.stdin.flush()
def until(prefix):
    result = []
    while True:
        line = lines.get(timeout=60)
        if line is None:
            raise AssertionError(f'engine exited: {result[-10:]}')
        result.append(line)
        if line.startswith(prefix):
            return result
try:
    send('usi')
    if not any('GPSHistoryExperimental' in line for line in until('usiok')):
        raise RuntimeError('GPSHistoryExperimental needs GPS_DFPN_RESEARCH_OPTIONS')
    send('setoption name SolverType value GPSHistoryExperimental')
    send('setoption name USI_Hash value 8')
    # The public GPSdfpn solver ignores pre-root history. Check that the
    # history solver still handles this history-sensitive one-ply mate.
    from pathlib import Path
    history = (Path(__file__).parent / 'data' / 'gps_history_sensitive_118.moves').read_text().split()
    send('setoption name Threads value 1')
    send('isready')
    until('readyok')
    send('position startpos moves ' + ' '.join(history))
    send('go mate 10000 depth 1')
    if until('checkmate ')[-1] != 'checkmate G*4b':
        raise AssertionError('history-sensitive mate differs')
    for threads in (1, 2, 4):
        send(f'setoption name Threads value {threads}')
        send('isready')
        until('readyok')
        for _ in range(5):
            for sfen, depth in POSITIONS:
                send('position sfen ' + sfen)
                send(f'go mate 10000 nodes 10000 depth {depth}')
                result = until('checkmate ')
                moves = result[-1].split()[1:]
                if not moves or moves[0] in ('none', 'timeout', 'nomate'):
                    raise AssertionError((threads, sfen, result))
                if validate(sfen, moves, depth, 100000) != 'verified':
                    raise AssertionError((threads, sfen, result))
                counts = [int(m.group(1)) for line in result if (m := re.search(r'\bnodes (\d+)', line))]
                if not counts or max(counts) > 10000:
                    raise AssertionError((threads, 'node limit', result))
        send('position sfen ' + POSITIONS[1][0])
        send('go mate 10000 nodes 1 depth 3')
        result = until('checkmate ')
        counts = [int(m.group(1)) for line in result if (m := re.search(r'\bnodes (\d+)', line))]
        if result[-1] != 'checkmate none' or not counts or max(counts) > 1:
            raise AssertionError((threads, 'one-node limit', result))
        send('position startpos')
        send('go mate 10000 depth 19')
        send('stop')
        until('checkmate ')
    # 単一スレッドでは完了に必要な予算の直前と直後を調べる。
    # 並列探索は実行ごとに探索順が変わるため、完了の可否ではなく上限と手順を検証する。
    boundary = '5g2l/1+S7/l1p1+bp1k1/6p1p/Pp1P1N3/K1PS5/1PN1P1P1P/1bG1G4/R6N1 b GSN4Prs2l2p 141'
    send('setoption name USI_Hash value 64')
    for threads in (1, 2, 4, 8):
        send(f'setoption name Threads value {threads}')
        send('isready')
        until('readyok')
        send('position sfen ' + boundary)
        send('go mate 10000 nodes 10000')
        baseline = until('checkmate ')
        baseline_moves = baseline[-1].split()[1:]
        baseline_counts = [int(m.group(1)) for line in baseline if (m := re.search(r'\bnodes (\d+)', line))]
        if (not baseline_moves or baseline_moves[0] in ('none', 'timeout', 'nomate')
                or not baseline_counts or baseline_counts[-1] < 2
                or validate(boundary, baseline_moves, 7, 1000000) != 'verified'):
            raise AssertionError(('boundary baseline', threads, baseline))
        budget = baseline_counts[-1]
        send('position sfen ' + boundary)
        send(f'go mate 10000 nodes {budget - 1}')
        short = until('checkmate ')
        short_counts = [int(m.group(1)) for line in short if (m := re.search(r'\bnodes (\d+)', line))]
        if not short_counts or max(short_counts) > budget - 1:
            raise AssertionError(('budget below completed search', threads, short))
        if short[-1] != 'checkmate none':
            short_moves = short[-1].split()[1:]
            if threads == 1 or not short_moves or short_moves[0] in ('timeout', 'nomate') \
                    or validate(boundary, short_moves, 7, 1000000) != 'verified':
                raise AssertionError(('budget below completed search', threads, short))
        send('position sfen ' + boundary)
        send(f'go mate 10000 nodes {budget}')
        result = until('checkmate ')
        moves = result[-1].split()[1:]
        counts = [int(m.group(1)) for line in result if (m := re.search(r'\bnodes (\d+)', line))]
        if not counts or max(counts) > budget or not moves or moves[0] in ('timeout', 'nomate'):
            raise AssertionError(('completed search budget', threads, result))
        if moves == ['none']:
            if threads == 1:
                raise AssertionError(('completed search budget', threads, result))
        elif validate(boundary, moves, 7, 1000000) != 'verified':
            raise AssertionError(('pilot proof invalid', threads, result))
    send('setoption name USI_Hash value 64')
    send('setoption name Threads value 4')
    send('isready')
    until('readyok')
    for sfen in PARALLEL_POSITIONS:
        send('position sfen ' + sfen)
        send('go mate 30000 nodes 2000000 depth 7')
        result = until('checkmate ')
        moves = result[-1].split()[1:]
        if not moves or moves[0] in ('none', 'timeout', 'nomate'):
            raise AssertionError(('parallel hard position unresolved', sfen, result))
        if validate(sfen, moves, 7, 1000000) != 'verified':
            raise AssertionError(('parallel hard position invalid', sfen, result))
    send('quit')
    if p.wait(timeout=10):
        raise AssertionError('engine failed')
finally:
    if p.poll() is None:
        p.kill()
        p.wait()
print('parallel GPS: 1/2/4/8 threads, verified mates, node limits, stop/restart passed')
