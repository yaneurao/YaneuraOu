"""USI smoke test for GPSdfpn.

Usage: python3 tools/tests/mate/gps_position_parallel_usi.py /path/to/engine
Requires cshogi for independent mate-line validation.
"""
import queue
import re
import subprocess
import sys
import threading

from gps_public_corpus import validate
from gps_verify_selected_mate import NoRepeatedPosition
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
    if not any('GPSdfpn' in line for line in options):
        raise AssertionError('position solver option is unavailable')
    if 'option name MateGoal type combo default AnyMate var AnyMate var OptimalLine var IntendedLine' not in options:
        raise AssertionError(('MateGoal', options))
    send('setoption name SolverType value GPSdfpn')
    send('setoption name PvInterval value 1')
    positions = (
        ('4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1', 1),
        ('8k/9/6G2/9/4B4/9/9/9/K8 b - 1', 3),
    )
    # AnyMate can give a 13-ply answer here. Prove the minimax length at
    # every prefix independently, including the longest defensive reply.
    seven = 'lnsgk2+Pl/6+N2/p1pp2p1p/4p2R1/9/2P3P2/P2PPPN1P/4s1g1K/L4+r2L w 2B2SN4P2g 56'
    send('setoption name MateGoal value OptimalLine')
    send('setoption name Threads value 1')
    send('setoption name USI_Hash value 8')
    send('isready')
    until('readyok')

    def solve(sfen, limits=''):
        send('position sfen ' + sfen)
        send('go mate infinite' + limits)
        return until('checkmate ')

    for sfen, length in (positions[0], ('ln1gkg1nl/6+P2/2sppps1p/2p3p2/p8/P1P1P3P/2NP1PP2/3s1KSR1/L1+b2G1NL w R2Pbgp 42', 3), (seven, 7)):
        result = solve(sfen)
        moves = result[-1].split()[1:]
        if len(moves) != length or NoRepeatedPosition(sfen, [], 1000000, fast=False).verify(moves) != 'exact':
            raise AssertionError(('optimal line', result))
    budget = nodes(result)[-1]
    for limits in (' depth 6', f' nodes {budget - 1}'):
        limited = solve(seven, limits)
        if limited[-1] != 'checkmate none' or ('nodes' in limits and nodes(limited)[-1] != budget - 1):
            raise AssertionError(('optimal limit', limited))
    if solve(seven, f' depth 7 nodes {budget}')[-1] != result[-1]:
        raise AssertionError('optimal search did not resume with sufficient budget')
    # P*5b is the only check. Its obvious king escape saves the make/undo
    # pair, but the terminal position must still consume one proof node.
    for budget in (1, 2):
        limited = solve('4k4/9/9/9/9/9/9/9/4K4 b P 1', f' depth 1 nodes {budget}')
        if limited[-1] != 'checkmate none' or nodes(limited)[-1] != budget:
            raise AssertionError(('king escape budget', limited))
    # A distant rook drop on rank 9 can be blocked by a gold, silver,
    # bishop or rook. White cannot drop a lance or knight on that rank.
    for hand in ('Rg', 'Rs', 'Rb', 'Rr', 'Rnl'):
        sfen = '9/9/9/9/9/9/4K4/9/4k4 b ' + hand + ' 1'
        answer = solve(sfen, ' depth 1')[-1]
        if hand == 'Rnl':
            moves = answer.split()[1:]
            if len(moves) != 1 or validate(sfen, moves, 1, 10000) != 'verified':
                raise AssertionError(('illegal interposition', hand, answer))
        elif answer != 'checkmate none':
            raise AssertionError(('missed interposition', hand, answer))
    # Even with no king flight, G*5c can be captured by 4d5c and 7c5c
    # can be blocked by P*5b. Each is the only legal reply to that check.
    for sfen in (
        'l5+R1l/4kS3/p4pnpp/2Pppb3/6p1P/P2s5/NP2+nPPR1/2+bS2GK1/L6NL b 3GSP4p 93',
        'l2pk2nl/6Sb1/n1+R2Gsg1/p4pppp/P2S2nb1/1PPs1P1KP/3gP1P2/1+p+r3G2/LN6L b 2P2p 95',
    ):
        if solve(sfen, ' depth 1')[-1] != 'checkmate none':
            raise AssertionError(('missed non-king evasion', sfen))
    # After 6f6e, the apparent recapture 7g6e opens the diagonal from
    # the horse on 9i to the king on 5e. Neither blocker was pinned before.
    diagonal = 'l2G4l/3R5/p2+Pgp1s1/3l2pkp/1p2KNsn1/3g4P/PPNP2+n2/6G2/+b1S3P1L w RS3P4p 102'
    if solve(diagonal, ' depth 1')[-1] != 'checkmate 6f6e':
        raise AssertionError('illegal recapture after two blockers moved')
    # Transpositions during the 7- and 9-ply iterations. An incomplete
    # search must never carry a refutation into a new search.
    nine = 'l3b2n1/4g1glk/2n2s3/pr2pBpP1/P1PP4G/1P2S2L1/3SP1P1N/2G4R1/LNK6 b S7Pp 87'
    if solve(nine, ' depth 7')[-1] != 'checkmate none':
        raise AssertionError('depth-limited refutation was treated as final')
    full = solve(nine)
    moves = full[-1].split()[1:]
    if len(moves) != 9 or NoRepeatedPosition(nine, [], 1000000, fast=False).verify(moves) != 'exact':
        raise AssertionError(('optimal transpositions', full))
    if solve(nine, f' nodes {nodes(full)[-1] - 1}')[-1] != 'checkmate none':
        raise AssertionError('refutations leaked across searches')
    if solve(nine)[-1] != full[-1]:
        raise AssertionError('interrupted search changed the optimal line')
    if solve('4k4/9/9/9/9/9/9/9/4K4 b - 1')[-1] != 'checkmate nomate':
        raise AssertionError('optimal search did not detect no checks')
    # Zuko 5 after move 12. Both king replies allow a 7-ply mate
    # without surplus. Prefer taking the checker in that tie.
    zuko = 'n2sS4/Rs1g5/1k1B5/9/1Pn6/3L5/9/9/9 b rb3gs2n3l17p 13'
    send('setoption name MateGoal value IntendedLine')
    intended = solve(zuko)
    pv = intended[-1].split()[1:]
    if len(pv) != 9 or pv[:2] != ['6c7d+', '8c7d'] or verify_line(zuko, pv) != 'verified line':
        raise AssertionError(('intended defense', intended))
    if solve(zuko, f' nodes {nodes(intended)[-1] - 1}')[-1] != 'checkmate none':
        raise AssertionError('incomplete intended line returned')
    # The other defense also has a line using up the last silver.
    branch = 'n2sS4/Rskg5/9/2+B6/1Pn6/3L5/9/9/9 b rb3gs2n3l17p 15'
    pv = solve(branch)[-1].split()[1:]
    if len(pv) != 7 or 'S*6b' not in pv or verify_line(branch, pv) != 'verified line':
        raise AssertionError(('intended attack', pv))
    # Workers split root checks. Finishing out of order must not change
    # the shortest line, the intended tie-break or the depth boundary.
    for threads in (4, 32):
        send(f'setoption name Threads value {threads}')
        send('setoption name USI_Hash value 64')
        send('isready')
        until('readyok')
        if solve(zuko)[-1] != intended[-1]:
            raise AssertionError(('parallel intended line', threads))
        send('setoption name MateGoal value OptimalLine')
        if solve(nine, ' depth 7')[-1] != 'checkmate none' or solve(nine)[-1] != full[-1]:
            raise AssertionError(('parallel optimal depth', threads))
        if solve(nine, f' nodes {nodes(full)[-1] - 1}')[-1] != 'checkmate none':
            raise AssertionError(('optimal node limit', threads))
        send('setoption name MateGoal value IntendedLine')
    send('setoption name Threads value 1')
    send('setoption name USI_Hash value 8')
    send('isready')
    until('readyok')
    send('setoption name MateGoal value AnyMate')
    # Reuse the same worker after an interrupted df-pn search and a change
    # of attacker. Only the buffer capacity may survive between problems.
    initial = solve(nine)
    budget = nodes(initial)[-1]
    if budget < 2 or initial[-1] in ('checkmate none', 'checkmate nomate', 'checkmate timeout'):
        raise AssertionError(('expected a nontrivial df-pn search', initial))
    limited = solve(nine, f' nodes {budget - 1}')
    if limited[-1] != 'checkmate none':
        raise AssertionError(('expected interrupted df-pn search', limited))
    other = solve(seven)
    if not nodes(other)[-1] or other[-1] in ('checkmate none', 'checkmate nomate', 'checkmate timeout'):
        raise AssertionError(('opposite attacker', other))
    repeated = solve(nine)
    if repeated[-1] != initial[-1] or nodes(repeated)[-1] != budget:
        raise AssertionError(('worker reuse changed df-pn search', initial, repeated))
    for count in (1, 4, 16):
        send(f'setoption name Threads value {count}')
        send('setoption name USI_Hash value 8')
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
        # Without a node limit the position solver probes short mates before
        # allocating the df-pn tables.
        for sfen, depth in (
            ('lnsG5/4g4/prpp1p1pp/1p4p2/4+B3k/2P1P4/P+b1PSP1LP/4K2SL/2G2G1r1 b SP3nl3p 71', 3),
            ('ln4knl/4+N2b1/4ppsG1/p1P5p/2G3pp1/3P1P2P/P2+pP1P2/2+srSK3/L+r3G1NL w G4Pbs 78', 5),
            # The near-check detector alone returned 5 and 7 plies here.
            ('lnk1gbR1l/9/pSpsp+BP2/3p4p/3P2SN1/1PP2P1PP/P1K1G4/2S2+p3/L7L b R2G2N4P 91', 3),
            ('ln1g2snl/5kg2/3ppppPb/p1p4pp/3Ns4/2P3P2/P1GPPPN1P/3SKS1R1/L+r3G2L w b2p 34', 5),
        ):
            send('position sfen ' + sfen)
            send('go mate infinite')
            output = until('checkmate ')
            moves = output[-1].split()[1:]
            if validate(sfen, moves, depth, 100000) != 'verified':
                raise AssertionError((count, 'short root proof', output))
            send('position sfen ' + sfen)
            send(f'go mate infinite depth {depth - 2}')
            output = until('checkmate ')
            if output[-1] not in ('checkmate none', 'checkmate nomate'):
                raise AssertionError((count, 'short root depth', output))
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
        if output[-1] != 'checkmate nomate':
            raise AssertionError((count, 'history', output))
        # Force the regular df-pn path with a node limit. The last move
        # changes both the side to move and the position of White's king.
        send('position sfen 3k5/9/3LGL3/9/9/9/9/9/4K4 w G 1 moves 6a5a')
        send('go mate 10000 nodes 10000 depth 1')
        output = until('checkmate ')
        if validate(positions[0][0], output[-1].split()[1:], 1, 100000) != 'verified':
            raise AssertionError((count, 'sfen moves', output))
        send('position startpos')
        send('go mate infinite')
        send('stop')
        until('checkmate ')
        # 進捗通知の待ち時間中に8MiBの表を使い切ることがある。
        # 停止・再開の検査は、最初の通知まで探索を続けられる容量で行う。
        send('setoption name USI_Hash value 256')
        send('isready')
        until('readyok')
        # 以前の局面は並列探索で最初の通知より早く終了する。図巧第1番を使用。
        puzzle = '1pG1B4/Gs+P6/pP7/n1ls5/3k5/nL4+r1b/1+p1p+R4/1S7/2N6 b SP2g1n2l11p 1'
        send('position sfen ' + puzzle)
        send('go mate infinite')
        progress = []
        while True:
            line = lines.get(timeout=60)
            if line is None or line.startswith('checkmate '):
                raise AssertionError((count, 'no live progress', progress, line))
            progress.append(line)
            if line.startswith('info time ') and nodes([line]) and nodes([line])[-1] >= 100:
                usage = re.search(r'\bhashfull (\d+)', line)
                if usage and 0 < int(usage.group(1)) <= 1000 and ' pv ' in line:
                    break
        send('stop')
        stopped = until('checkmate ')
        pv = line.split(' pv ', 1)[1].split()
        if verify_line(puzzle, pv) not in ('line does not end in mate', 'verified line', 'repetition'):
            raise AssertionError(('invalid live PV', line))
        if stopped[-1] == 'checkmate none' and ' pv ' in stopped[-2]:
            raise AssertionError(('unfinished PV in final output', stopped[-2:]))
        send('position sfen ' + positions[0][0])
        send('go mate 10000 nodes 10000 depth 1')
        output = until('checkmate ')
        moves = output[-1].split()[1:]
        if not moves or validate(positions[0][0], moves, 1, 100000) != 'verified':
            raise AssertionError((count, 'restart', output))
    # 同じプロセスで旧ソルバーと往復し、プール破棄・再作成も確認する。
    for solver in ('32bitNodeSolver', 'GPSdfpn'):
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
    for goal in ('OptimalLine', 'IntendedLine'):
        send('setoption name MateGoal value ' + goal)
        sample = solve(hard, ' nodes 50000')
        paths = [line.split(' pv ', 1)[1].split() for line in sample[:-2] if ' pv ' in line]
        if not paths or verify_line(hard, paths[0]) not in ('line does not end in mate', 'verified line'):
            raise AssertionError(('missing or invalid live PV', goal, sample[-5:]))
    send('setoption name MateGoal value AnyMate')
    send('setoption name PvInterval value 0')
    send('position sfen ' + hard)
    send('go mate infinite')
    output = until('checkmate ', None)
    moves = output[-1].split()[1:]
    if len(nodes(output)) != 1 or output[-2].split(' pv ')[-1].split() != moves:
        raise AssertionError(('PvInterval=0 should only emit the final PV', output[-5:]))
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
