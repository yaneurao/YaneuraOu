"""Exercise the experimental paired-certificate solver through USI.

Usage: python3 tools/tests/mate/gps_paired_usi_smoke.py ENGINE [--long] [--flat]
Build ENGINE with GPS_DFPN_REFUTATION_STUDY and YANEURAOU_MATE_ENGINE.
"""
import subprocess
import sys
from pathlib import Path
import threading

import cshogi

ONE = '4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1'
THREE = '3sks3/9/4+P4/9/9/+B8/9/9/K8 b S2rb4gs4n4l17p 1'


def verify_exact(position, line):
    board = cshogi.Board(position)
    def has_mate(ply):
        if board.is_check() and not any(board.legal_moves):
            return True
        if ply == 0:
            return False
        if ply % 2 == 0:
            return False
        for attack in list(board.legal_moves):
            board.push(attack)
            if board.is_check():
                escapes = list(board.legal_moves)
                if not escapes:
                    board.pop()
                    return True
                if ply > 1:
                    all_mate = True
                    for escape in escapes:
                        board.push(escape)
                        all_mate &= has_mate(ply - 2)
                        board.pop()
                        if not all_mate:
                            break
                    if all_mate:
                        board.pop()
                        return True
            board.pop()
        return False
    if not has_mate(len(line)) or (len(line) > 1 and has_mate(len(line) - 2)):
        raise AssertionError('line length is not shortest')
    for text in line:
        move = board.move_from_usi(text)
        if not board.is_legal(move):
            raise AssertionError(f'illegal move {text}')
        board.push(move)
    if not board.is_check() or any(board.legal_moves):
        raise AssertionError('line is not mate')


def main(engine, long_test=False, flat=False):
    solver = 'HistoryDfpnPairedFlat' if flat else 'HistoryDfpnPaired'
    proc = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    timer = threading.Timer(90, proc.kill)
    timer.start()
    def send(line):
        proc.stdin.write(line + '\n')
        proc.stdin.flush()
    def until(prefix):
        lines = []
        while True:
            line = proc.stdout.readline()
            if not line:
                raise AssertionError(f'engine exited awaiting {prefix}: {lines[-10:]}')
            lines.append(line.strip())
            if line.startswith(prefix):
                return lines
    def search(position, command='go mate 5000 nodes 100000 depth 3'):
        send('position ' + position)
        send(command)
        return until('checkmate ')
    try:
        send('usi')
        if not any(solver + 'SfenExperimental' in line for line in until('usiok')):
            raise AssertionError('paired solver is missing')
        for option in ('NumaPolicy value none', 'Threads value 1', 'USI_Hash value 8',
                       'SolverType value ' + solver + 'SfenExperimental',
                       'HistoryDfpnGoal value OptimalLine'):
            send('setoption name ' + option)
        send('isready')
        ready = until('readyok')
        memory_message = 'history and temporary memory are outside USI_Hash' if flat else 'certificate memory is outside USI_Hash'
        if not any(memory_message in line for line in ready):
            raise AssertionError('missing certificate memory warning')
        for position, length in ((ONE, 1), (THREE, 3)):
            answer = search('sfen ' + position)[-1].split()[1:]
            if len(answer) != length:
                raise AssertionError((position, answer))
            verify_exact(position, answer)
        # The one-ply case needs two search and two verification nodes.
        # A proven witness is available before its optimality verification finishes.
        for goal, limit, expected in (('OptimalLine', 3, False), ('OptimalLine', 4, True),
                                      ('AnyMate', 2, True), ('PreferShort', 2, True)):
            send('setoption name HistoryDfpnGoal value ' + goal)
            result = search('sfen ' + ONE, f'go mate 5000 nodes {limit} depth 3')[-1]
            if (result != 'checkmate none') != expected:
                raise AssertionError((goal, limit, result))
        send('setoption name HistoryDfpnGoal value OptimalLine')
        cycle = '5c5d 5a5b 5d5c 5b5a'
        with_history = search('sfen ' + ONE + ' moves ' + cycle)[-1].split()[1:]
        if len(with_history) != 1:
            raise AssertionError(f'valid history did not produce the one-ply proof: {with_history}')
        verify_exact(ONE, with_history)
        if search('sfen ' + ONE + ' moves ' + ' '.join([cycle] * 3))[-1] != 'checkmate none':
            raise AssertionError('history after fourfold repetition was accepted')
        if search('sfen ' + THREE, 'go mate 5000 nodes 100000 depth 1')[-1] != 'checkmate none':
            raise AssertionError('short depth claimed a complete answer')
        if search('sfen ' + ONE, 'go mate 5000 nodes 1 depth 3')[-1] != 'checkmate none':
            raise AssertionError('node-limited search claimed a complete answer')
        send('setoption name HistoryDfpnTreeNodes value 1')
        send('isready')
        until('readyok')
        tree_limited = search('sfen ' + ONE)
        if tree_limited[-1] != 'checkmate none' or not any('tree limit reached' in line for line in tree_limited):
            raise AssertionError(f'tree limit was not reported: {tree_limited}')
        # A deeper case exercises both mate and refutation certificates.
        send('setoption name USI_Hash value 128')
        send('setoption name HistoryDfpnTreeNodes value 1000000')
        send('isready')
        until('readyok')
        eleven = 'lng3gnl/2s2ksR1/p1pp1lpS1/4Bg2P/2PN5/4P4/P2PBPP2/3G1K3/5S1NL b R6Pp 77'
        result = search('sfen ' + eleven, 'go mate 30000 nodes 10000000 depth 13')[-1].split()[1:]
        if len(result) != 11:
            raise AssertionError(f'expected an 11-ply optimal line: {result}')
        board = cshogi.Board(eleven)
        for text in result:
            move = board.move_from_usi(text)
            if not board.is_legal(move):
                raise AssertionError(f'illegal move in 11-ply line: {text}')
            board.push(move)
        if not board.is_check() or any(board.legal_moves):
            raise AssertionError('11-ply line does not end in checkmate')
        nineteen = '7k+p/8P/6K2/7N1/9/6S2/6S2/9/8+p b 2r2b4g2s3n4l15p 1'
        result = search('sfen ' + nineteen, 'go mate 30000 nodes 10000000 depth 21')[-1].split()[1:]
        if len(result) != 19:
            raise AssertionError(f'expected a 19-ply optimal line: {result}')
        board = cshogi.Board(nineteen)
        for text in result:
            move = board.move_from_usi(text)
            if not board.is_legal(move):
                raise AssertionError(f'illegal move in 19-ply line: {text}')
            board.push(move)
        if not board.is_check() or any(board.legal_moves):
            raise AssertionError('19-ply line does not end in checkmate')
        if long_test:
            # The flat version reserves half of USI_Hash for certificates.
            if flat:
                send('setoption name USI_Hash value 512')
                send('setoption name HistoryDfpnTreeNodes value 10000000')
                send('isready')
                until('readyok')
                position = (Path(__file__).parent / 'data/gps_twenty_three_added_king.sfen').read_text().strip()
                limited = search('sfen ' + position, 'go mate 30000 nodes 10000000 depth 23')
                if limited[-1] != 'checkmate none' or not any('tree memory limit reached' in line for line in limited):
                    raise AssertionError(f'expected bounded tree memory failure: {limited[-5:]}')
            send('setoption name USI_Hash value ' + ('1024' if flat else '512'))
            send('setoption name HistoryDfpnTreeNodes value 10000000')
            send('isready')
            until('readyok')
            for name in ('gps_twenty_three_added_king.sfen', 'gps_twenty_three_one_king.sfen'):
                position = (Path(__file__).parent / 'data' / name).read_text().strip()
                answer = search('sfen ' + position, 'go mate 30000 nodes 10000000 depth 23')[-1].split()[1:]
                if len(answer) != 23:
                    raise AssertionError(f'expected 23-ply line for {name}: {answer}')
                if name == 'gps_twenty_three_added_king.sfen':
                    board = cshogi.Board(position)
                    for text in answer:
                        move = board.move_from_usi(text)
                        if not board.is_legal(move):
                            raise AssertionError(f'illegal move in 23-ply line: {text}')
                        board.push(move)
                    if not board.is_check() or any(board.legal_moves):
                        raise AssertionError('23-ply line does not end in checkmate')
            # Observe live combined progress and stop during the paired search.
            send('setoption name PvInterval value 1')
            position = (Path(__file__).parent / 'data/gps_twenty_three_added_king.sfen').read_text().strip()
            send('position sfen ' + position)
            send('go mate infinite nodes 10000000 depth 23')
            progress = until('info time ')[-1].split()
            first_nodes = int(progress[progress.index('nodes') + 1])
            if not 0 < first_nodes <= 10000000:
                raise AssertionError(f'invalid live progress: {progress}')
            send('stop')
            stopped = until('checkmate ')
            if stopped[-1] == 'checkmate nomate':
                raise AssertionError('stopped paired search claimed no mate')
            final_progress = [line.split() for line in stopped if line.startswith('info time ')]
            if not final_progress:
                raise AssertionError('missing final progress after stop')
            final_nodes = int(final_progress[-1][final_progress[-1].index('nodes') + 1])
            if not first_nodes <= final_nodes <= 10000000:
                raise AssertionError(f'progress decreased or exceeded node limit: {first_nodes}, {final_nodes}')
        send('setoption name SolverType value ' + solver + 'Experimental')
        send('isready')
        until('readyok')
        history = (Path(__file__).parent / 'data/gps_history_sensitive_118.moves').read_text().split()
        history_board = cshogi.Board()
        seen = {history_board.sfen().rsplit(' ', 1)[0]: 1}
        for text in history:
            move = history_board.move_from_usi(text)
            if not history_board.is_legal(move):
                raise AssertionError(f'illegal historical move {text}')
            history_board.push(move)
            position_key = history_board.sfen().rsplit(' ', 1)[0]
            seen[position_key] = seen.get(position_key, 0) + 1
        repeat = history_board.move_from_usi('3c4b')
        if not history_board.is_legal(repeat):
            raise AssertionError('expected repetition candidate is illegal')
        history_board.push(repeat)
        repeated_key = history_board.sfen().rsplit(' ', 1)[0]
        if seen.get(repeated_key, 0) != 3:
            raise AssertionError('candidate does not lead to a fourth occurrence')
        history_board.pop()
        historical = search('startpos moves ' + ' '.join(history),
                            'go mate 5000 nodes 100000 depth 1')[-1].split()[1:]
        if len(historical) != 1 or historical[0] == '3c4b':
            raise AssertionError(f'history-sensitive one-ply proof missing: {historical}')
        move = history_board.move_from_usi(historical[0])
        if not history_board.is_legal(move):
            raise AssertionError('history-sensitive proof is illegal')
        history_board.push(move)
        if not history_board.is_check() or any(history_board.legal_moves):
            raise AssertionError('history-sensitive proof is not mate')
        if search('sfen ' + ONE)[-1] != 'checkmate none':
            raise AssertionError('SFEN without explicit history assumption was accepted')
        if search('startpos moves pass')[-1] != 'checkmate none':
            raise AssertionError('null-move history was accepted')
        send('position startpos')
        send('go mate infinite')
        send('stop')
        if until('checkmate ')[-1] == 'checkmate nomate':
            raise AssertionError('stopped search claimed no mate')
        send('setoption name SolverType value ' + solver + 'SfenExperimental')
        send('isready')
        until('readyok')
        if len(search('sfen ' + ONE)[-1].split()) != 2:
            raise AssertionError('search did not recover after stop')
        print('paired USI: mate proofs, history rejection, limits, stop and restart passed')
    finally:
        if proc.poll() is None:
            send('quit')
            proc.wait(timeout=10)
        timer.cancel()


if __name__ == '__main__':
    if len(sys.argv) < 2 or any(arg not in ('--long', '--flat') for arg in sys.argv[2:]):
        raise SystemExit(__doc__)
    main(sys.argv[1], '--long' in sys.argv[2:], '--flat' in sys.argv[2:])
