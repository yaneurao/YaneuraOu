"""Check history-sensitive GPS results on short repeated checking cycles.

Usage: python3 tools/tests/mate/gps_history_gps_cycle_corpus.py CORPUS_BINARY
Requires cshogi and a GPS_ENGINE_INTERFACE_CORPUS=1 build.
"""
import os
from pathlib import Path
import subprocess
import sys

from gps_history_gps_fourfold import Oracle


def main():
    engine, = sys.argv[1:]
    fixture = Path(__file__).parent / 'data' / 'gps_history_check_cycles_13.tsv'
    rows = [line.split('\t') for line in fixture.read_text(encoding='utf-8').splitlines()]
    if len(rows) != 13 or any(len(row) != 2 for row in rows):
        raise ValueError('invalid cycle fixtures')
    data = ''.join(f'{sfen}\t{history}\n' for sfen, history in rows)
    env = dict(os.environ, GPS_HISTORY_GPS_DEPTH='5', GPS_HISTORY_GPS_ADJUDICATE='1',
               GPS_HISTORY_GPS_LINE='1', GPS_HISTORY_GPS_RECORD_BYTES=str(64 * 1024 * 1024))
    for name in ('GPS_HISTORY_GPS_INDEX_SLOTS', 'GPS_HISTORY_GPS_RECORD_LIMIT'):
        env.pop(name, None)

    def run(environment):
        return subprocess.run([engine, 'historygpsstudy', '10000'], input=data, env=environment,
                              text=True, capture_output=True, check=True, timeout=120).stdout.splitlines()

    results = run(env)
    linear = run(dict(env, GPS_HISTORY_GPS_INDEX_SLOTS='0'))
    unbounded_env = dict(env)
    del unbounded_env['GPS_HISTORY_GPS_RECORD_BYTES']
    if len(results) != len(rows) or results != linear or results != run(unbounded_env):
        raise AssertionError('bounded indexed, bounded linear and unbounded results differ')
    baseline_env = dict(env)
    del baseline_env['GPS_HISTORY_GPS_ADJUDICATE']
    baseline = run(baseline_env)
    if len(baseline) != len(rows):
        raise AssertionError('unexpected baseline result count')

    counts = {'mate': 0, 'no-mate-within-depth': 0}
    for index, ((sfen, history), before, result) in enumerate(zip(rows, baseline, results), 1):
        status, nodes, line = result.split('\t')
        if status not in counts or not 0 < int(nodes) <= 10000:
            raise AssertionError(f'{index}: unexpected result: {result}')
        oracle = Oracle(sfen, history.split())
        repeat_move = oracle.board.move_from_usi(history.split()[3])
        if not oracle.board.is_legal(repeat_move):
            raise AssertionError(f'{index}: illegal repetition move')
        oracle.push(repeat_move)
        if not oracle.board.is_check() or oracle.repetition() is not False:
            raise AssertionError(f'{index}: not an attacking-side checking repetition')
        oracle.board.pop()
        oracle.states.pop()
        if status == 'mate':
            moves = line.split()
            if not moves or len(moves) > 5 or len(moves) % 2 != 1:
                raise AssertionError(f'{index}: invalid line length: {line}')
            move = oracle.board.move_from_usi(moves[0])
            if not oracle.board.is_legal(move):
                raise AssertionError(f'{index}: illegal mate move: {line}')
            oracle.push(move)
            if not oracle.board.is_check() or oracle.repetition() is not None or oracle.search(4) is not True:
                raise AssertionError(f'{index}: move does not force mate within five plies: {line}')
            oracle.board.pop()
            oracle.states.pop()
            for text in moves:
                move = oracle.board.move_from_usi(text)
                if not oracle.board.is_legal(move):
                    raise AssertionError(f'{index}: illegal line: {line}')
                attacking = oracle.board.turn == oracle.attacker
                oracle.push(move)
                if (attacking and not oracle.board.is_check()) or oracle.repetition() is not None:
                    raise AssertionError(f'{index}: invalid check or repetition in line: {line}')
            if not oracle.board.is_check() or any(oracle.board.legal_moves):
                raise AssertionError(f'{index}: line does not end in mate: {line}')
            if before != result:
                raise AssertionError(f'{index}: established mate changed: {before}; {result}')
        else:
            if line != 'none' or oracle.search(5) is not False or not before.startswith('unknown\t'):
                raise AssertionError(f'{index}: refutation could not be independently confirmed: {result}')
        counts[status] += 1
    if counts != {'mate': 6, 'no-mate-within-depth': 7}:
        raise AssertionError(f'unexpected counts: {counts}')
    print('13 checking-cycle histories: six independently verified mates, seven refutations')


if __name__ == '__main__':
    main()
