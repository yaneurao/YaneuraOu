"""Independently verify twofold checking-cycle results with experimental DAG presence.

Usage: python3 tools/tests/mate/gps_dag_presence_twofold.py CORPUS_BINARY
Requires cshogi and a GPS_ENGINE_INTERFACE_CORPUS=1 build.
"""
import os
from pathlib import Path
import subprocess
import sys

from gps_history_gps_fourfold import Oracle


class TwofoldOracle(Oracle):
    def repetition(self):
        matches = [i for i, state in enumerate(self.states) if state[0] == self.states[-1][0]]
        if len(matches) < 2:
            return None
        saw, checks = [False, False], [True, True]
        for _, turn, checked in self.states[matches[-2] + 1:]:
            mover = 1 - turn
            saw[mover] = True
            checks[mover] &= checked
        if all(saw) and (not any(checks) or (checks[self.attacker] and not checks[1 - self.attacker])):
            return False
        return 'unknown'


def main():
    engine, = sys.argv[1:]
    fixture = Path(__file__).parent / 'data' / 'gps_history_check_cycles_13.tsv'
    rows = [line.split('\t') for line in fixture.read_text(encoding='utf-8').splitlines()]
    if len(rows) != 13 or any(len(row) != 2 for row in rows):
        raise ValueError('invalid cycle fixtures')
    env = dict(os.environ, GPS_HISTORY_GPS_DEPTH='5', GPS_HISTORY_GPS_ADJUDICATE='1',
               GPS_HISTORY_GPS_LINE='1', GPS_HISTORY_GPS_RECORD_BYTES=str(64 * 1024 * 1024),
               GPS_HISTORY_GPS_DAG_BYTES=os.environ.get('GPS_HISTORY_GPS_DAG_BYTES', '65536'),
               GPS_HISTORY_GPS_TWO_FOLD='1')
    for name in ('GPS_HISTORY_GPS_INDEX_SLOTS', 'GPS_HISTORY_GPS_RECORD_LIMIT'):
        env.pop(name, None)
    data = ''.join(f'{sfen}\t{history}\n' for sfen, history in rows)
    output = subprocess.run([engine, 'historygpsstudy', '10000'], input=data, env=env,
                            text=True, capture_output=True, check=True, timeout=120).stdout.splitlines()
    if len(output) != len(rows):
        raise AssertionError('unexpected result count')
    counts = {'mate': 0, 'no-mate-within-depth': 0, 'unknown': 0}
    for index, ((sfen, history), line) in enumerate(zip(rows, output), 1):
        status, nodes, pv = line.split('\t')
        if status not in counts or not 0 < int(nodes) <= 10000:
            raise AssertionError(f'{index}: invalid result {line}')
        counts[status] += 1
        oracle = TwofoldOracle(sfen, history.split())
        if status == 'mate':
            moves = pv.split()
            if not moves or len(moves) > 5 or len(moves) % 2 != 1:
                raise AssertionError(f'{index}: invalid mate line {pv}')
            move = oracle.board.move_from_usi(moves[0])
            if not oracle.board.is_legal(move):
                raise AssertionError(f'{index}: illegal move {pv}')
            oracle.push(move)
            if not oracle.board.is_check() or oracle.repetition() is not None or oracle.search(4) is not True:
                raise AssertionError(f'{index}: mate was not independently verified: {pv}')
            oracle.board.pop()
            oracle.states.pop()
            for token in moves:
                move = oracle.board.move_from_usi(token)
                if not oracle.board.is_legal(move):
                    raise AssertionError(f'{index}: illegal move {pv}')
                attacking = oracle.board.turn == oracle.attacker
                oracle.push(move)
                if (attacking and not oracle.board.is_check()) or oracle.repetition() is not None:
                    raise AssertionError(f'{index}: invalid check or repetition: {pv}')
            if not oracle.board.is_check() or any(oracle.board.legal_moves):
                raise AssertionError(f'{index}: line does not end in mate: {pv}')
        elif status == 'no-mate-within-depth':
            if pv != 'none' or oracle.search(5) is not False:
                raise AssertionError(f'{index}: refutation was not independently verified: {line}')
    if counts != {'mate': 6, 'no-mate-within-depth': 7, 'unknown': 0}:
        raise AssertionError(f'unexpected outcomes: {counts}')
    print('13 twofold checking-cycle histories: six verified mates, seven verified refutations')


if __name__ == '__main__':
    main()
