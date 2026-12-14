"""Compare conservative fourfold adjudication against an independent short search.

Usage: python3 tools/tests/mate/gps_history_gps_fourfold.py CORPUS_BINARY
Requires cshogi and a GPS_ENGINE_INTERFACE_CORPUS=1 build.
"""
import os
from pathlib import Path
import subprocess
import sys

import cshogi


class Oracle:
    def __init__(self, sfen, history):
        self.board = cshogi.Board(sfen)
        if not self.board.is_ok():
            raise ValueError('invalid root position')
        self.states = [self.snapshot()]
        for token in history:
            move = self.board.move_from_usi(token)
            if not self.board.is_legal(move):
                raise ValueError(f'illegal history move: {token}')
            self.push(move)
            if sum(s[0] == self.states[-1][0] for s in self.states) >= 4:
                raise ValueError('history already contains a fourfold repetition')
        self.attacker = self.board.turn
        self.nodes = 0

    def snapshot(self):
        return self.board.sfen().rsplit(' ', 1)[0], self.board.turn, self.board.is_check()

    def push(self, move):
        self.board.push(move)
        self.states.append(self.snapshot())

    def repetition(self):
        matches = [i for i, state in enumerate(self.states) if state[0] == self.states[-1][0]]
        if len(matches) < 4:
            return None
        saw, checks = [False, False], [True, True]
        for _, turn, checked in self.states[matches[-4] + 1:]:
            mover = 1 - turn
            saw[mover] = True
            checks[mover] &= checked
        if all(saw) and (not any(checks) or (checks[self.attacker] and not checks[1 - self.attacker])):
            return False
        return 'unknown'

    def search(self, remaining):
        self.nodes += 1
        if self.nodes > 1000000:
            raise RuntimeError('independent search exceeded its node limit')
        attacking = self.board.turn == self.attacker
        moves = list(self.board.legal_moves)
        if not attacking:
            if not self.board.is_check():
                return 'unknown'
            if not moves:
                return True
        if not remaining:
            return False
        unknown = False
        for move in moves:
            self.push(move)
            if attacking and not self.board.is_check():
                self.board.pop()
                self.states.pop()
                continue
            result = self.repetition()
            if result is None:
                result = self.search(remaining - 1)
            self.board.pop()
            self.states.pop()
            if result == 'unknown':
                unknown = True
            elif result == attacking:
                return result
        return 'unknown' if unknown else not attacking


def main():
    engine, = sys.argv[1:]
    fixture = Path(__file__).parent / 'data' / 'gps_history_sensitive_sfen.tsv'
    rows = [line.split('\t') for line in fixture.read_text(encoding='utf-8').splitlines()]
    if len(rows) != 5 or any(len(row) != 3 for row in rows):
        raise ValueError('invalid fixtures')
    for index, (sfen, text, line) in enumerate(rows, 1):
        oracle = Oracle(sfen, text.split())
        move = oracle.board.move_from_usi(line.split()[0])
        if not oracle.board.is_legal(move):
            raise AssertionError(f'{index}: illegal repetition move')
        oracle.push(move)
        if not oracle.board.is_check() or oracle.repetition() is not False:
            raise AssertionError(f'{index}: expected attacking-side checking repetition')
        oracle.board.pop()
        oracle.states.pop()
        if oracle.search(7) is not False:
            raise AssertionError(f'{index}: independent result is not a complete refutation')
        print(f'{index}: independent refutation in {oracle.nodes} nodes', flush=True)
    env = dict(os.environ, GPS_HISTORY_GPS_DEPTH='7', GPS_HISTORY_GPS_RECORD_BYTES=str(128 * 1024 * 1024))
    for name in ('GPS_HISTORY_GPS_LINE', 'GPS_HISTORY_GPS_INDEX_SLOTS', 'GPS_HISTORY_GPS_ADJUDICATE',
                 'GPS_HISTORY_GPS_RECORD_LIMIT'):
        env.pop(name, None)
    data = ''.join(f'{sfen}\t{text}\n' for sfen, text, _ in rows)

    def run(environment):
        return subprocess.run([engine, 'historygpsstudy', '1000000'], env=environment, input=data,
                              text=True, capture_output=True, check=True, timeout=120).stdout.splitlines()

    baseline = run(env)
    adjudicated = run(dict(env, GPS_HISTORY_GPS_ADJUDICATE='1'))
    if len(baseline) != 5 or len(adjudicated) != 5:
        raise AssertionError('unexpected solver output length')
    for index, (before, after) in enumerate(zip(baseline, adjudicated), 1):
        before_status, _, _ = before.split('\t')
        status, _, move = after.split('\t')
        if before_status != 'unknown' or status not in ('unknown', 'no-mate-within-depth') or move != 'none':
            raise AssertionError(f'{index}: unexpected outcomes: {before}; {after}')
    # 探索改善で従来は未確定だった局面も解けることがある。
    # 上の独立探索で５局面すべて不詰と確認済みなので、確定数の増加を失敗にしない。
    if sum(line.startswith('no-mate-within-depth\t') for line in adjudicated) < 3:
        raise AssertionError(f'unexpected adjudicated results: {adjudicated}')
    larger = dict(env, GPS_HISTORY_GPS_RECORD_BYTES=str(256 * 1024 * 1024),
                  GPS_HISTORY_GPS_RECORD_LIMIT='100000')
    larger_baseline = run(larger)
    larger_results = run(dict(larger, GPS_HISTORY_GPS_ADJUDICATE='1'))
    if (len(larger_baseline) != 5 or any(not line.startswith('unknown\t') for line in larger_baseline)
        or len(larger_results) != 5
        or any(not line.startswith('no-mate-within-depth\t') for line in larger_results)):
        raise AssertionError(f'unexpected larger-table results: {larger_baseline}; {larger_results}')
    print('five history-sensitive fixtures: at least three refuted with 10000 records; all five with 100000')


if __name__ == '__main__':
    main()
