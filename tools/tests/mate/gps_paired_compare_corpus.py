"""Compare vector and bounded paired USI solvers on one SFEN per input line.

Usage: python3 tools/tests/mate/gps_paired_compare_corpus.py ENGINE POSITIONS.sfen
Requires cshogi and a mate engine built with GPS_DFPN_REFUTATION_STUDY and
GPS_DFPN_FLAT_CERTIFICATE_STUDY. This checks the returned line's legality and
mate, not an independent proof of shortest play or of unsolved positions.
"""
import argparse
import subprocess
import threading

import cshogi


class Engine:
    def __init__(self, executable, kind):
        self.process = subprocess.Popen([executable], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, bufsize=1)
        self.send('usi')
        self.until('usiok')
        for option in ('NumaPolicy value none', 'Threads value 1', 'USI_Hash value 128',
                       'HistoryDfpnTreeNodes value 1000000', 'HistoryDfpnGoal value OptimalLine',
                       'SolverType value ' + kind):
            self.send('setoption name ' + option)
        self.send('isready')
        self.until('readyok')

    def send(self, command):
        self.process.stdin.write(command + '\n')
        self.process.stdin.flush()

    def until(self, prefix):
        lines = []
        for line in self.process.stdout:
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines
        raise RuntimeError(f'engine exited awaiting {prefix}: {lines[-10:]}')

    def run(self, position):
        watchdog = threading.Timer(45, self.process.kill)
        watchdog.start()
        try:
            self.send('position sfen ' + position)
            self.send('go mate 30000 nodes 100000 depth 11')
            lines = self.until('checkmate ')
        finally:
            watchdog.cancel()
        info = [line for line in lines if line.startswith('info time ') and ' nodes ' in line]
        if not info:
            raise RuntimeError('missing final node count')
        return lines[-1], int(info[-1].split(' nodes ')[1].split()[0])

    def close(self):
        if self.process.poll() is None:
            self.send('quit')
            self.process.wait(timeout=10)


def verify_line(position, answer):
    board = cshogi.Board(position)
    for text in answer.split()[1:]:
        move = board.move_from_usi(text)
        if not board.is_legal(move):
            raise ValueError(f'illegal move: {text}')
        board.push(move)
    if not board.is_check() or any(board.legal_moves):
        raise ValueError('line does not end in mate')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('positions')
    args = parser.parse_args()
    old = Engine(args.engine, 'HistoryDfpnPairedSfenExperimental')
    new = Engine(args.engine, 'HistoryDfpnPairedFlatSfenExperimental')
    count = solved = 0
    try:
        with open(args.positions, encoding='utf-8') as positions:
            for position in positions:
                position = position.strip()
                if not position:
                    continue
                count += 1
                vector, flat = old.run(position), new.run(position)
                if vector != flat:
                    raise AssertionError(f'position {count}: vector={vector}, flat={flat}')
                if vector[0] == 'checkmate nomate':
                    raise AssertionError(f'position {count}: bounded search claimed no mate')
                if vector[0] not in ('checkmate none', 'checkmate timeout'):
                    verify_line(position, vector[0])
                    solved += 1
        if not count:
            raise ValueError('no positions supplied')
        print(f'{count} positions matched; {solved} legal mate lines')
    finally:
        old.close()
        new.close()


if __name__ == '__main__':
    main()
