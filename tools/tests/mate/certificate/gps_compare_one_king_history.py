"""Compare one-king fourfold classification with the engine.

Usage: python3 tools/tests/mate/certificate/gps_compare_one_king_history.py CORPUS_BINARY
Requires python-shogi 1.1.1, cshogi and GPS_ENGINE_INTERFACE_CORPUS=1.
"""
import argparse
import subprocess

import shogi

from gps_verify_one_king_shogi import OneKingHistory
from gps_verify_history_mate import HistoryVerifier, UNKNOWN


class IndependentSearch(OneKingHistory):
    search = HistoryVerifier.search
    order_attacks = HistoryVerifier.order_attacks

    def __init__(self, position, history):
        super().__init__(position, history, 1)
        self.nodes = 0
        self.node_limit = 100000
        self.prune_longer_attacks = False
        self.any_mate = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('--quick', action='store_true', help='engine uses ENABLE_QUICK_DRAW=1')
    args = parser.parse_args()
    quiet = '4k4/9/9/9/9/9/G8/9/9 b - 1'
    quiet_cycle = ['9g9f', '5a4a', '9f9g', '4a5a']
    # 2回目の一致は厳密な千日手ではない。簡易判定だけがdrawを返す。
    partial = OneKingHistory(quiet, quiet_cycle, 1)
    if partial.fourfold() is not None:
        raise AssertionError('second occurrence was treated as fourfold')
    early = subprocess.run([args.engine, 'historyclassify'],
                           input=quiet + '\t' + ' '.join(quiet_cycle) + '\n',
                           text=True, capture_output=True, timeout=30, check=True)
    expected_early = ['0', 'ready', 'none', 'draw' if args.quick else 'none', 'black']
    if early.stdout.strip().split('\t') != expected_early:
        raise AssertionError(f'second occurrence differs: {early.stdout!r}')
    checking = shogi.Board('5k3/9/4R4/9/9/9/9/9/9 b - 1')
    checking.push_usi('5c4c')
    checking_start = checking.sfen()
    checking_cycle = ['4a5a', '4c5c', '5a4a', '5c4c']
    cases = [(quiet, quiet_cycle * 2, quiet_cycle, 'neither', 'draw', 'black'),
             (checking_start, checking_cycle * 2 + checking_cycle[:3], ['5c4c'],
              'black-only', 'win', 'white')]
    for initial, history, tail, category, repetition, side in cases:
        path = OneKingHistory(initial, history, 1)
        for token in tail:
            move = shogi.Move.from_usi(token)
            if not path.board.is_legal(move):
                raise ValueError(f'illegal move: {token}')
            path.push(move)
        if path.fourfold() != 'not-mate':
            raise AssertionError('python-shogi history did not reject fourfold mate')
        result = subprocess.run([args.engine, 'historyclassify'],
                                input=initial + '\t' + ' '.join(history + tail) + '\n',
                                text=True, capture_output=True, timeout=30, check=True)
        if result.stdout.strip().split('\t') != ['0', 'fourfold', category, repetition, side]:
            raise AssertionError(f'engine classification differs: {result.stdout!r}')
    # 最後の王手の直前を根とし、同じ履歴を保持した全幅探索と比較する。
    history = checking_cycle * 2 + checking_cycle[:3]
    independent = IndependentSearch(checking_start, history)
    repeated = shogi.Move.from_usi('5c4c')
    if not independent.board.is_legal(repeated):
        raise AssertionError('repetition move is illegal')
    without_history = OneKingHistory(independent.board.sfen(), (), 1)
    without_history.push(repeated)
    if without_history.fourfold() is not None:
        raise AssertionError('the same move repeated without prior history')
    independent.push(repeated)
    if independent.fourfold() != 'not-mate':
        raise AssertionError('checking move did not reach perpetual check')
    independent.pop()
    outcome = independent.search(3)
    if outcome is UNKNOWN or outcome is not None:
        raise AssertionError('independent search did not refute mate within three plies')
    result = subprocess.run([args.engine, 'historydfpn3', '100000'],
                            input=checking_start + '\t' + ' '.join(history) + '\n',
                            text=True, capture_output=True, timeout=30, check=True)
    fields = result.stdout.strip().split('\t')
    if (len(fields) != 5 or fields[0] != '0' or int(fields[1]) > 100000
            or fields[2:] != ['1', 'none', 'none'] or 'status=refuted-within-depth' not in result.stderr):
        raise AssertionError(f'engine search differs: {result.stdout!r} {result.stderr!r}')
    print('one-king normal repetition and perpetual check match')


if __name__ == '__main__':
    main()
