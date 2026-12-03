#!/usr/bin/env python3
"""Check restricted certificates from two distinct legal histories to the same position."""
import argparse
from pathlib import Path
import subprocess

import cshogi
from gps_meaningful_root_lower_verify import MeaningfulLower
from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    args = parser.parse_args()
    sfen = '7+Pl/3g2s2/3p1kp2/1pLrpb2p/PnP1spP2/1GNsP2nP/1P5p1/1G1K5/+lN2B3L w Grs4p 144'
    histories = [('3b2c', '5i3g', '2c3b', '3g5i'), ('3b2c', '5i4h', '2c3b', '4h5i')]
    positions = []
    for history in histories:
        board = cshogi.Board(sfen)
        for token in history:
            move = board.move_from_usi(token)
            if not move or not board.is_legal(move):
                raise RuntimeError(f'illegal history move: {token}')
            board.push(move)
        positions.append(board.sfen())
    if positions[0] != positions[1] or histories[0] == histories[1]:
        raise RuntimeError('fixtures do not reach the same position by different histories')
    data = ''.join(sfen + '\t' + ' '.join(history) + '\n' for history in histories)

    def run(limit):
        result = subprocess.run([args.engine, '--gps-restricted-certificate', '5', str(limit)], input=data,
                                capture_output=True, text=True, check=True, timeout=30)
        fields = [line.split('\t') for line in result.stdout.splitlines()]
        if len(fields) != 2 or any(len(row) != 4 for row in fields):
            raise RuntimeError(f'invalid certificate output: {result.stdout}')
        return fields

    result = run(100000)
    if any(row[0] != 'verified' for row in result) or result[0][1] != result[1][1]:
        raise RuntimeError(f'certificate proof failed: {result}')
    if any(row[:2] != ['unknown', '-'] for row in run(1)):
        raise RuntimeError('certificate unexpectedly verified at node limit 1')
    for history, fields in zip(histories, result):
        lower = MeaningfulLower(sfen, 200000)
        for token in history:
            move = lower.board.move_from_usi(token)
            if not lower.enter(move):
                raise RuntimeError('fixture repeats four times')
        if lower.attack(3) is not True:
            raise RuntimeError('lower bound not independently verified')
        upper = HistoryVerifier(sfen, list(history) + [fields[1]], 200000, prune_longer_attacks=True)
        upper.attacker = cshogi.Board(positions[0]).turn
        length = upper.search(4)
        if not isinstance(length, int) or length > 4:
            raise RuntimeError('ordinary upper bound not independently verified')
    fixture = Path(__file__).with_name('data').joinpath('gps_history_sensitive_sfen.tsv')
    initial, prior, _ = fixture.read_text().splitlines()[1].split('\t')
    verifier = HistoryVerifier(initial, prior.split(), 100000)
    verifier.attacker = verifier.board.turn
    current = verifier.board.sfen()
    attack = verifier.board.move_from_usi('5c6d')
    if not attack or not verifier.board.is_legal(attack):
        raise RuntimeError('history-sensitive attack is illegal')
    verifier.push(attack)
    if not verifier.board.is_check() or verifier.fourfold() != 'not-mate':
        raise RuntimeError('history-sensitive continuous check not independently detected')
    fresh = HistoryVerifier(current, [], 100000)
    fresh.attacker = fresh.board.turn
    fresh.push(fresh.board.move_from_usi('5c6d'))
    if fresh.fourfold() is not None:
        raise RuntimeError('fresh root unexpectedly retained previous history')
    lines = current + '\n' + initial + '\t' + prior + '\n'
    output = subprocess.run([args.engine, '--gps-restricted-certificate', '7', '1000000'], input=lines,
                            capture_output=True, text=True, check=True, timeout=30).stdout.splitlines()
    fields = [line.split('\t') for line in output]
    if len(fields) != 2 or fields[0][:2] != ['verified', '5c6d'] or fields[1][:2] != ['unknown', '-']:
        raise RuntimeError(f'history-dependent certificate result mismatch: {output}')
    print('same board, distinct histories: both bounds independently verified and node limit respected')
    print('fresh root verified; prior history makes its first move continuous-check repetition and remains unresolved')


if __name__ == '__main__':
    main()
