"""Verify saved mate certificates after a specified checking move.

Example: python3 tools/tests/mate/certificate/verify_gps_threshold_proof.py proof.json
Requires cshogi. Any repeated position is conservatively treated as non-mate.
"""
import argparse
import json
from pathlib import Path

import cshogi

from gps_verify_certificate_cshogi import verify_certificate
from gps_verify_history_mate import HistoryVerifier


class NoRepeatedPosition(HistoryVerifier):
    def fourfold(self):
        key = self.states[-1][0]
        return 'not-mate' if any(state[0] == key for state in self.states[:-1]) else None


def verify(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    sfen = data['sfen']
    board = cshogi.Board(sfen)
    if not board.is_ok():
        raise ValueError('invalid starting position')
    history = data.get('history')
    first = history[0] if history else data['first_move']
    first_move = board.move_from_usi(first)
    if not board.is_legal(first_move):
        raise ValueError('illegal first move')
    board.push(first_move)
    if not board.is_check():
        raise ValueError('first move does not check')
    legal = {cshogi.move_to_usi(move) for move in board.legal_moves}
    if not legal:
        raise ValueError('first move already mates; no defense certificates needed')
    if history:
        if len(history) != 2 or legal != {history[1]}:
            raise ValueError('history does not contain the unique legal defense')
        defenses = [{'defense': history[1], 'nodes': data['nodes']}]
        max_depth = data['max_plies_after_history']
    else:
        defenses = data['defenses']
        max_depth = data['max_plies_after_defense']
    supplied = [entry['defense'] for entry in defenses]
    if len(supplied) != len(set(supplied)) or set(supplied) != legal:
        raise ValueError('missing, extra, or duplicate defenses')
    total = 0
    deepest = 0
    for entry in defenses:
        prefix = NoRepeatedPosition(sfen, [first, entry['defense']], 1)
        if len({state[0] for state in prefix.states}) != len(prefix.states):
            raise ValueError('position repeats before certificate root')
        rows = [(node['move'], node['children']) for node in entry['nodes']]
        count, depth = verify_certificate(sfen, rows, max_depth,
                                          history=[first, entry['defense']],
                                          path_factory=NoRepeatedPosition)
        total += count
        deepest = max(deepest, depth)
    return len(defenses), total, deepest + 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificates', nargs='+', type=Path)
    args = parser.parse_args()
    for path in args.certificates:
        defenses, nodes, depth = verify(path)
        print(f'{path}: verified; defenses={defenses} nodes={nodes} max_plies={depth}')


if __name__ == '__main__':
    main()
