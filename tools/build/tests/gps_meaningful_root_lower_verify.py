#!/usr/bin/env python3
"""Cross-check root lower bounds with independently selected meaningful defenses."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess

import cshogi


class MeaningfulLower:
    def __init__(self, sfen, limit, king_only=False):
        self.board = cshogi.Board(sfen)
        self.limit = limit
        self.nodes = 0
        self.king_only = king_only
        self.path = [self.board.sfen().rsplit(' ', 1)[0]]

    def enter(self, move):
        self.board.push(move)
        key = self.board.sfen().rsplit(' ', 1)[0]
        self.path.append(key)
        return self.path.count(key) < 4

    def leave(self):
        self.path.pop()
        self.board.pop()

    def consume(self):
        if self.nodes >= self.limit:
            return False
        self.nodes += 1
        return True

    def attack(self, remaining):
        if not self.consume():
            return None
        for move in list(self.board.legal_moves):
            valid = self.enter(move)
            if self.board.is_check():
                answer = self.defend(remaining - 1) if valid else None
                self.leave()
                if answer is not True:
                    return answer
            else:
                self.leave()
        return True

    def sole_checker(self):
        # Removing the sole checker must remove check. If another checker is
        # revealed, conservatively omit checker captures from this test.
        pieces = self.board.pieces
        candidates = []
        for square, piece in enumerate(pieces):
            if not piece or (piece >= 16) == (self.board.turn == cshogi.WHITE) or piece in (cshogi.BKING, cshogi.WKING):
                continue
            changed = pieces.copy()
            changed[square] = cshogi.NONE
            probe = self.board.copy()
            probe.set_pieces(changed, self.board.pieces_in_hand)
            if not probe.is_check():
                candidates.append(square)
        return candidates[0] if len(candidates) == 1 else None

    def defend(self, remaining):
        if not self.consume():
            return None
        king = self.board.king_square(self.board.turn)
        checker = None if self.king_only else self.sole_checker()
        unresolved = False
        for move in list(self.board.legal_moves):
            if cshogi.move_is_drop(move) or (cshogi.move_from(move) != king and cshogi.move_to(move) != checker):
                continue
            valid = self.enter(move)
            answer = (True if remaining == 0 else self.attack(remaining - 1)) if valid else None
            self.leave()
            if answer is True:
                return True
            unresolved |= answer is None
        return None if unresolved else False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('positions', type=Path)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--depth', type=int, default=3)
    parser.add_argument('--nodes', type=int, default=100000)
    parser.add_argument('--verify-nodes', type=int, default=200000)
    parser.add_argument('--responses', action='store_true')
    args = parser.parse_args()
    if args.count <= 0 or args.nodes <= 0 or args.verify_nodes <= 0 or args.depth <= 0 or args.depth % 2 != 1:
        parser.error('invalid count, depth or node limit')
    rows = args.positions.read_text().splitlines()[:args.count]
    output = subprocess.run([args.engine, '--gps-root-meaningful-lower', str(args.depth), str(args.nodes)],
                            input='\n'.join(rows) + '\n', capture_output=True, text=True,
                            check=True, timeout=120).stdout.splitlines()
    if len(output) != len(rows):
        raise RuntimeError('unexpected output count')
    sampled = None
    if args.responses:
        sampled = subprocess.run([args.engine, '--gps-root-meaningful-lower', str(args.depth), str(args.nodes), 'responses'],
                                 input='\n'.join(rows) + '\n', capture_output=True, text=True,
                                 check=True, timeout=120).stdout.splitlines()
        if len(sampled) != len(rows):
            raise RuntimeError('unexpected response count')
    counts = Counter()
    for row, (sfen, result) in enumerate(zip(rows, output), 1):
        fields = result.split('\t')
        if len(fields) != 3 or fields[0] not in ('proven', 'unknown', 'limit'):
            raise RuntimeError(f'invalid row {row}: {result}')
        counts[fields[0]] += 1
        if sampled is not None:
            extra = sampled[row - 1].split('\t')
            expected_fields = 4 if fields[0] == 'proven' else 3
            if extra[:3] != fields or len(extra) != expected_fields:
                raise RuntimeError(f'response sampling changed proof row {row}')
            if fields[0] == 'proven':
                responses = [pair.split(':') for pair in extra[3].split()]
                if any(len(pair) != 2 for pair in responses) or len(responses) != int(fields[2]):
                    raise RuntimeError(f'invalid response list row {row}')
                board = cshogi.Board(sfen)
                checks = set()
                for attack in list(board.legal_moves):
                    board.push(attack)
                    if board.is_check():
                        checks.add(cshogi.move_to_usi(attack))
                    board.pop()
                if len({pair[0] for pair in responses}) != len(responses) or {pair[0] for pair in responses} != checks:
                    raise RuntimeError(f'responses do not cover all checks row {row}')
                for attack, defense in responses:
                    check = MeaningfulLower(sfen, args.verify_nodes)
                    if not check.enter(check.board.move_from_usi(attack)):
                        raise RuntimeError(f'first attack repeats row {row}')
                    move = check.board.move_from_usi(defense)
                    if not move or not check.board.is_legal(move) or cshogi.move_is_drop(move):
                        raise RuntimeError(f'illegal response row {row}: {defense}')
                    king = check.board.king_square(check.board.turn)
                    if cshogi.move_from(move) != king and cshogi.move_to(move) != check.sole_checker():
                        counts['response_unconfirmed'] += 1
                        continue
                    if not check.enter(move):
                        raise RuntimeError(f'response repeats row {row}')
                    outcome = True if args.depth == 1 else check.attack(args.depth - 2)
                    counts['response_verified' if outcome is True else 'response_unconfirmed'] += 1
        if fields[0] == 'proven':
            check = MeaningfulLower(sfen, args.verify_nodes)
            if check.attack(args.depth) is True:
                counts['independently_verified'] += 1
            else:
                # Hidden checkers and verification limits remain inconclusive.
                counts['verification_unconfirmed'] += 1
    print(f'positions={len(rows)} ' + ' '.join(f'{k}={v}' for k, v in sorted(counts.items())))


if __name__ == '__main__':
    main()
