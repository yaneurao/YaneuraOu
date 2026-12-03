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
        # Compute effects from the piece rules. Removing a checking piece
        # would be incorrect: it can reveal a different slider behind it.
        pieces = self.board.pieces
        king = self.board.king_square(self.board.turn)
        king_file, king_rank = divmod(king, 9)
        checkers = []
        for square, piece in enumerate(pieces):
            if not piece or (piece >= 16) == (self.board.turn == cshogi.WHITE):
                continue
            file, rank = divmod(square, 9)
            df, dr = king_file - file, king_rank - rank
            forward = 1 if piece >= 16 else -1
            kind = cshogi.piece_to_piece_type(piece)
            gold = ((dr == forward and abs(df) <= 1) or (dr == 0 and abs(df) == 1)
                    or (dr == -forward and df == 0))
            step = ((kind == cshogi.PAWN and df == 0 and dr == forward)
                    or (kind == cshogi.KNIGHT and abs(df) == 1 and dr == 2 * forward)
                    or (kind == cshogi.SILVER and ((dr == forward and abs(df) <= 1)
                                                   or (dr == -forward and abs(df) == 1)))
                    or (kind in (cshogi.GOLD, cshogi.PROM_PAWN, cshogi.PROM_LANCE,
                                 cshogi.PROM_KNIGHT, cshogi.PROM_SILVER) and gold)
                    or (kind == cshogi.KING and max(abs(df), abs(dr)) == 1)
                    or (kind == cshogi.PROM_BISHOP and abs(df) + abs(dr) == 1)
                    or (kind == cshogi.PROM_ROOK and abs(df) == 1 and abs(dr) == 1))
            diagonal = abs(df) == abs(dr) and df != 0
            straight = (df == 0) != (dr == 0)
            sliding = ((kind == cshogi.LANCE and df == 0 and dr * forward > 0)
                       or (kind in (cshogi.BISHOP, cshogi.PROM_BISHOP) and diagonal)
                       or (kind in (cshogi.ROOK, cshogi.PROM_ROOK) and straight))
            if sliding:
                distance = max(abs(df), abs(dr))
                sf = (df > 0) - (df < 0)
                sr = (dr > 0) - (dr < 0)
                sliding = all(not pieces[(file + sf * i) * 9 + rank + sr * i] for i in range(1, distance))
            if step or sliding:
                checkers.append(square)
        if bool(checkers) != self.board.is_check():
            raise RuntimeError(f'independent checking-piece calculation disagrees: {self.board.sfen()}')
        return checkers[0] if len(checkers) == 1 else None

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
