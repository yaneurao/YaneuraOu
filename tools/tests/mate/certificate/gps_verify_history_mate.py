"""Exhaustively verify short mate lines while retaining the supplied legal history."""

import argparse
from collections import Counter
from pathlib import Path

import cshogi

try:
    from .gps_shortest_five_verify import legal_move
except ImportError:
    from gps_shortest_five_verify import legal_move


UNKNOWN = object()


class HistoryVerifier:
    def __init__(self, sfen, history, node_limit, *, prune_longer_attacks=False, any_mate=False):
        self.board = cshogi.Board(sfen)
        if not self.board.is_ok():
            raise ValueError("invalid starting position")
        self.states = [self.snapshot()]
        self.node_limit = node_limit
        self.nodes = 0
        self.prune_longer_attacks = prune_longer_attacks
        self.any_mate = any_mate
        for token in history:
            move = legal_move(self.board, token)
            if move is None:
                raise ValueError(f"illegal history move: {token}")
            self.push(move)
            if sum(state[0] == self.states[-1][0] for state in self.states) >= 4:
                raise ValueError("history continues to or beyond a fourth occurrence")
        self.attacker = self.board.turn

    def snapshot(self):
        return self.board.sfen().rsplit(" ", 1)[0], self.board.turn, self.board.is_check()

    def push(self, move):
        self.board.push(move)
        self.states.append(self.snapshot())

    def pop(self):
        self.states.pop()
        self.board.pop()

    def fourfold(self):
        key = self.states[-1][0]
        occurrences = [index for index, state in enumerate(self.states) if state[0] == key]
        if len(occurrences) < 4:
            return None
        saw = [False, False]
        checks = [True, True]
        for _, turn, checked in self.states[occurrences[-4] + 1:]:
            mover = 1 - turn
            saw[mover] = True
            checks[mover] &= checked
        if not all(saw):
            return UNKNOWN
        if not any(checks) or (checks[self.attacker] and not checks[1 - self.attacker]):
            return "not-mate"
        return UNKNOWN

    def order_attacks(self, moves):
        """Optional ordering only; callers must still validate every candidate."""
        return moves

    def search(self, remaining):
        if self.nodes >= self.node_limit:
            return UNKNOWN
        self.nodes += 1
        attacking = self.board.turn == self.attacker
        moves = list(self.board.legal_moves)
        if not attacking:
            if not self.board.is_check():
                return UNKNOWN
            if not moves:
                return 0
        if remaining == 0:
            return None
        if attacking:
            moves = self.order_attacks(moves)
        best = None
        unresolved = False
        for move in moves:
            self.push(move)
            if attacking and not self.board.is_check():
                self.pop()
                continue
            repetition = self.fourfold()
            # Once an attack is known, only a strictly shorter one can improve it.
            # Defenses still examine every legal reply at the requested depth.
            child_depth = remaining - 1
            if self.prune_longer_attacks and attacking and best is not None:
                child_depth = min(child_depth, best - 2)
            child = (UNKNOWN if repetition is UNKNOWN else None if repetition == "not-mate"
                     else self.search(child_depth))
            self.pop()
            if child is UNKNOWN:
                unresolved = True
                continue
            if child is None:
                if not attacking:
                    return None
                continue
            length = child + 1
            best = length if best is None else (min(best, length) if attacking else max(best, length))
            # For existence, one proven checking move suffices. Its length
            # is an upper bound only, not necessarily the shortest mate.
            if attacking and (self.any_mate or best == 1):
                return best
        return UNKNOWN if unresolved else best

    def verify(self, tokens):
        if self.any_mate:
            raise ValueError("optimal-line verification requires shortest attack search")
        if not tokens or len(tokens) % 2 == 0:
            return "invalid"
        for index, token in enumerate(tokens):
            remaining = len(tokens) - index
            best = self.search(remaining)
            if best is UNKNOWN:
                return "unresolved"
            if best != remaining:
                return "not-optimal"
            move = legal_move(self.board, token)
            if move is None:
                return "invalid"
            attacking = self.board.turn == self.attacker
            self.push(move)
            if attacking and not self.board.is_check():
                return "invalid"
            if self.fourfold() is not None:
                return "invalid"
        if not self.board.is_check() or list(self.board.legal_moves):
            return "invalid"
        return "exact"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("histories", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--node-limit", type=int, default=1000000)
    args = parser.parse_args()
    if args.node_limit < 1:
        parser.error("node limit must be positive")
    histories = args.histories.read_text(encoding="utf-8").splitlines()
    rows = args.results.read_text(encoding="utf-8").splitlines()
    if not histories or len(histories) != len(rows):
        raise ValueError("histories and results must have the same nonzero number of lines")
    counts = Counter()
    for index, (history, row) in enumerate(zip(histories, rows)):
        fields, output = history.split("\t"), row.split("\t")
        if len(fields) != 2 or len(output) != 4 or output[0] != str(index) or output[2] != "1":
            raise ValueError(f"line {index + 1}: invalid history or result")
        result = output[3].strip()
        verifier = HistoryVerifier(fields[0], fields[1].split(), args.node_limit)
        if result == "none":
            counts["search-unresolved"] += 1
            continue
        if result in ("nomate", "timeout"):
            raise ValueError(f"line {index + 1}: unsupported result {result}")
        status = verifier.verify(result.split())
        counts[status] += 1
        if status not in ("exact", "unresolved"):
            print(f"line {index + 1}: {status}: {result}", flush=True)
    print(" ".join(f"{key}={value}" for key, value in sorted(counts.items())))
    if counts["invalid"] or counts["not-optimal"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
