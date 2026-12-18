"""Independently check whether selected first checks force mate within a depth.

Input files are JSON Lines produced by gps_position_parallel_corpus.py. The
independent search considers every defense and rejects any repeated position.
A depth-limited failure does not refute a longer returned line.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import cshogi

from gps_shortest_five_verify import legal_move
from gps_verify_history_mate import HistoryVerifier, UNKNOWN


class NoRepeatedPosition(HistoryVerifier):
    def __init__(self, *args, fast=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.fast = fast
        self.hint_solver = None

    def fourfold(self):
        key = self.states[-1][0]
        return 'not-mate' if any(state[0] == key for state in self.states[:-1]) else None

    def immediate_candidate(self):
        return self.board.mate_move_in_1ply()

    def order_attacks(self, moves):
        if self.hint_solver is not None and moves:
            hint = self.hint_solver.get_move(self.board)
            if hint in moves:
                moves.remove(hint)
                moves.insert(0, hint)
        return moves

    def search(self, remaining):
        # The helper can miss a mate: use it only as a verified candidate and
        # retain complete legal-move enumeration when it does not succeed.
        if self.fast and remaining > 0 and self.board.turn == self.attacker:
            if self.nodes >= self.node_limit:
                return UNKNOWN
            move = self.immediate_candidate()
            if move and self.board.is_legal(move):
                self.push(move)
                mate = (self.fourfold() is None and self.board.is_check()
                        and not list(self.board.legal_moves))
                self.pop()
                if mate:
                    # Count the attacking position and the terminal child.
                    self.nodes += 1
                    if self.nodes >= self.node_limit:
                        return UNKNOWN
                    self.nodes += 1
                    return 1
        return super().search(remaining)


def verify_first_move(sfen, token, depth, node_limit, *, fast=True, hint_node_limit=0, hint_stats=None):
    """Return proof status and visited nodes; the first move is fixed."""
    verifier = NoRepeatedPosition(sfen, [], node_limit, any_mate=True, fast=fast)
    move = legal_move(verifier.board, token)
    if move is None:
        return 'invalid-first-move', 0
    verifier.push(move)
    if not verifier.board.is_check() or verifier.fourfold() is not None:
        return 'invalid-first-move', 0
    if hint_node_limit and depth > 1:
        # This solver's repetition policy differs. Its result is never accepted
        # as proof: only a legal-move ordering hint is used below.
        before = verifier.board.sfen()
        hint_solver = cshogi.DfPn(depth=depth - 1, nodes=hint_node_limit)
        hint_found = hint_solver.search_andnode(verifier.board)
        if verifier.board.sfen() != before:
            raise RuntimeError('hint solver did not restore its position')
        if hint_stats is not None:
            hint_stats.update(found=bool(hint_found), nodes=hint_solver.searched_node)
        if hint_found:
            verifier.hint_solver = hint_solver
        else:
            del hint_solver
    result = verifier.search(depth - 1)
    if result is UNKNOWN:
        return 'unresolved', verifier.nodes
    if result is None:
        return 'not-proven-within-depth', verifier.nodes
    return 'verified', verifier.nodes


def contradicts_returned_line(status, line_plies, depth, assert_line_bound=False):
    # A line alone does not guarantee an upper bound against all defenses.
    return (status == 'invalid-first-move'
            or (assert_line_bound and status == 'not-proven-within-depth' and line_plies <= depth))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, nargs='+')
    parser.add_argument('--depth', type=int, default=7)
    parser.add_argument('--line-depth', action='store_true',
                        help='use the returned line length as the proof depth for each row')
    parser.add_argument('--assert-line-bound', action='store_true',
                        help='treat a failed proof as an error when the solver guarantees the line is a depth bound')
    parser.add_argument('--no-fast', action='store_true',
                        help='disable the verified one-ply candidate and enumerate every legal move')
    parser.add_argument('--hint-node-limit', type=int, default=0,
                        help='use cshogi df-pn for move ordering only, with its own node limit; 0 disables it')
    parser.add_argument('--node-limit', type=int, default=200000)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.depth < 1 or args.node_limit < 1 or not 0 <= args.hint_node_limit <= 0xffffffff:
        parser.error('depth and node limit must be positive; hint limit must fit in uint32')
    if any(path.resolve() == args.output.resolve() for path in args.results):
        parser.error('output must differ from input')

    cache = {}
    counts = Counter()
    contradictions = 0
    with args.output.open('w', encoding='utf-8') as output:
        for path in args.results:
            with path.open(encoding='utf-8') as stream:
                for line_number, raw in enumerate(stream, 1):
                    row = json.loads(raw)
                    if (row.get('status') != 'verified line' or not row.get('moves')
                            or not isinstance(row.get('threads'), int)):
                        raise ValueError(f'{path}:{line_number}: expected a verified mate line')
                    sfen, first = row['sfen'], row['moves'][0]
                    depth = len(row['moves']) if args.line_depth else args.depth
                    key = (sfen, first, depth)
                    if key not in cache:
                        hint_stats = {}
                        status, nodes = verify_first_move(sfen, first, depth, args.node_limit,
                                                          fast=not args.no_fast,
                                                          hint_node_limit=args.hint_node_limit,
                                                          hint_stats=hint_stats)
                        cache[key] = status, nodes, hint_stats
                    status, nodes, hint_stats = cache[key]
                    contradiction = contradicts_returned_line(status, len(row['moves']), depth,
                                                              args.assert_line_bound)
                    contradictions += int(contradiction)
                    counts[(row.get('threads'), status)] += 1
                    output.write(json.dumps(dict(label=row['label'], sfen=sfen, threads=row.get('threads'),
                                                 first_move=first, line_plies=len(row['moves']),
                                                 proof_depth=depth, status=status, nodes=nodes,
                                                 hint=hint_stats,
                                                 contradiction=contradiction), ensure_ascii=False) + '\n')
                    output.flush()
    summary = {f'{threads}:{status}': count for (threads, status), count in sorted(counts.items())}
    print(json.dumps(dict(unique_checks=len(cache), counts=summary, contradictions=contradictions),
                     ensure_ascii=False), flush=True)
    if contradictions:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
