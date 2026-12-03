"""Independently check a mate proof tree using cshogi's legal move generator."""

from gps_shortest_five_verify import legal_move
from gps_verify_history_mate import HistoryVerifier


def verify_certificate(position, rows, max_plies, *, history=()):
    """Check every defense and one checking attack per node; return (nodes, max depth)."""
    if not rows or rows[0][0] != 'root' or max_plies < 0:
        raise ValueError('invalid certificate root or depth')
    path = HistoryVerifier(position, history, 1)
    visited = set()
    deepest = 0

    def visit(index, depth):
        nonlocal deepest
        if not 0 <= index < len(rows) or index in visited or depth > max_plies:
            raise ValueError('invalid or reused certificate node')
        visited.add(index)
        _, children = rows[index]
        attacking = path.board.turn == path.attacker
        legal = list(path.board.legal_moves)
        if not attacking and not path.board.is_check():
            raise ValueError('defender is not in check')
        if not attacking and not legal:
            if children:
                raise ValueError('mate leaf has children')
            deepest = max(deepest, depth)
            return
        if depth == max_plies or (attacking and len(children) != 1):
            raise ValueError('missing attack or depth exceeded')
        if not attacking and len(children) != len(legal):
            raise ValueError('missing or extra defense')
        seen = set()
        for child in children:
            if not 0 <= child < len(rows):
                raise ValueError('invalid child index')
            token = rows[child][0]
            move = legal_move(path.board, token)
            if move is None or move in seen:
                raise ValueError('illegal or duplicate move')
            seen.add(move)
            path.push(move)
            if (attacking and not path.board.is_check()) or path.fourfold() is not None:
                raise ValueError('attack does not check or history repeats')
            visit(child, depth + 1)
            path.pop()
        if not attacking and seen != set(legal):
            raise ValueError('defenses are incomplete')

    visit(0, 0)
    if len(visited) != len(rows):
        raise ValueError('unreachable certificate nodes')
    return len(visited), deepest
