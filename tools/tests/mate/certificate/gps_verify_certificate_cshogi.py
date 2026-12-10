"""Independently check a mate proof tree using cshogi's legal move generator."""

import cshogi

try:
    from .gps_shortest_five_verify import legal_move
    from .gps_verify_history_mate import HistoryVerifier
except ImportError:
    from gps_shortest_five_verify import legal_move
    from gps_verify_history_mate import HistoryVerifier


def verify_certificate(position, rows, max_plies, *, history=(),
                       path_factory=HistoryVerifier, move_lookup=legal_move, progress=None):
    """Check every defense and one checking attack per node; return (nodes, max depth)."""
    if not rows or rows[0][0] != 'root' or max_plies < 0:
        raise ValueError('invalid certificate root or depth')
    path = path_factory(position, history, 1)
    visited = set()
    deepest = 0

    def visit(index, depth):
        nonlocal deepest
        if not 0 <= index < len(rows) or index in visited or depth > max_plies:
            raise ValueError('invalid or reused certificate node')
        visited.add(index)
        if progress and len(visited) % 10000 == 0:
            progress(len(visited), len(rows))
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
            move = move_lookup(path.board, token)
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


def verify_one_king_certificate_with_added_king(position, augmented, rows, max_plies, king_square):
    """Check a black-attacker one-king proof against an inert, added black king.

    cshogi does not treat the original as a valid position, so black moves are
    checked on the augmented board. Both boards are replayed, their other
    pieces and hands compared, and every white defense set checked on both.
    """
    count, deepest = verify_certificate(augmented, rows, max_plies)
    original = cshogi.Board(position)
    added = cshogi.Board(augmented)
    if (original.turn != cshogi.BLACK or added.turn != cshogi.BLACK
            or sum(original.piece(sq) == cshogi.BKING for sq in range(81)) != 0
            or added.piece(king_square) != cshogi.BKING or original.piece(king_square) != cshogi.NONE):
        raise ValueError('unexpected attacking king configuration')
    visited = 0

    def visit(index):
        nonlocal visited
        visited += 1
        if original.piece(king_square) != cshogi.NONE or added.piece(king_square) != cshogi.BKING:
            raise ValueError('added king moved or its square was used')
        if original.sfen().split()[1:3] != added.sfen().split()[1:3]:
            raise ValueError('turn or hands differ')
        if any(original.piece(sq) != added.piece(sq) for sq in range(81) if sq != king_square):
            raise ValueError('positions differ beyond added king')
        if original.turn == cshogi.WHITE:
            if original.is_check() != added.is_check():
                raise ValueError('defender check differs')
            one = {cshogi.move_to_usi(move) for move in original.legal_moves}
            two = {cshogi.move_to_usi(move) for move in added.legal_moves}
            if one != two:
                raise ValueError('defender move sets differ')
        for child in rows[index][1]:
            token = rows[child][0]
            added_move = legal_move(added, token)
            original_move = added_move if original.turn == cshogi.BLACK else legal_move(original, token)
            if added_move is None or original_move is None:
                raise ValueError('proof move cannot be replayed on both boards')
            original.push(original_move)
            added.push(added_move)
            visit(child)
            original.pop()
            added.pop()

    visit(0)
    if visited != count:
        raise ValueError('proof traversal differs')
    return count, deepest
