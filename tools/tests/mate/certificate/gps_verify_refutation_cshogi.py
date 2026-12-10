"""Independently check bounded mate refutations using legal moves and history."""

import cshogi

try:
    from .gps_shortest_five_verify import legal_move
    from .gps_verify_history_mate import HistoryVerifier, UNKNOWN
except ImportError:
    from gps_shortest_five_verify import legal_move
    from gps_verify_history_mate import HistoryVerifier, UNKNOWN


def verify_refutation(position, rows, max_plies, *, history=(),
                      path_factory=HistoryVerifier, move_lookup=legal_move, progress=None):
    """Check all attacks and one defense per node; return count and deepest ply."""
    if not rows or rows[0][0] != 'root' or max_plies < 0:
        raise ValueError('invalid refutation root or depth')
    path = path_factory(position, history, 1)
    visited = set()
    deepest = 0

    def visit(index, depth):
        nonlocal deepest
        if not 0 <= index < len(rows) or index in visited or depth > max_plies:
            raise ValueError('invalid or reused refutation node')
        visited.add(index)
        if progress and len(visited) % 10000 == 0:
            progress(len(visited), len(rows))
        deepest = max(deepest, depth)
        _, children = rows[index]
        repetition = path.fourfold()
        if repetition is UNKNOWN:
            raise ValueError('unresolved repetition')
        if repetition == 'not-mate':
            if children:
                raise ValueError('repetition must be a leaf')
            return
        attacking = path.board.turn == path.attacker
        shortcut = attacking and hasattr(path, 'checking_moves')
        legal = list(path.board.legal_moves) if attacking and not shortcut else []
        if not attacking:
            if not path.board.is_check():
                raise ValueError('defender is not in check')
            # 玉方は反証に使う一手だけを後で個別に検証する。
            # 終端を含め、合法な逃げが少なくとも1手あることだけ先に確かめる。
            if next(iter(path.board.legal_moves), None) is None:
                raise ValueError('mate is not a refutation')
        if depth == max_plies:
            if children:
                raise ValueError('depth limit must be a leaf')
            return
        if attacking:
            if shortcut:
                attacks = path.checking_moves()
            else:
                attacks = set()
                for move in legal:
                    path.push(move)
                    if path.board.is_check():
                        attacks.add(move)
                    path.pop()
            if len(children) != len(attacks):
                raise ValueError('missing or extra checking attack')
        elif len(children) != 1:
            raise ValueError('defender must choose one escape')
        seen = set()
        for child in children:
            if not 0 <= child < len(rows):
                raise ValueError('invalid child index')
            token = rows[child][0]
            move = move_lookup(path.board, token)
            if move is None or move in seen:
                raise ValueError('illegal or duplicate move')
            seen.add(move)
            if attacking and move not in attacks:
                raise ValueError('attack is not check')
            path.push(move)
            visit(child, depth + 1)
            path.pop()
        if attacking and seen != attacks:
            raise ValueError('checking attacks are incomplete')

    visit(0, 0)
    if len(visited) != len(rows):
        raise ValueError('unreachable refutation nodes')
    return len(visited), deepest
