"""Verify a one-king bounded refutation using python-shogi, independently of cshogi."""

import argparse
from pathlib import Path

try:
    import shogi
except ImportError as exc:
    raise SystemExit('this independent check requires python-shogi') from exc


def verify_one_king_refutation(position, rows, max_plies, *, progress=False):
    if not rows or rows[0][0] != 'root' or max_plies < 0:
        raise ValueError('invalid refutation root or depth')
    board = shogi.Board(position)
    attacker = board.turn
    if board.king_squares[attacker] is not None or board.king_squares[attacker ^ 1] is None:
        raise ValueError('expected an absent attacking king and a defending king')
    # SFEN's move number does not contribute to repetition identity.
    states = [(tuple(board.sfen().split()[:3]), board.turn, board.is_check())]
    visited = set()
    deepest = 0

    def push(move):
        board.push(move)
        states.append((tuple(board.sfen().split()[:3]), board.turn, board.is_check()))

    def pop():
        states.pop()
        board.pop()

    def repetition():
        key = states[-1][0]
        matches = [index for index, state in enumerate(states) if state[0] == key]
        if len(matches) < 4:
            return None
        saw, checks = [False, False], [True, True]
        for _, turn, checked in states[matches[-4] + 1:]:
            mover = turn ^ 1
            saw[mover] = True
            checks[mover] &= checked
        if not all(saw):
            return 'unknown'
        if not any(checks) or (checks[attacker] and not checks[attacker ^ 1]):
            return 'not-mate'
        return 'unknown'

    def visit(index, depth):
        nonlocal deepest
        if not 0 <= index < len(rows) or index in visited or depth > max_plies:
            raise ValueError('invalid or reused refutation node')
        visited.add(index)
        if progress and len(visited) % 10000 == 0:
            print(f'checked {len(visited)}/{len(rows)}', flush=True)
        deepest = max(deepest, depth)
        _, children = rows[index]
        repeated = repetition()
        if repeated == 'unknown':
            raise ValueError('unresolved repetition')
        if repeated == 'not-mate':
            if children:
                raise ValueError('repetition must be a leaf')
            return
        attacking = board.turn == attacker
        if not attacking:
            if not board.is_check():
                raise ValueError('defender is not in check')
            legal = {move.usi(): move for move in board.legal_moves}
            if not legal:
                raise ValueError('mate is not a refutation')
        if depth == max_plies:
            if children:
                raise ValueError('depth limit must be a leaf')
            return
        if attacking:
            # Filtering pseudo-legal moves by check first avoids running the
            # pawn-drop and king-safety checks on nonchecking moves.
            legal = {}
            for move in board.pseudo_legal_moves:
                board.push(move)
                checking = board.is_check()
                board.pop()
                if checking and board.is_legal(move):
                    legal[move.usi()] = move
            if len(children) != len(legal):
                raise ValueError(f'missing or extra attack at node {index}: tree={len(children)} legal={len(legal)}')
        elif len(children) != 1:
            raise ValueError('defender must choose one escape')
        seen = set()
        for child in children:
            if not 0 <= child < len(rows):
                raise ValueError('invalid child index')
            token = rows[child][0]
            move = legal.get(token)
            if move is None or token in seen:
                raise ValueError(f'illegal, nonchecking or duplicate move at node {index}: {token}')
            seen.add(token)
            push(move)
            visit(child, depth + 1)
            pop()
        if attacking and seen != set(legal):
            raise ValueError(f'checking attacks incomplete at node {index}')

    visit(0, 0)
    if len(visited) != len(rows):
        raise ValueError('unreachable refutation nodes')
    return len(visited), deepest


def verify_one_king_mate_line(position, tokens):
    """Check a complete line; this alone does not establish optimal play."""
    board = shogi.Board(position)
    attacker = board.turn
    if (not tokens or len(tokens) % 2 == 0 or board.king_squares[attacker] is not None
            or board.king_squares[attacker ^ 1] is None):
        raise ValueError('invalid one-king mate line')
    counts = {tuple(board.sfen().split()[:3]): 1}
    for index, token in enumerate(tokens):
        try:
            move = shogi.Move.from_usi(token)
        except ValueError as exc:
            raise ValueError(f'invalid move at ply {index + 1}') from exc
        if move not in board.legal_moves:
            raise ValueError(f'illegal move at ply {index + 1}')
        board.push(move)
        if index % 2 == 0 and not board.is_check():
            raise ValueError(f'attack is not check at ply {index + 1}')
        key = tuple(board.sfen().split()[:3])
        counts[key] = counts.get(key, 0) + 1
        if counts[key] >= 4:
            raise ValueError('mate line reaches a fourth occurrence')
    if not board.is_check() or any(board.legal_moves):
        raise ValueError('line does not end in mate')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('position', type=Path, help='file containing the root SFEN')
    parser.add_argument('refutation', type=Path, help='output from historydfpn21refutation')
    parser.add_argument('--depth', type=int, default=21)
    parser.add_argument('--progress', action='store_true')
    args = parser.parse_args()
    rows = []
    lines = args.refutation.read_text().splitlines()
    fields = lines[0].split('\t') if lines else []
    if len(fields) != 5 or fields[2] != '1' or fields[3:] != ['none', 'none']:
        raise ValueError('invalid or incomplete refutation result')
    for line in lines[1:]:
        cells = line.split('\t')
        if len(cells) < 3 or cells[0] != 'refutation' or int(cells[1]) != len(rows):
            raise ValueError('malformed refutation')
        rows.append((cells[2], [int(child) for child in cells[3:]]))
    count, depth = verify_one_king_refutation(args.position.read_text().strip(), rows, args.depth,
                                               progress=args.progress)
    print(f'independently verified {count} nodes, deepest ply {depth}')


if __name__ == '__main__':
    main()
