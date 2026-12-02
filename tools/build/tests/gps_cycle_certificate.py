"""Conservatively check a tsume position with a bounded, independent game graph.

This tool uses cshogi for legal move generation. Unexpanded positions are treated
as potentially winning for the attacker. A no-mate result therefore does not
depend on the status of any unexpanded position. Repetition history is omitted:
allowing further play after a repetition makes this a more permissive game for
the attacker. Counterchecking defenses are treated as optimistic frontier
edges, because this tool does not adjudicate continuous checking by the defender.
"""

import argparse
from collections import deque

UNKNOWN = -1  # 未展開の手は攻方が詰ませられると仮定する。


def possibly_mate(turns, children, attacker):
    """Least fixed point of possible mates; None or UNKNOWN is optimistic."""
    if not turns or len(turns) != len(children):
        raise ValueError("invalid graph")
    parents = [[] for _ in turns]
    remaining = [0] * len(turns)
    winning = [False] * len(turns)
    pending = deque()
    for node, moves in enumerate(children):
        if moves is None:
            winning[node] = True
            pending.append(node)
            continue
        remaining[node] = len(moves)
        for child in moves:
            if child == UNKNOWN:
                if turns[node] == attacker:
                    if not winning[node]:
                        winning[node] = True
                        pending.append(node)
                else:
                    remaining[node] -= 1
                continue
            if child < 0 or child >= len(turns):
                raise ValueError("invalid child")
            parents[child].append(node)
        if turns[node] != attacker and remaining[node] == 0:
            winning[node] = True
            pending.append(node)
    while pending:
        child = pending.popleft()
        for parent in parents[child]:
            if winning[parent]:
                continue
            if turns[parent] == attacker:
                winning[parent] = True
                pending.append(parent)
            else:
                remaining[parent] -= 1
                if remaining[parent] == 0:
                    winning[parent] = True
                    pending.append(parent)
    return winning[0]


def check_position(sfen, max_states):
    import cshogi

    if max_states < 1:
        raise ValueError("max_states must be positive")
    board = cshogi.Board(sfen)
    if not board.is_ok():
        raise ValueError("position is not accepted by cshogi")
    attacker = board.turn

    def key():
        # 手数は将棋盤面・手番・手駒の一致に影響しない。
        return " ".join(board.sfen().split()[:3])

    positions = [board.sfen()]
    indices = {key(): 0}
    turns = [attacker]
    children = [None]
    pending = deque([0])
    edge_count = 0
    while pending:
        node = pending.popleft()
        board.set_sfen(positions[node])
        moves = []
        for move in list(board.legal_moves):
            board.push(move)
            # 攻方は王手だけ、受方は全合法応手を使う。
            if board.turn != attacker and not board.is_check():
                board.pop()
                continue
            if board.turn == attacker and board.is_check():
                # 受方の連続王手による反則を扱わない。攻方有利な未展開として残す。
                board.pop()
                moves.append(UNKNOWN)
                continue
            state = key()
            child = indices.get(state)
            if child is None:
                if len(positions) >= max_states:
                    board.pop()
                    moves.append(UNKNOWN)
                    continue
                child = len(positions)
                indices[state] = child
                positions.append(board.sfen())
                turns.append(board.turn)
                children.append(None)
                pending.append(child)
            moves.append(child)
            board.pop()
        children[node] = moves
        edge_count += len(moves)
    frontier = sum(moves is None or UNKNOWN in moves for moves in children)
    result = "unknown" if possibly_mate(turns, children, attacker) else "nomate"
    return result, len(positions), frontier, edge_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sfen", help="root SFEN, quoted as one argument")
    parser.add_argument("--max-states", type=int, default=20000)
    args = parser.parse_args()
    result, states, frontier, edges = check_position(args.sfen, args.max_states)
    print(f"result={result} states={states} frontier={frontier} edges={edges}")


if __name__ == "__main__":
    main()
