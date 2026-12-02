"""Independently check positions used by the captured-piece reservation study."""

import cshogi


def mate_with_reserved_piece(sfen, depth, reserved):
    board = cshogi.Board(sfen)
    if not board.is_ok():
        raise RuntimeError('invalid fixture')
    attacker = board.turn
    nodes = 0

    def search(remaining):
        nonlocal nodes
        nodes += 1
        attacking = board.turn == attacker
        moves = list(board.legal_moves)
        if not attacking:
            if not board.is_check():
                raise RuntimeError('defender not checked')
            if not moves:
                return True
        if not remaining:
            return False
        for move in moves:
            if (attacking and reserved is not None and cshogi.move_is_drop(move)
                    and cshogi.move_drop_hand_piece(move) == reserved
                    and board.pieces_in_hand[attacker][reserved] <= 1):
                continue
            board.push(move)
            result = (not attacking or board.is_check()) and search(remaining - 1)
            board.pop()
            if attacking and result:
                return True
            if not attacking and not result:
                return False
        return not attacking

    answer = search(depth)
    return answer, nodes


def main():
    # 玉方に歩を戻すと、新たな合駒が合法になることを別の指し手生成で確認する。
    actual = cshogi.Board('k8/9/9/9/9/9/R8/9/8K w P 1')
    returned = cshogi.Board('k8/9/9/9/9/9/R8/9/8K w p 1')
    if not actual.is_ok() or not returned.is_ok():
        raise RuntimeError('invalid returned-piece fixture')
    before = {cshogi.move_to_usi(move) for move in actual.legal_moves}
    after = {cshogi.move_to_usi(move) for move in returned.legal_moves}
    if 'P*9f' in before or 'P*9f' not in after:
        raise RuntimeError('returned pawn did not change defender moves')
    print('returning a pawn enables the defense P*9f', flush=True)
    gold = cshogi.HAND_PIECE_SYMBOLS.index('g')
    positions = (
        ('l4+R2l/5S3/p2k1pnpp/2Pppb3/6p1P/P2s5/NP2+nPPR1/2+bS2GK1/L6NL b GSP2g4p 95', 1, False),
        ('l4+R2l/5S3/p2k1pnpp/2Pppb3/6p1P/P2s5/NP2+nPPR1/2+bS2GK1/L6NL b 2GSPg4p 95', 1, True),
        ('ln1g4l/1r2P4/p2p2kPP/2p6/1p2NP2p/2P4b1/PP1P+p2s1/KS2+r4/LNg5L w SPb2gsn3p 114', 5, False),
    )
    for sfen, depth, expected_reserved in positions:
        normal, normal_nodes = mate_with_reserved_piece(sfen, depth, None)
        held, held_nodes = mate_with_reserved_piece(sfen, depth, gold)
        if not normal or held != expected_reserved:
            raise RuntimeError(f'reservation disagreement at depth {depth}')
        print(f'depth={depth} normal={normal} reserved={held} nodes={normal_nodes}/{held_nodes}', flush=True)


if __name__ == '__main__':
    main()
