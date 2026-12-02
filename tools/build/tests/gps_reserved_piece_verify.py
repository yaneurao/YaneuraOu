"""Independently check positions used by the captured-piece reservation study."""

import cshogi

from gps_verify_history_mate import HistoryVerifier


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
    # 玉方の全応手を含む3手詰めで、歩を返した仮想局面も独立に確認する。
    three_virtual = ('l5+R1l/4kS3/p4pnpp/2Pppb3/6p1P/P2s5/'
                     'NP2+nPPR1/2+bS2GK1/L6NL b 3GS5p 93')
    verifier = HistoryVerifier(three_virtual, [], 100000, prune_longer_attacks=True)
    if verifier.search(3) != 3:
        raise RuntimeError('virtual three-ply mate not independently confirmed')
    print(f'virtual three-ply mate independently confirmed ({verifier.nodes} nodes)', flush=True)
    # 仮想側にしかない歩合は実側では指せず、安全側では未確定とする。
    actual = cshogi.Board('2+N2l3/3Pn4/kSK6/9/2B2b3/p8/1g7/9/9 w P 20')
    hypothetical = cshogi.Board('2+N2l3/3Pn4/kSK6/9/2B2b3/p8/1g7/9/9 w p 20')
    if (list(actual.legal_moves) or
            [cshogi.move_to_usi(move) for move in hypothetical.legal_moves] != ['P*8d']):
        raise RuntimeError('unexpected virtual-only defense fixture')
    print('P*8d exists only in the virtual position', flush=True)
    # 実履歴2回と仮想局面は持駒が違うため別局面。仮想側の4回目を検出する。
    cycle = ('1i1h', '9a9b', '1h1i', '9b9a')
    actual_history = cshogi.Board('k8/9/9/9/4R4/9/9/9/8K b P 1')
    states = [actual_history.sfen().rsplit(' ', 1)[0]]
    for token in cycle:
        move = actual_history.move_from_usi(token)
        if not actual_history.is_legal(move):
            raise RuntimeError('illegal actual history')
        actual_history.push(move)
        states.append(actual_history.sfen().rsplit(' ', 1)[0])
    hypothetical = cshogi.Board('k8/9/9/9/4R4/9/9/9/8K b p 5')
    states.append(hypothetical.sfen().rsplit(' ', 1)[0])
    for index in range(12):
        move = hypothetical.move_from_usi(cycle[index % 4])
        if not hypothetical.is_legal(move):
            raise RuntimeError('illegal virtual continuation')
        hypothetical.push(move)
        current = hypothetical.sfen().rsplit(' ', 1)[0]
        if (states.count(current) >= 3) != (index == 11):
            raise RuntimeError('virtual repetition count mismatch')
        states.append(current)
    print('real and virtual histories are distinct; virtual fourth occurrence detected', flush=True)
    # 同じ続きでも、実際の持駒なら4回目で、仮想の持駒なら3回目の例。
    real = cshogi.Board('k8/9/9/9/4R4/9/9/9/8K b P 1')
    real_states = [real.sfen().rsplit(' ', 1)[0]]
    for token in cycle:
        move = real.move_from_usi(token)
        if not real.is_legal(move):
            raise RuntimeError('illegal real prehistory')
        real.push(move)
        real_states.append(real.sfen().rsplit(' ', 1)[0])
    virtual = cshogi.Board('k8/9/9/9/4R4/9/9/9/8K b p 5')
    virtual_states = [virtual.sfen().rsplit(' ', 1)[0]]
    for index, token in enumerate(cycle * 2):
        for board, seen in ((real, real_states), (virtual, virtual_states)):
            move = board.move_from_usi(token)
            if not board.is_legal(move):
                raise RuntimeError('illegal parallel continuation')
            board.push(move)
            current = board.sfen().rsplit(' ', 1)[0]
            prior = seen.count(current)
            if index == 7 and ((board is real and prior < 3) or (board is virtual and prior >= 3)):
                raise RuntimeError('parallel repetition difference missing')
            seen.append(current)
    print('same continuation: real history repeats before the hypothetical history', flush=True)
    # 取った歩を戻すと、仮想の根が実履歴の初形に戻る例。
    actual = cshogi.Board('k8/9/9/9/4R4/9/9/9/8K w p 1')
    states = [actual.sfen().rsplit(' ', 1)[0]]
    for token in ('P*5d', '5e5d', '9a9b', '5d5f', '9b9a', '5f5e'):
        move = actual.move_from_usi(token)
        if not actual.is_legal(move):
            raise RuntimeError('illegal actual capture history')
        actual.push(move)
        states.append(actual.sfen().rsplit(' ', 1)[0])
    hypothetical = cshogi.Board('k8/9/9/9/4R4/9/9/9/8K w p 7')
    root = hypothetical.sfen().rsplit(' ', 1)[0]
    if root != states[0] or root == states[-1]:
        raise RuntimeError('virtual root does not match earlier real position')
    shadow = cshogi.Board(actual.sfen())
    real_states = states.copy()
    states.append(root)
    for index, token in enumerate(('9a9b', '1i1h', '9b9a', '1h1i') * 2):
        real_move = shadow.move_from_usi(token)
        if not shadow.is_legal(real_move):
            raise RuntimeError('illegal actual continuation after capture')
        shadow.push(real_move)
        real_current = shadow.sfen().rsplit(' ', 1)[0]
        if real_states.count(real_current) >= 3:
            raise RuntimeError('unexpected actual fourth occurrence')
        real_states.append(real_current)
        move = hypothetical.move_from_usi(token)
        if not hypothetical.is_legal(move):
            raise RuntimeError('illegal virtual continuation after capture')
        hypothetical.push(move)
        current = hypothetical.sfen().rsplit(' ', 1)[0]
        if (states.count(current) >= 3) != (index == 7):
            raise RuntimeError('virtual repetition with actual history mismatch')
        states.append(current)
    print('virtual root matches real history; fourth occurrence detected after two cycles', flush=True)
    # 互いの初形が実履歴にない場合は、両側とも3周後に4回目となる。
    real = cshogi.Board('k8/9/9/9/4R4/9/9/9/8K b P 1')
    virtual = cshogi.Board('k8/9/9/9/4R4/9/9/9/8K b p 1')
    real_states = [real.sfen().rsplit(' ', 1)[0]]
    virtual_states = [real_states[0], virtual.sfen().rsplit(' ', 1)[0]]
    for index, token in enumerate(cycle * 3):
        for board, seen in ((real, real_states), (virtual, virtual_states)):
            move = board.move_from_usi(token)
            if not board.is_legal(move):
                raise RuntimeError('illegal simultaneous repetition continuation')
            board.push(move)
            current = board.sfen().rsplit(' ', 1)[0]
            if (seen.count(current) >= 3) != (index == 11):
                raise RuntimeError('simultaneous repetition mismatch')
            seen.append(current)
    print('both real and virtual positions reach their fourth occurrence together', flush=True)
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
