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
    # 合駒以外の玉の逃走だけで、2手以内には詰まないことを独立に確認する。
    lower = cshogi.Board('l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K5/'
                         'PP2PSG2/2+b3S2/5Nr2 w B5Pr2gsnl3p 114')
    for token in ('P*6e', '6f5e'):
        move = lower.move_from_usi(token)
        if not lower.is_legal(move):
            raise RuntimeError('illegal four-ply lower-bound prefix')
        lower.push(move)
    checks = 0
    for attack in list(lower.legal_moves):
        lower.push(attack)
        if lower.is_check():
            checks += 1
            king = lower.king_square(lower.turn)
            if not any(not cshogi.move_is_drop(move) and cshogi.move_from(move) == king
                       for move in lower.legal_moves):
                raise RuntimeError('checking reply has no king escape')
        lower.pop()
    if checks != 17:
        raise RuntimeError('unexpected number of checking replies')
    print('four-ply lower bound: 17 checking replies all allow a king escape', flush=True)
    capture_lower = cshogi.Board('l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K5/'
                                 'PP2PSG2/2+b3S2/5Nr2 w B5Pr2gsnl3p 114')
    for token in ('R*2f', '3g2f'):
        move = capture_lower.move_from_usi(token)
        if not capture_lower.is_legal(move):
            raise RuntimeError('illegal checker-capture lower-bound prefix')
        capture_lower.push(move)
    checks = 0
    for attack in list(capture_lower.legal_moves):
        capture_lower.push(attack)
        if capture_lower.is_check():
            checks += 1
            king = capture_lower.king_square(capture_lower.turn)
            if not any(not cshogi.move_is_drop(move) and cshogi.move_from(move) == king
                       for move in capture_lower.legal_moves):
                raise RuntimeError('checking reply after checker capture has no king escape')
        capture_lower.pop()
    if checks != 19:
        raise RuntimeError('unexpected checker-capture checking replies')
    print('four-ply lower bound after capturing checker independently verified', flush=True)
    mixed_lower = cshogi.Board('2b3nnl/5k3/3G1s1+R1/2p1p1p1p/4Lp3/1P1P4P/'
                              '2P1GPS2/1+pb6/+l4K1NL b 2G2S2Prn5p 119')
    mixed_lower.push_usi('G*4a')
    mixed_lower.push_usi('4b4a')
    checks = 0
    capture_only = []
    for attack in list(mixed_lower.legal_moves):
        target = cshogi.move_to(attack)
        mixed_lower.push(attack)
        if mixed_lower.is_check():
            checks += 1
            king = mixed_lower.king_square(mixed_lower.turn)
            defenses = list(mixed_lower.legal_moves)
            king_moves = [m for m in defenses if not cshogi.move_is_drop(m) and cshogi.move_from(m) == king]
            captures = [m for m in defenses if not cshogi.move_is_drop(m) and cshogi.move_to(m) == target]
            if not king_moves and not captures:
                raise RuntimeError('checking reply has neither king move nor checker capture')
            if not king_moves:
                capture_only.append((cshogi.move_to_usi(attack), tuple(cshogi.move_to_usi(m) for m in defenses)))
        mixed_lower.pop()
    if checks != 10 or ('G*5b', ('4c5b',)) not in capture_only:
        raise RuntimeError('checker-capture reply fixture mismatch')
    print('four-ply lower bound includes a sole checker-capture reply', flush=True)
    baseline_four = cshogi.Board('l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K5/'
                                'PP2PSG2/2+b3S2/5Nr2 w B5Pr2gsnl3p 114')
    baseline_four.push_usi('6c6d')
    if {cshogi.move_to_usi(move) for move in baseline_four.legal_moves} != {'6f5e', '6f7e', 'P*6e', 'B*6e'}:
        raise RuntimeError('unexpected four-ply baseline defenses')
    for escape in ('6f5e', '6f7e'):
        board = cshogi.Board(baseline_four.sfen())
        board.push_usi(escape)
        verifier = HistoryVerifier(board.sfen(), [], 100000, prune_longer_attacks=True)
        result = verifier.search(3)
        if not isinstance(result, int) or result > 3:
            raise RuntimeError('four-ply baseline upper bound not confirmed')
    baseline_four.push_usi('6f5e')
    checks = 0
    for attack in list(baseline_four.legal_moves):
        baseline_four.push(attack)
        if baseline_four.is_check():
            checks += 1
            king = baseline_four.king_square(baseline_four.turn)
            if not any(not cshogi.move_is_drop(move) and cshogi.move_from(move) == king
                       for move in baseline_four.legal_moves):
                raise RuntimeError('four-ply baseline has an immediate terminal check')
        baseline_four.pop()
    if checks != 21:
        raise RuntimeError('unexpected four-ply baseline checking replies')
    print('four-ply baseline upper and lower bounds independently verified', flush=True)
    source_four = cshogi.Board('+R4g2l/6s2/p1+P1pp3/2RP2k2/PN1SP3p/B4SnpP/'
                              '3+p+pP1PK/9/L+p3L1NL w 2GSN2Pbgp 158')
    source_four.push_usi('B*3i')
    if {cshogi.move_to_usi(move) for move in source_four.legal_moves} != {'1g1h', '1g2f', 'N*2h', 'S*2h', 'G*2h'}:
        raise RuntimeError('unexpected source four-ply defenses')
    for escape in ('1g1h', '1g2f'):
        branch = cshogi.Board(source_four.sfen())
        branch.push_usi(escape)
        verifier = HistoryVerifier(branch.sfen(), [], 100000, prune_longer_attacks=True)
        result = verifier.search(3)
        if not isinstance(result, int) or result > 3:
            raise RuntimeError('source four-ply upper bound not confirmed')
    lower_branch = cshogi.Board(source_four.sfen())
    lower_branch.push_usi('1g2f')
    checks = 0
    for attack in list(lower_branch.legal_moves):
        lower_branch.push(attack)
        if lower_branch.is_check():
            checks += 1
            king = lower_branch.king_square(lower_branch.turn)
            if not any(not cshogi.move_is_drop(move) and cshogi.move_from(move) == king
                       for move in lower_branch.legal_moves):
                raise RuntimeError('source four-ply lower bound failed')
        lower_branch.pop()
    if checks != 7:
        raise RuntimeError('unexpected source four-ply checking replies')
    source_four.push_usi('N*2h')
    source_four.push_usi('3i2h+')
    fields = source_four.sfen().split()
    if fields[2] != '2GS2Pgnp':
        raise RuntimeError('unexpected source four-ply captured hands')
    fields[2] = '2GSN2Pgp'
    virtual_four = HistoryVerifier(' '.join(fields), [], 100000, prune_longer_attacks=True)
    virtual_four.attacker = cshogi.WHITE
    length = virtual_four.search(4)
    if not isinstance(length, int) or length > 4:
        raise RuntimeError('source four-ply returned-knight mate not confirmed')
    print('source four-ply baseline and returned knight independently verified', flush=True)
    six = cshogi.Board('l3k4/2r1ppS2/3pL1+P1n/p3PP1s1/1pP4p1/4R4/'
                       'PP1PK1N2/1B7/LN7 b B4G2SNL4Pp 149')
    trace = [six.sfen().rsplit(' ', 1)[0]]
    six.push_usi('B*7c')
    trace.append(six.sfen().rsplit(' ', 1)[0])
    if {cshogi.move_to_usi(move) for move in six.legal_moves} != {'7b7c', '5a6a', '7b6b'}:
        raise RuntimeError('unexpected six-ply baseline defenses')
    for defense in ('7b7c', '5a6a'):
        branch = cshogi.Board(six.sfen())
        branch.push_usi(defense)
        verifier = HistoryVerifier(branch.sfen(), [], 200000, prune_longer_attacks=True)
        if verifier.search(5) != 5:
            raise RuntimeError('six-ply ordinary upper bound not confirmed')

    def six_enter(move):
        six.push(move)
        key = six.sfen().rsplit(' ', 1)[0]
        if trace.count(key) >= 3:
            six.pop()
            return False
        trace.append(key)
        return True

    def six_leave():
        trace.pop()
        six.pop()

    six_nodes = 0
    six_root_defense = '7b7c'

    def six_lower(remaining, root=False):
        nonlocal six_nodes
        six_nodes += 1
        if not six.is_check():
            return False
        king = six.king_square(six.turn)
        for defense in list(six.legal_moves):
            if root:
                if cshogi.move_to_usi(defense) != six_root_defense:
                    continue
            elif cshogi.move_is_drop(defense) or cshogi.move_from(defense) != king:
                continue
            if not six_enter(defense):
                continue
            proven = True
            if remaining:
                for attack in list(six.legal_moves):
                    if not six_enter(attack):
                        proven = False
                        break
                    if six.is_check() and not six_lower(remaining - 2):
                        proven = False
                    six_leave()
                    if not proven:
                        break
            six_leave()
            if proven:
                return True
        return False

    if not six_lower(4, root=True) or six_nodes < 2:
        raise RuntimeError('six-ply lower bound not independently confirmed')
    print(f'source six-ply upper and lower bounds independently verified ({six_nodes} lower nodes)', flush=True)
    six = cshogi.Board('lr1k4l/6g2/2S1nsP2/p2gp2SP/1Nps5/PP6K/'
                       '1G2+pPpg1/6+r1L/LN7 w BN6Pb2p 156')
    trace = [six.sfen().rsplit(' ', 1)[0]]
    six.push_usi('3h1h')
    trace.append(six.sfen().rsplit(' ', 1)[0])
    if {cshogi.move_to_usi(move) for move in six.legal_moves} != {'1f2e', 'B*1g', 'N*1g'}:
        raise RuntimeError('unexpected six-ply bishop-interposition defenses')
    branch = cshogi.Board(six.sfen())
    branch.push_usi('1f2e')
    verifier = HistoryVerifier(branch.sfen(), [], 200000, prune_longer_attacks=True)
    if verifier.search(5) != 5:
        raise RuntimeError('six-ply bishop-interposition baseline upper bound not confirmed')
    six_nodes = 0
    six_root_defense = '1f2e'
    if not six_lower(4, root=True) or six_nodes < 2:
        raise RuntimeError('six-ply bishop-interposition baseline lower bound not confirmed')
    six.push_usi('B*1g')
    six.push_usi('1h1g')
    fields = six.sfen().split()
    if fields[2] != 'N6P2bl2p':
        raise RuntimeError('unexpected six-ply bishop-interposition captured hands')
    fields[2] = 'BN6Pbl2p'
    verifier = HistoryVerifier(' '.join(fields), [], 200000, prune_longer_attacks=True)
    verifier.attacker = cshogi.WHITE
    result = verifier.search(6)
    if not isinstance(result, int) or result > 6:
        raise RuntimeError('six-ply returned-bishop mate not independently confirmed')
    print(f'six-ply baseline and returned-bishop continuation independently verified ({six_nodes} lower nodes)', flush=True)
    six = cshogi.Board('ln4k1l/6s2/p2p1+Bpp1/4p4/2r2nP1p/1P4R2/'
                       'P1PPG4/3G5/L1K2G1NL b BG3SN2P5p 97')
    trace = [six.sfen().rsplit(' ', 1)[0]]
    six.push_usi('4c5c')
    trace.append(six.sfen().rsplit(' ', 1)[0])
    if {cshogi.move_to_usi(move) for move in six.legal_moves} != {'3a2a', '3a2b', '3a4a', 'P*4b'}:
        raise RuntimeError('unexpected eight-ply baseline defenses')
    for defense in ('3a2a', '3a2b', '3a4a'):
        branch = cshogi.Board(six.sfen())
        branch.push_usi(defense)
        verifier = HistoryVerifier(branch.sfen(), [], 1000000, prune_longer_attacks=True)
        result = verifier.search(7)
        if not isinstance(result, int) or result > 7:
            raise RuntimeError('eight-ply ordinary upper bound not confirmed')
    six_nodes = 0
    six_root_defense = '3a2a'
    if not six_lower(6, root=True) or six_nodes < 2:
        raise RuntimeError('eight-ply lower bound not independently confirmed')
    print(f'source eight-ply upper and lower bounds independently verified ({six_nodes} lower nodes)', flush=True)
    six = cshogi.Board('ln4k1l/6s2/p2p1+Bpp1/4p4/2r2nP1p/1P4R2/'
                       'P1PPG4/3G5/L1K2G1NL b BG3SN2P5p 97')
    trace = [six.sfen().rsplit(' ', 1)[0]]
    six.push_usi('B*5c')
    trace.append(six.sfen().rsplit(' ', 1)[0])
    if {cshogi.move_to_usi(move) for move in six.legal_moves} != {'3a2a', '3a2b', '3a4a', 'P*4b'}:
        raise RuntimeError('unexpected eight-ply dropped-bishop defenses')
    for defense in ('3a2a', '3a2b', '3a4a'):
        branch = cshogi.Board(six.sfen())
        branch.push_usi(defense)
        verifier = HistoryVerifier(branch.sfen(), [], 1000000, prune_longer_attacks=True)
        result = verifier.search(7)
        if not isinstance(result, int) or result > 7:
            raise RuntimeError('eight-ply dropped-bishop upper bound not confirmed')
    six_nodes = 0
    six_root_defense = '3a2a'
    if not six_lower(6, root=True) or six_nodes < 2:
        raise RuntimeError('eight-ply dropped-bishop lower bound not confirmed')
    six.push_usi('P*4b')
    six.push_usi('5c4b+')
    fields = six.sfen().split()
    if fields[2] != 'G3SN3P4p':
        raise RuntimeError('unexpected eight-ply captured hands')
    fields[2] = 'G3SN2P5p'
    verifier = HistoryVerifier(' '.join(fields), [], 1000000, prune_longer_attacks=True)
    verifier.attacker = cshogi.BLACK
    result = verifier.search(8)
    if not isinstance(result, int) or result > 8:
        raise RuntimeError('eight-ply returned-pawn mate not independently confirmed')
    print(f'eight-ply baseline and returned-pawn continuation independently verified ({six_nodes} lower nodes)', flush=True)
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
    # 合駒を取った実局面は即詰みでも、駒を返せば次の合駒がある反例。
    position = cshogi.Board('k8/2G6/1G7/9/9/9/9/9/R7K w p 1')
    defenses = list(position.legal_moves)
    if {cshogi.move_to_usi(move) for move in defenses} != {f'P*9{rank}' for rank in 'bcdefgh'}:
        raise RuntimeError('unexpected repeated-interposition fixture')
    for block in defenses:
        token = cshogi.move_to_usi(block)
        position.push(block)
        capture = position.move_from_usi('9i' + token[-2:])
        if not position.is_legal(capture):
            raise RuntimeError('checking rook cannot capture interposition')
        position.push(capture)
        if not position.is_check() or list(position.legal_moves):
            raise RuntimeError('capturing interposition was not ordinary mate')
        position.pop()
        position.pop()
    returned = cshogi.Board('k8/2G6/1G7/9/9/9/9/R8/8K w p 3')
    if 'P*9g' not in {cshogi.move_to_usi(move) for move in returned.legal_moves}:
        raise RuntimeError('returned pawn does not permit a further interposition')
    print('immediate ordinary mates do not prove futility when the returned pawn can block again', flush=True)
    # 王手飛車で合駒を取って玉方に返すことを、全応手について独立に再帰する。
    def recursive_zero(board, rook_rank):
        moves = list(board.legal_moves)
        if not board.is_check():
            raise RuntimeError('recursive zero defender not checked')
        for move in moves:
            token = cshogi.move_to_usi(move)
            if not token.startswith('P*9') or not ('a' < token[-1] < rook_rank):
                raise RuntimeError('recursive zero has a non-interposition defense')
            child = cshogi.Board(board.sfen())
            child.push(move)
            capture = child.move_from_usi('9' + rook_rank + token[-2:])
            if not child.is_legal(capture):
                raise RuntimeError('recursive zero checker capture is illegal')
            child.push(capture)
            parts = child.sfen().split()
            if parts[2] != 'P':
                raise RuntimeError('unexpected hand after recursive capture')
            parts[2] = 'p'
            recursive_zero(cshogi.Board(' '.join(parts)), token[-1])
    recursive_zero(returned, 'h')
    recursive_zero(position, 'i')
    virtual_prefix = cshogi.Board('k8/1L7/1G7/3L5/9/9/9/1R7/8K b p 1')
    for candidate in list(virtual_prefix.legal_moves):
        virtual_prefix.push(candidate)
        ordinary_mate = virtual_prefix.is_check() and not list(virtual_prefix.legal_moves)
        virtual_prefix.pop()
        if ordinary_mate:
            raise RuntimeError('unexpected ordinary one-ply mate before virtual prefix')
    prefix_move = virtual_prefix.move_from_usi('8h9h')
    if not virtual_prefix.is_legal(prefix_move):
        raise RuntimeError('illegal virtual prefix checking move')
    virtual_prefix.push(prefix_move)
    recursive_zero(virtual_prefix, 'h')
    virtual_two = cshogi.Board('1k7/1L7/1G1N5/3L5/9/9/9/1R7/8K w p 1')
    if {cshogi.move_to_usi(move) for move in virtual_two.legal_moves} != {'8a9a'}:
        raise RuntimeError('unexpected virtual two-ply defenses')
    virtual_two.push_usi('8a9a')
    for candidate in list(virtual_two.legal_moves):
        virtual_two.push(candidate)
        ordinary_mate = virtual_two.is_check() and not list(virtual_two.legal_moves)
        virtual_two.pop()
        if ordinary_mate:
            raise RuntimeError('unexpected ordinary mate after virtual defense')
    if not virtual_two.is_legal(virtual_two.move_from_usi('8h9h')):
        raise RuntimeError('illegal virtual checking continuation')
    virtual_two.push_usi('8h9h')
    recursive_zero(virtual_two, 'h')
    bounded = cshogi.Board('1kB6/3G5/1L7/1N7/9/9/9/1R7/8K w p 1')
    if {cshogi.move_to_usi(move) for move in bounded.legal_moves} != {'P*8b', '8a9a'}:
        raise RuntimeError('unexpected bounded recursive defenses')
    baseline = cshogi.Board(bounded.sfen())
    baseline.push_usi('8a9a')
    baseline.push_usi('8c8b+')
    if not baseline.is_check() or list(baseline.legal_moves):
        raise RuntimeError('bounded recursive baseline is not two plies')
    bounded.push_usi('P*8b')
    bounded.push_usi('8c8b')
    fields = bounded.sfen().split()
    if fields[2] != 'P':
        raise RuntimeError('unexpected bounded recursive hand')
    fields[2] = 'p'
    bounded_virtual = cshogi.Board(' '.join(fields))
    if {cshogi.move_to_usi(move) for move in bounded_virtual.legal_moves} != {'8a9a'}:
        raise RuntimeError('unexpected bounded recursive virtual defense')
    bounded_virtual.push_usi('8a9a')
    for candidate in list(bounded_virtual.legal_moves):
        bounded_virtual.push(candidate)
        ordinary_mate = bounded_virtual.is_check() and not list(bounded_virtual.legal_moves)
        bounded_virtual.pop()
        if ordinary_mate:
            raise RuntimeError('unexpected ordinary mate in bounded recursive virtual position')
    bounded_virtual.push_usi('8h9h')
    recursive_zero(bounded_virtual, 'h')
    promoted = cshogi.Board('1kB6/3G5/1L7/1N7/9/9/9/1R7/8K w p 1')
    promoted.push_usi('P*8b')
    if not promoted.is_legal(promoted.move_from_usi('8c8b+')):
        raise RuntimeError('promoted checker capture is illegal')
    promoted.push_usi('8c8b+')
    promoted_fields = promoted.sfen().split()
    if promoted_fields[2] != 'P':
        raise RuntimeError('unexpected promoted capture hand')
    promoted_fields[2] = 'p'
    promoted_verifier = HistoryVerifier(' '.join(promoted_fields), [], 100000, prune_longer_attacks=True)
    promoted_verifier.attacker = cshogi.BLACK
    promoted_result = promoted_verifier.search(2)
    if not isinstance(promoted_result, int) or promoted_result > 2:
        raise RuntimeError('promoted returned continuation does not mate within two plies')
    print('two-ply baseline and recursive returned-interposition proof independently verified', flush=True)
    print('recursive returned-pawn interpositions independently verified', flush=True)
    # 指定問題集の3手標本320行目を、独立した合法手生成で全応手再帰する。
    source = ('l3p1Bnl/8k/p4R1p1/1p+B2Lp1p/2p1P1P2/3P3sP/'
              'PP3PN2/3S1GK2/3G4L b 2G2NPr2s3p 135')
    source_board = cshogi.Board(source)
    first = source_board.move_from_usi('4c4b+')
    if not source_board.is_legal(first):
        raise RuntimeError('illegal source-problem checking move')
    attacker = source_board.turn
    source_board.push(first)
    ordinary_short = HistoryVerifier(source_board.sfen(), [], 100000, prune_longer_attacks=True)
    ordinary_short.attacker = attacker
    if ordinary_short.search(2) is not None:
        raise RuntimeError('unexpected ordinary mate within two plies after source first move')
    ordinary_full = HistoryVerifier(source_board.sfen(), [], 100000, prune_longer_attacks=True)
    ordinary_full.attacker = attacker
    if ordinary_full.search(4) != 4:
        raise RuntimeError('source first move is not ordinary mate within four further plies')
    recursive_nodes = 0

    def source_zero(board, checker):
        nonlocal recursive_nodes
        recursive_nodes += 1
        if not board.is_check():
            return False
        defenses = list(board.legal_moves)
        if not defenses:
            return True
        for defense in defenses:
            if not cshogi.move_is_drop(defense):
                return False
            piece = cshogi.move_drop_hand_piece(defense)
            board.push(defense)
            proven = False
            for capture in list(board.legal_moves):
                if (cshogi.move_is_drop(capture) or cshogi.move_from(capture) != checker
                        or cshogi.move_to(capture) != cshogi.move_to(defense)):
                    continue
                board.push(capture)
                if board.is_check():
                    hands = [list(hand) for hand in board.pieces_in_hand]
                    hands[attacker][piece] -= 1
                    hands[1 - attacker][piece] += 1
                    hand_sfen = ''
                    for side in (0, 1):
                        for kind in (6, 5, 4, 3, 2, 1, 0):
                            count = hands[side][kind]
                            if count:
                                symbol = cshogi.HAND_PIECE_SYMBOLS[kind]
                                hand_sfen += (str(count) if count > 1 else '') + (symbol.upper() if side == 0 else symbol)
                    fields = board.sfen().split()
                    fields[2] = hand_sfen or '-'
                    proven = source_zero(cshogi.Board(' '.join(fields)), cshogi.move_to(capture))
                board.pop()
                if proven:
                    break
            board.pop()
            if not proven:
                return False
        return True

    if not source_zero(source_board, cshogi.move_to(first)) or recursive_nodes <= 5:
        raise RuntimeError('source-problem recursive interpositions not independently proven')
    print(f'source-problem recursive interpositions independently verified ({recursive_nodes} nodes)', flush=True)
    # 通常の合法手を最大2手進め、その先の0手終端を同じ再帰条件で検証する。
    def source_prefix(board, remaining, checker, seen):
        state = board.sfen().rsplit(' ', 1)[0]
        if state in seen:
            return False
        seen = seen | {state}
        if not remaining:
            return board.turn != attacker and source_zero(board, checker)
        moves = list(board.legal_moves)
        if board.turn != attacker and not moves:
            return board.is_check()
        results = []
        for move in moves:
            attacking = board.turn == attacker
            board.push(move)
            if attacking and not board.is_check():
                board.pop()
                continue
            results.append(source_prefix(board, remaining - 1,
                                         cshogi.move_to(move) if attacking else checker, seen))
            board.pop()
            if attacking and results[-1]:
                return True
            if not attacking and not results[-1]:
                return False
        return bool(results) and (any(results) if board.turn == attacker else all(results))

    if not source_prefix(source_board, 2, cshogi.move_to(first), set()):
        raise RuntimeError('source-problem prefix proof not independently confirmed')
    print('source-problem ordinary prefix and recursive terminal independently verified', flush=True)
    # 3手標本3行目は合駒3種と玉の逃走が共存する。
    mixed = cshogi.Board('l1+B2k1nl/4s1g2/p3G4/4p1p1p/PP1p1N1n1/2P1P1PSP/'
                         '1G1P1P1s1/3+p5/LN1b3KL w 2RGS2P2p 116')
    attacker = mixed.turn
    check = mixed.move_from_usi('6i4g+')
    if not mixed.is_legal(check):
        raise RuntimeError('mixed-defense check is illegal')
    mixed.push(check)
    if {cshogi.move_to_usi(move) for move in mixed.legal_moves} != {'R*3h', 'G*3h', 'S*3h', '2i3i'}:
        raise RuntimeError('unexpected mixed defenses')
    if not source_prefix(mixed, 2, cshogi.move_to(check), set()):
        raise RuntimeError('mixed-defense prefix not independently verified')
    for block in ('R*3h', 'G*3h', 'S*3h'):
        trial = cshogi.Board(mixed.sfen())
        trial.push_usi(block)
        capture = trial.move_from_usi('4g3h')
        if not trial.is_legal(capture):
            raise RuntimeError('mixed-defense checker capture is illegal')
        trial.push(capture)
        fields = trial.sfen().split()
        fields[2] = mixed.sfen().split()[2]  # 捕獲した合駒を玉方に返す。
        returned_mixed = cshogi.Board(' '.join(fields))
        if not returned_mixed.is_check() or list(returned_mixed.legal_moves):
            raise RuntimeError('mixed-defense returned interposition not zero mate')
    mixed.push_usi('2i3i')
    finish = mixed.move_from_usi('4g3h')
    if not mixed.is_legal(finish):
        raise RuntimeError('mixed-defense escape reply is illegal')
    mixed.push(finish)
    if not mixed.is_check() or list(mixed.legal_moves):
        raise RuntimeError('mixed-defense escape reply is not ordinary mate')
    print('three removable interpositions and a meaningful king escape independently verified', flush=True)
    # 角合を取った龍に玉が逃げられる別の問題。合駒をすべて省けない。
    unsafe = cshogi.Board('lk6l/3p1+R3/+S1pGpp1p1/8p/pNS2g1N1/1p1R4P/'
                         '2PP1Ss2/4GP3/L1+p1K3L b 2NP2bg4p 115')
    for token in ('4b3a', 'B*7a', '3a7a'):
        move = unsafe.move_from_usi(token)
        if not unsafe.is_legal(move):
            raise RuntimeError('illegal source-problem counterexample move')
        unsafe.push(move)
    fields = unsafe.sfen().split()
    if fields[2] != 'B2NPbg4p':
        raise RuntimeError('unexpected counterexample hands after capture')
    fields[2] = '2NP2bg4p'
    unsafe_returned = cshogi.Board(' '.join(fields))
    king_capture = unsafe_returned.move_from_usi('8a7a')
    if not unsafe_returned.is_legal(king_capture):
        raise RuntimeError('king cannot capture checker in returned position')
    print('source-problem king capture prevents recursive zero proof', flush=True)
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
    block = hypothetical.move_from_usi('P*8d')
    hypothetical.push(block)
    capture = hypothetical.move_from_usi('7e8d')
    if not hypothetical.is_legal(capture):
        raise RuntimeError('virtual interposition cannot be captured')
    hypothetical.push(capture)
    if not hypothetical.is_check() or list(hypothetical.legal_moves):
        raise RuntimeError('virtual-only defense does not lead to immediate mate')
    print('virtual-only defense P*8d is followed by 7e8d and ordinary checkmate', flush=True)
    # 仮想側だけの歩合の後、人工的な合法手の循環で4回目を検出する。
    detached = cshogi.Board('k8/9/9/9/9/9/R8/9/8K w p 1')
    states = [detached.sfen().rsplit(' ', 1)[0]]
    move = detached.move_from_usi('P*9f')
    if not detached.is_legal(move):
        raise RuntimeError('illegal virtual-only pawn drop')
    detached.push(move)
    states.append(detached.sfen().rsplit(' ', 1)[0])
    for index, token in enumerate(('1i1h', '9a8a', '1h1i', '8a9a') * 3):
        move = detached.move_from_usi(token)
        if not detached.is_legal(move):
            raise RuntimeError('illegal detached continuation')
        detached.push(move)
        current = detached.sfen().rsplit(' ', 1)[0]
        if (states.count(current) >= 3) != (index == 11):
            raise RuntimeError('detached repetition mismatch')
        states.append(current)
    print('detached virtual continuation detects a fourth occurrence', flush=True)
    # 問題集の5手詰めから1手進め、返した香による仮想側だけの2応手を含めて検証。
    origin = ('lK1g1k1nl/g2+Bs1g2/2nSps1p1/pN6p/1+r7/P3P2GP/'
              '2PP1P3/6L2/+n5+r2 w 6Pbsl2p 114')
    actual = cshogi.Board(origin)
    first = actual.move_from_usi('8e8d')
    if not actual.is_legal(first):
        raise RuntimeError('illegal one-move history')
    actual.push(first)
    virtual_sfen = ('lK1g1k1nl/g2+Bs1g2/2nSps1p1/p+r6p/9/P3P2GP/'
                    '2PP1P3/6L2/+n5+r2 b L6Pbsn2p 115')
    virtual = cshogi.Board(virtual_sfen)
    actual_moves = {cshogi.move_to_usi(move) for move in actual.legal_moves}
    virtual_moves = {cshogi.move_to_usi(move) for move in virtual.legal_moves}
    if virtual_moves - actual_moves != {'L*8b', 'L*8c'}:
        raise RuntimeError('unexpected virtual-only lance defenses')
    verifier = HistoryVerifier(virtual_sfen, [], 100000, prune_longer_attacks=True)
    verifier.attacker = cshogi.WHITE
    if verifier.search(4) != 4:
        raise RuntimeError('virtual lance defenses not independently proven')
    print(f'two virtual-only lance defenses verified within four plies ({verifier.nodes} nodes)', flush=True)
    # 実際の歩合と王手駒による捕獲を再生し、取った歩を返した仮想局面を検証する。
    actual = cshogi.Board(origin)
    for token in ('8e8d', 'P*8c', '8d8c'):
        move = actual.move_from_usi(token)
        if not actual.is_legal(move):
            raise RuntimeError(f'illegal interposition continuation: {token}')
        actual.push(move)
    returned_sfen = ('lK1g1k1nl/g2+Bs1g2/1+rnSps1p1/p7p/9/P3P2GP/'
                     '2PP1P3/6L2/+n5+r2 b 6Pbsnl2p 117')
    returned = cshogi.Board(returned_sfen)
    actual_fields, returned_fields = actual.sfen().split(), returned.sfen().split()
    if (actual_fields[:2] != returned_fields[:2] or actual_fields[3] != returned_fields[3]
            or actual.pieces_in_hand[cshogi.WHITE][0] != returned.pieces_in_hand[cshogi.WHITE][0] + 1
            or actual.pieces_in_hand[cshogi.BLACK][0] + 1 != returned.pieces_in_hand[cshogi.BLACK][0]):
        raise RuntimeError('returned-pawn virtual position mismatch')
    verifier = HistoryVerifier(returned_sfen, [], 10000, prune_longer_attacks=True)
    verifier.attacker = cshogi.WHITE
    if verifier.search(0) is not None:
        raise RuntimeError('returned-pawn position should not yet be mated')
    verifier = HistoryVerifier(returned_sfen, [], 10000, prune_longer_attacks=True)
    verifier.attacker = cshogi.WHITE
    if verifier.search(2) != 2:
        raise RuntimeError('returned-pawn continuation not independently verified')
    print(f'captured interposition returned: virtual continuation mates in two ({verifier.nodes} nodes)', flush=True)
    # 成・不成で玉方の応手が変わる、問題集の別の局面。
    promotion_origin = ('+P5k1l/2+R6/p2npggp1/3K1pL1p/3BP2P1/'
                        'P1S1r3P/2PP1P1S1/3GGL3/9 b S3NL5Pbs 151')
    for capture, placed, should_mate in (('3c3b+', '+L', True), ('3c3b', 'L', False)):
        actual = cshogi.Board(promotion_origin)
        for token in ('3d3c', 'B*3b', capture):
            move = actual.move_from_usi(token)
            if not actual.is_legal(move):
                raise RuntimeError(f'illegal promotion fixture move: {token}')
            actual.push(move)
        virtual_sfen = ('+P5k1l/2+R3' + placed + '2/p2npg1p1/3K1p2p/3BP2P1/'
                        'P1S1r3P/2PP1P1S1/3GGL3/9 w GS3NL5Pbs 154')
        virtual = cshogi.Board(virtual_sfen)
        actual_fields, virtual_fields = actual.sfen().split(), virtual.sfen().split()
        bishop = cshogi.HAND_PIECE_SYMBOLS.index('b')
        if (actual_fields[:2] != virtual_fields[:2] or actual_fields[3] != virtual_fields[3]
                or actual.pieces_in_hand[cshogi.BLACK][bishop] != virtual.pieces_in_hand[cshogi.BLACK][bishop] + 1
                or actual.pieces_in_hand[cshogi.WHITE][bishop] + 1 != virtual.pieces_in_hand[cshogi.WHITE][bishop]):
            raise RuntimeError('bishop-return virtual position mismatch')
        if (virtual.is_check() and not list(virtual.legal_moves)) != should_mate:
            raise RuntimeError('promotion and non-promotion classification mismatch')
    print('capturing the bishop: promotion mates, non-promotion permits king escapes', flush=True)
    # 持駒の打ち合だけでなく、盤上の銀を動かした合駒も検証する。
    moving_origin = ('lns4nl/1k1g3R1/p1pSG4/1S3pp1p/9/1PP3P2/'
                     'P2PPP2P/6S2/1+b1GKG1NL b 4Prbnlp 55')
    actual = cshogi.Board(moving_origin)
    for token in ('2b6b+', '7a7b', '6b7b'):
        move = actual.move_from_usi(token)
        if not actual.is_legal(move):
            raise RuntimeError(f'illegal moving interposition: {token}')
        actual.push(move)
    virtual_sfen = ('ln5nl/1k+R6/p1pSG4/1S3pp1p/9/1PP3P2/'
                    'P2PPP2P/6S2/1+b1GKG1NL w G4Prbsnlp 58')
    virtual = cshogi.Board(virtual_sfen)
    actual_fields, virtual_fields = actual.sfen().split(), virtual.sfen().split()
    silver = cshogi.HAND_PIECE_SYMBOLS.index('s')
    if (actual_fields[:2] != virtual_fields[:2] or actual_fields[3] != virtual_fields[3]
            or actual.pieces_in_hand[cshogi.BLACK][silver] != virtual.pieces_in_hand[cshogi.BLACK][silver] + 1
            or actual.pieces_in_hand[cshogi.WHITE][silver] + 1 != virtual.pieces_in_hand[cshogi.WHITE][silver]
            or not virtual.is_check() or list(virtual.legal_moves)):
        raise RuntimeError('moving-interposition continuation mismatch')
    print('moving silver interposition is captured and returned; virtual position is mated', flush=True)
    # 合駒以外の全応手を分類し、基準2手と仮想局面の対照を確認する。
    baseline_cases = (
        ('l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88',
         '2i3i', 'B*4i', '3i4i',
         'l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K+r2L b Br2gs5p 91', None),
        ('6+Rnl/4pg3/p4S1kp/1pP1S1pp1/9/4L4/PPN1gPP1P/2K1S+r2L/L8 w 2BG2N2Pgs4p 110',
         '4h5h', 'P*6h', '5h6h',
         '6+Rnl/4pg3/p4S1kp/1pP1S1pp1/9/4L4/PPN1gPP1P/2K+r4L/L8 b 2BG2N2Pg2s4p 113', 2),
        ('3g4l/2s4+R1/2spp1G2/p1n+blk3/3N1pp1p/2l6/PP1PPP3/LpSK5/3G1G1N1 b SN4Prb2p 119',
         '2b2d', 'R*3d', '2d3d',
         '3g4l/2s6/2spp1G2/p1n+blk+R2/3N1pp1p/2l6/PP1PPP3/LpSK5/3G1G1N1 w SN4Prb2p 122', 2),
    )
    for origin, check_token, block_token, capture_token, virtual_sfen, expected in baseline_cases:
        board = cshogi.Board(origin)
        check = board.move_from_usi(check_token)
        if not board.is_legal(check):
            raise RuntimeError('illegal baseline checking move')
        checker = cshogi.move_to(check)
        attacker = board.turn
        board.push(check)
        if not board.is_check():
            raise RuntimeError('baseline move is not check')
        king = board.king_square(board.turn)
        interpositions, other = [], []
        for move in board.legal_moves:
            is_king = not cshogi.move_is_drop(move) and cshogi.move_from(move) == king
            (other if is_king or cshogi.move_to(move) == checker else interpositions).append(move)
        if not other or block_token not in [cshogi.move_to_usi(move) for move in interpositions]:
            raise RuntimeError('baseline defense classification mismatch')
        for move in other:
            board.push(move)
            found = False
            for reply in board.legal_moves:
                board.push(reply)
                found |= board.is_check() and not list(board.legal_moves)
                board.pop()
                if found:
                    break
            board.pop()
            if not found:
                raise RuntimeError('non-interposition defense not mated in one')
        block = board.move_from_usi(block_token)
        if not board.is_legal(block):
            raise RuntimeError('illegal baseline interposition')
        board.push(block)
        capture = board.move_from_usi(capture_token)
        if not board.is_legal(capture):
            raise RuntimeError('illegal checker capture')
        board.push(capture)
        virtual = cshogi.Board(virtual_sfen)
        actual_fields, virtual_fields = board.sfen().split(), virtual.sfen().split()
        piece = cshogi.move_drop_hand_piece(block)
        if (actual_fields[:2] != virtual_fields[:2] or actual_fields[3] != virtual_fields[3]
                or board.pieces_in_hand[attacker][piece] != virtual.pieces_in_hand[attacker][piece] + 1
                or board.pieces_in_hand[1 - attacker][piece] + 1 != virtual.pieces_in_hand[1 - attacker][piece]):
            raise RuntimeError('baseline virtual board or hands mismatch')
        for color in (cshogi.BLACK, cshogi.WHITE):
            for kind in range(len(cshogi.HAND_PIECE_SYMBOLS)):
                if kind != piece and board.pieces_in_hand[color][kind] != virtual.pieces_in_hand[color][kind]:
                    raise RuntimeError('unrelated hand piece changed')
        verifier = HistoryVerifier(virtual_sfen, [], 100000, prune_longer_attacks=True)
        verifier.attacker = attacker
        if verifier.search(2) != expected:
            raise RuntimeError('baseline virtual continuation disagreement')
    print('two-ply baselines: continuations within and outside the bound verified', flush=True)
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
