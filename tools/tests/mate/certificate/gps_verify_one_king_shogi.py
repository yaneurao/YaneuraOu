"""python-shogi adapter for independent one-king certificate validation.

Requires python-shogi 1.1.1. The verified root must have a black attacking side
without a king. Only moves supplied after the initial SFEN are known history.
python-shogi treats an absent king as not attacked; the ordinary defender king
and all legal moves remain checked.
"""
import shogi

from gps_verify_history_mate import HistoryVerifier


class OneKingHistory:
    def __init__(self, position, history, node_limit):
        del node_limit
        self.board = shogi.Board(position)
        if self.board.king_squares[shogi.BLACK] is not None or self.board.king_squares[shogi.WHITE] is None:
            raise ValueError('expected no black king and a white king')
        self.states = [self.snapshot()]
        for token in history:
            move = legal_move(self.board, token)
            if move is None:
                raise ValueError(f'illegal history move: {token}')
            self.push(move)
            if sum(state[0] == self.states[-1][0] for state in self.states) >= 4:
                raise ValueError('history reaches or exceeds a fourth occurrence')
        self.attacker = self.board.turn
        if self.attacker != shogi.BLACK:
            raise ValueError('expected black to move at the verified root')

    def snapshot(self):
        return self.board.sfen().rsplit(' ', 1)[0], self.board.turn, self.board.is_check()

    def push(self, move):
        self.board.push(move)
        self.states.append(self.snapshot())

    def pop(self):
        self.states.pop()
        self.board.pop()

    fourfold = HistoryVerifier.fourfold

    def checking_moves(self):
        # 黒玉がないので自玉の王手放置は起きない。python-shogiの通常の
        # 合法手生成と同じ打歩詰め判定を適用し、王手だけを集める。
        if self.board.turn != self.attacker or self.board.king_squares[self.attacker] is not None:
            raise ValueError('checking-move shortcut requires the kingless attacker')
        moves = set()
        for move in list(self.board.generate_pseudo_legal_moves()):
            self.board.push(move)
            if self.board.is_check() and not self.board.was_check_by_dropping_pawn(move):
                moves.add(move)
            self.board.pop()
        return moves


def legal_move(board, token):
    try:
        move = shogi.Move.from_usi(token)
        return move if board.is_legal(move) else None
    except (ValueError, IndexError):
        return None


def legal_line(position, tokens, history=()):
    if not tokens or len(tokens) % 2 == 0:
        return False
    path = OneKingHistory(position, history, 1)
    for index, token in enumerate(tokens):
        move = legal_move(path.board, token)
        if move is None:
            return False
        path.push(move)
        if (index % 2 == 0 and not path.board.is_check()) or path.fourfold() is not None:
            return False
    return path.board.is_check() and not any(path.board.legal_moves)
