// Based on OpenShogiLib proofPieces.h and disproofPieces.h.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PROOF_PIECES_H_INCLUDED
#define GPS_DFPN_PROOF_PIECES_H_INCLUDED

#include <algorithm>
#include <cassert>

#include "../../types.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 複数の子局面を証明するとき、駒種ごとに必要な最大枚数を集める。
inline Hand max_pieces(Hand lhs, Hand rhs) {
    Hand result = HAND_ZERO;
    for (int i = PAWN; i < PIECE_HAND_NB; ++i)
    {
        const PieceType pt = PieceType(i);
        const int count = std::max(hand_count(lhs, pt), hand_count(rhs, pt));
        result = Hand(result + count * PIECE_TO_HAND[pt]);
    }
    return result;
}

// 相手が持っていない種類の駒は、maxの枚数まで証明駒・反証駒に含める。
// 呼び出し側が局面・王手の種類を確認して、必要な場合にのみ適用する。
inline Hand add_monopolized_pieces(Hand pieces, Hand max, Hand opponent) {
    for (int i = PAWN; i < PIECE_HAND_NB; ++i)
    {
        const PieceType pt = PieceType(i);
        const int available = hand_count(max, pt);
        const int required = hand_count(pieces, pt);
        assert(required <= available);
        if (!hand_exists(opponent, pt))
            pieces = Hand(pieces + (available - required) * PIECE_TO_HAND[pt]);
    }
    return pieces;
}

// 子局面の証明駒・反証駒を、この指し手の直前に必要な手駒へ戻す。
// 攻方の証明駒と受方の反証駒で共通。capturedは着手前の移動先の駒。
inline Hand backward_pieces(Hand pieces, Move move, Piece captured, Hand max) {
    assert(move.is_ok());
    if (move.is_drop())
    {
        assert(captured == NO_PIECE);
        const PieceType pt = move.move_dropped_piece();
        assert(pt >= PAWN && pt < PIECE_HAND_NB);
        if (hand_count(pieces, pt) < hand_count(max, pt))
            add_hand(pieces, pt);
    }
    else if (captured != NO_PIECE)
    {
        const PieceType pt = raw_type_of(captured);
        assert(pt >= PAWN && pt < PIECE_HAND_NB);
        if (hand_exists(pieces, pt))
            sub_hand(pieces, pt);
    }
    return pieces;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PROOF_PIECES_H_INCLUDED
