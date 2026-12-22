// Based on OpenShogiLib proofPieces.h and disproofPieces.h.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PROOF_PIECES_H_INCLUDED
#define GPS_DFPN_PROOF_PIECES_H_INCLUDED

#include <algorithm>
#include <cassert>

#include "../../types.h"

namespace YaneuraOu::Mate::GpsDfpn {

// Handの各駒種の桁の直上にある借りビットを、その桁全体のマスクに広げる。
// 歩は5bit、角と飛は2bit、残りは3bit。選択した桁の最下位bitを引く。
inline constexpr u32 expand_hand_borrows(u32 flags) {
    constexpr u32 pawn = PIECE_TO_HAND[PAWN];
    constexpr u32 major = PIECE_TO_HAND[BISHOP] | PIECE_TO_HAND[ROOK];
    constexpr u32 minor = PIECE_TO_HAND[LANCE] | PIECE_TO_HAND[KNIGHT]
                        | PIECE_TO_HAND[SILVER] | PIECE_TO_HAND[GOLD];
    static_assert(((pawn << 5) | (major << 2) | (minor << 3)) == HAND_BORROW_MASK);
    return flags - (((flags >> 5) & pawn) | ((flags >> 2) & major) | ((flags >> 3) & minor));
}

// 複数の子局面を証明するとき、駒種ごとに必要な最大枚数を集める。
inline Hand max_pieces(Hand lhs, Hand rhs) {
    // 各桁に1を補って引き、隣の駒種への借りを防ぐ。補ったbitが残ればlhs >= rhs。
    const u32 ge = ((u32(lhs) | HAND_BORROW_MASK) - u32(rhs)) & HAND_BORROW_MASK;
    const u32 select = expand_hand_borrows(ge);
    return Hand((lhs & select) | (rhs & ~select));
}

// 相手が持っていない種類の駒は、maxの枚数まで証明駒・反証駒に含める。
inline Hand add_monopolized_pieces(Hand pieces, Hand max, Hand opponent) {
    assert(hand_is_equal_or_superior(max, pieces));
    const u32 absent = (HAND_BORROW_MASK - u32(opponent)) & HAND_BORROW_MASK;
    const u32 select = expand_hand_borrows(absent);
    return Hand((max & select) | (pieces & ~select));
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
