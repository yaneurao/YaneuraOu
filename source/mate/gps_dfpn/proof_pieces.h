// Based on OpenShogiLib proofPieces.h and disproofPieces.h.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PROOF_PIECES_H_INCLUDED
#define GPS_DFPN_PROOF_PIECES_H_INCLUDED

#include <cassert>

#include "../../types.h"

namespace YaneuraOu::Mate::GpsDfpn {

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
