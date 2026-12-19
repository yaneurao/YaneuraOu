// Included only by position.cpp in the research build.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_OSL_HASH_KEY_STUDY_IMPL_H_INCLUDED
#define GPS_DFPN_OSL_HASH_KEY_STUDY_IMPL_H_INCLUDED

#include "osl_hash_key_study.h"
#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

const OslHashKeyStudy::TableEntry OslHashKeyStudy::table[256 * 32] = {
#include "osl_hash_values.inc"
};

OslHashKeyStudy OslHashKeyStudy::from_position(const Position& pos) {
    OslHashKeyStudy result;
    for (int i = 0; i < int(SQ_NB); ++i) {
        const Piece pc = pos.piece_on(Square(i));
        if (pc != NO_PIECE) result.change_board(Square(i), pc, true);
    }
    for (PieceType pt : {PAWN, LANCE, KNIGHT, SILVER, BISHOP, ROOK, GOLD})
        result.black_stand += std::uint32_t(hand_count(pos.hand_of(BLACK), pt)) << stand_shift(pt);
    if (pos.side_to_move() == WHITE) result.board64 |= 1;
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
