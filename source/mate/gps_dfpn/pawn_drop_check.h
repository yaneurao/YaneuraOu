// Based on OpenShogiLib core/osl/move_generator/addEffectWithEffect.tcc.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PAWN_DROP_CHECK_H_INCLUDED
#define GPS_DFPN_PAWN_DROP_CHECK_H_INCLUDED

#include "../../attacks.h"
#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

// GPS将棋の generateCheck が返す has_pawn_checkmate に対応する。
// やねうら王の王手生成は打歩詰めを除くので、別に候補の有無を調べる。
// 自玉が王手中の場合、元実装は回避手による王手だけを生成し、この値を立てない。
inline bool has_pawn_drop_mate_candidate(const Position& pos) {
    const Color us = pos.side_to_move();
    if (pos.checkers() || !hand_exists(pos.hand_of(us), PAWN))
        return false;
    const Square king = pos.square<KING>(~us);
    if (king == SQ_NB)
        return false;
    const Bitboard candidate = Attacks::pawnEffect(~us, king);
    if (!candidate)
        return false;
    const Square to = candidate.lsb();
    return pos.empty(to) && !(pos.pieces(us, PAWN) & file_bb(to)) && !pos.legal_drop(to);
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PAWN_DROP_CHECK_H_INCLUDED
