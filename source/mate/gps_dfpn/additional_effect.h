// Based on OpenShogiLib core/osl/additionalEffect.cc, AdditionalEffect::hasEffect.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_ADDITIONAL_EFFECT_H_INCLUDED
#define GPS_DFPN_ADDITIONAL_EFFECT_H_INCLUDED

#include <cassert>

#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 直接利いている駒を一枚取り除いたとき、その背後の味方遠方駒から
// targetに利きが現れるかを調べる。桂馬の直接利きは元実装と同様に除く。
inline bool has_additional_attack(const Position& pos, Square target, Color attack) {
    assert(target < SQ_NB && (attack == BLACK || attack == WHITE));
    const Bitboard direct = pos.attackers_to(attack, target);
    Bitboard candidates = direct;
    while (candidates)
    {
        const Square from = candidates.pop_lsb();
        if (type_of(pos.piece_on(from)) == KNIGHT)
            continue;
        const Bitboard revealed = pos.attackers_to(attack, target, pos.pieces() ^ from);
        if (direct.andnot(revealed))
            return true;
    }
    return false;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_ADDITIONAL_EFFECT_H_INCLUDED
