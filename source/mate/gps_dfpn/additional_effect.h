// Based on OpenShogiLib core/osl/additionalEffect.cc, AdditionalEffect::hasEffect.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_ADDITIONAL_EFFECT_H_INCLUDED
#define GPS_DFPN_ADDITIONAL_EFFECT_H_INCLUDED

#include <cassert>

#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 直接利いている駒を一枚取り除いたとき、その背後の味方遠方駒から
// targetに利きが現れるかを調べる。桂馬の直接利きは元実装と同様に除く。
inline bool has_additional_attack_from(const Position& pos, Square target, Color attack, Bitboard direct) {
    Bitboard candidates = direct;
    while (candidates)
    {
        const Square from = candidates.pop_lsb();
        // 本家の longEffectNumTable と同じく、target から from を通る
        // １方向だけを見る。成る前の桂の跳躍には背後の利きがない。
        const auto direction = Effect8::directions_of(target, from);
        if (!direction)
            continue;
        Bitboard sliders = direction & Effect8::DIRECTIONS_DIAG ? pos.pieces(BISHOP_HORSE)
                                                               : pos.pieces(ROOK_DRAGON);
        if (direction == (attack == BLACK ? Effect8::DIRECTIONS_D : Effect8::DIRECTIONS_U))
            sliders |= pos.pieces(LANCE);
        sliders &= pos.pieces(attack);
        if (sliders && (Attacks::directEffect(from, Effect8::direct_of(target, from), pos.pieces()) & sliders)) {
#if defined(GPS_PACKED_EFFECT_VERIFY)
            if (pos.gps_effect_valid() && !pos.gps_additional_attack(target, attack)) std::abort();
#endif
            return true;
        }
    }
#if defined(GPS_PACKED_EFFECT_VERIFY)
    if (pos.gps_effect_valid() && pos.gps_additional_attack(target, attack)) std::abort();
#endif
    return false;
}

inline bool has_additional_attack(const Position& pos, Square target, Color attack) {
    assert(target < SQ_NB && (attack == BLACK || attack == WHITE));
#if defined(GPS_PACKED_EFFECT_STUDY) && !defined(GPS_PACKED_EFFECT_VERIFY)
    if (pos.gps_effect_valid()) return pos.gps_additional_attack(target, attack);
#endif
    return has_additional_attack_from(pos, target, attack, pos.attackers_to(attack, target));
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_ADDITIONAL_EFFECT_H_INCLUDED
