// Based on OpenShogiLib std/osl/checkmate/dfpn.cc and pieceCost.cc.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PROOF_COST_H_INCLUDED
#define GPS_DFPN_PROOF_COST_H_INCLUDED

#include <array>
#include <cassert>
#include <cstdint>

#include "../../position.h"
#include "effect_count.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 王手の駒が取られやすい場合に、攻方の子の証明数に加算する。
// 手駒からの打ちは攻方の利きを1つ加える。利きは着手前の局面で数える。
inline std::uint8_t attack_proof_cost(const Position& pos, Move move, EffectCountCache* effect_cache = nullptr) {
    assert(move.is_ok() && move.moved_after_piece() != NO_PIECE);
    if (!move.is_drop() && !pos.empty(move.to_sq()))
        return 0;

    constexpr std::array<std::uint8_t, PIECE_TYPE_NB> costs = {
      0, 1, 2, 2, 2, 3, 3, 4, 0, 1, 2, 2, 2, 4, 4, 0};
    const Color attack = pos.side_to_move();
    const Square to = move.to_sq();
    const int attacker_count = effect_count_cached(pos, attack, to, effect_cache) + int(move.is_drop());
    const int defender_count = effect_count_cached(pos, ~attack, to, effect_cache);
    if (attacker_count > defender_count)
        return 0;
    auto cost = costs[type_of(move.moved_after_piece())];
    if (defender_count >= 2 && attacker_count == defender_count)
        cost /= 2;
    return cost;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PROOF_COST_H_INCLUDED
