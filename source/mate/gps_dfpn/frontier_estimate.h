// Based on OpenShogiLib std/osl/checkmate/libertyEstimator.h, LibertyEstimator::attackH.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_FRONTIER_ESTIMATE_H_INCLUDED
#define GPS_DFPN_FRONTIER_ESTIMATE_H_INCLUDED

#include <cassert>
#include <cstdint>

#include "../../position.h"
#include "effect_count.h"
#include "proof_disproof.h"

namespace YaneuraOu::Mate::GpsDfpn {

// OSLのPureLibertyEstimatorが予測した自由度を受け取り、着手前の
// 攻防の利きと捕獲駒による補正を加える。自由度の予測はliberty_estimate.hで行う。
inline ProofDisproof attack_frontier_estimate(const Position& pos, Move move,
                                              std::uint32_t liberty_proof, EffectCountCache* effect_cache = nullptr) {
    assert(move.is_ok() && liberty_proof > 0 && liberty_proof < ProofDisproof::PROOF_LIMIT - 2);
    const Color attack = pos.side_to_move();
    const Square to = move.to_sq();
    // 本家の countEffect と同様、差分更新済みの利き数を使う。
    const int attack_support = effect_count_cached(pos, attack, to, effect_cache);
    const int defense_support = effect_count_cached(pos, ~attack, to, effect_cache);
    std::uint32_t proof = liberty_proof + (defense_support >= 2 ? 1 : 0);
    std::uint32_t disproof = 1;
    if (attack_support + int(move.is_drop()) > defense_support)
        disproof = 2;
    else if (!move.is_drop() && !pos.empty(to))
    {
        const PieceType captured = raw_type_of(pos.piece_on(to));
        if (captured == SILVER || captured == GOLD)
            disproof = 2;
        else
            ++proof;
    }
    else
        ++proof;
    return ProofDisproof(proof, disproof);
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_FRONTIER_ESTIMATE_H_INCLUDED
