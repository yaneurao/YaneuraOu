// Based on OpenShogiLib std/osl/checkmate/libertyEstimator.h, LibertyEstimator::attackH.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_FRONTIER_ESTIMATE_H_INCLUDED
#define GPS_DFPN_FRONTIER_ESTIMATE_H_INCLUDED

#include <cassert>
#include <cstdint>

#include "../../position.h"
#include "proof_cost.h"
#include "proof_disproof.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 着手前の利き数。打った駒自身は含まない。
struct CheckSupport {
    int attack, defense;
};

inline CheckSupport check_support(const Position& pos, Move move, EffectCountCache* cache) {
    const Color attack = pos.side_to_move();
    return {int(effect_count_cached(pos, attack, move.to_sq(), cache)),
            int(effect_count_cached(pos, ~attack, move.to_sq(), cache))};
}

// OSLのPureLibertyEstimatorが予測した自由度を受け取り、着手前の
// 攻防の利きと捕獲駒による補正を加える。自由度の予測はliberty_estimate.hで行う。
inline ProofDisproof attack_frontier_estimate(const Position& pos, Move move,
                                              std::uint32_t liberty_proof, CheckSupport support,
                                              std::uint8_t* proof_cost = nullptr) {
    assert(move.is_ok() && liberty_proof > 0 && liberty_proof < ProofDisproof::PROOF_LIMIT - 2);
    const Square to = move.to_sq();
    const auto [attack_support, defense_support] = support;
    std::uint32_t proof = liberty_proof + (defense_support >= 2 ? 1 : 0);
    std::uint32_t disproof = 1;
    // 未探索の子では同じ着手先の利き数で証明コストも求め、再照会を省く。
    const int attackers = attack_support + int(move.is_drop());
    const bool capture = !move.is_drop() && !pos.empty(to);
    if (proof_cost)
        *proof_cost = capture ? 0 : sacrifice_proof_cost(move, attackers, defense_support);
    if (attackers > defense_support)
        disproof = 2;
    else if (capture)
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

inline ProofDisproof attack_frontier_estimate(const Position& pos, Move move,
                                              std::uint32_t liberty_proof, EffectCountCache* cache = nullptr,
                                              std::uint8_t* proof_cost = nullptr) {
    return attack_frontier_estimate(pos, move, liberty_proof, check_support(pos, move, cache), proof_cost);
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_FRONTIER_ESTIMATE_H_INCLUDED
