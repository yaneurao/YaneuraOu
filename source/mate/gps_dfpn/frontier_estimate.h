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

inline CheckSupport check_support(const Position& pos, Move move, EffectCountCache* cache) {
    const Color attack = pos.side_to_move();
    if (cache)
        return cache->support(pos, attack, move.to_sq());
    return {int(effect_count(pos, attack, move.to_sq())), int(effect_count(pos, ~attack, move.to_sq()))};
}

// OSLのPureLibertyEstimatorが予測した自由度を受け取り、着手前の
// 攻防の利きと捕獲駒による補正を加える。自由度の予測はliberty_estimate.hで行う。
inline ProofDisproof attack_frontier_estimate(const Position& pos, Move move,
                                              std::uint32_t liberty_proof, CheckSupport support,
                                              std::uint8_t* proof_cost = nullptr, bool native_order = false) {
    assert(move.is_ok() && liberty_proof > 0 && liberty_proof < ProofDisproof::PROOF_LIMIT - 2);
    const Square to = move.to_sq();
    const auto [attack_support, defense_support] = support;
    // GPSdfpnの通常生成順用。自由度の見積もりに受方の利き数が入るため、双玉ではさらに
    // 2枚以上の利きに加点すると短い詰みを後回しにしやすいので省く。
    // 片玉と本家照合用ビルドはOSLの補正を維持する。
    std::uint32_t proof = liberty_proof;
#if defined(GPS_DFPN_TRACE_COMPARE)
    constexpr bool native_two_king = false;
#else
    const bool native_two_king = native_order && pos.square<KING>(pos.side_to_move()) != SQ_NB;
#endif
    if (!native_two_king)
        proof += defense_support >= 2;
    std::uint32_t disproof = 1;
    // 未探索の子では同じ着手先の利き数で証明コストも求め、再照会を省く。
    const int attackers = attack_support + int(move.is_drop());
    const bool capture = !move.is_drop() && !pos.empty(to);
    const auto cost = capture ? 0 : sacrifice_proof_cost(move, attackers, defense_support);
    if (proof_cost)
        *proof_cost = cost;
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
    // 子選択で proof_cost を加える。双玉の通常生成順では、捨て駒のコストが
    // 既に付いた王手に、同じ利き不足を理由にさらに1を加えない。
    else if (!native_two_king || !cost)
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
