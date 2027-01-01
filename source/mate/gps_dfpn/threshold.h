// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::attack and defense.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_THRESHOLD_H_INCLUDED
#define GPS_DFPN_THRESHOLD_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>

#include "../../extra/bitop.h"
#include "proof_disproof.h"

namespace YaneuraOu::Mate::GpsDfpn {

inline constexpr std::uint32_t RootProofThreshold = 65536u * 1024;
inline constexpr std::uint32_t RootDisproofThreshold = 65536u * 1024;
inline constexpr std::uint32_t AdHocSumScale = 128;

// OSLのslow_increase: n > 1 のとき、2進数での桁数を返す。
inline std::uint32_t slow_increase(std::uint32_t n) {
    // 最下位ビットを立てると、0も1桁として扱え、他の値の桁数は変わらない。
    return 1 + MSB32(n | 1u);
}

// OSLのADHOC_SUM_RESTRICTION。上限以上の合計や最小値0には適用しない。
inline std::uint64_t restrict_sum(std::uint64_t sum, std::uint32_t minimum,
                                  std::uint32_t root_threshold) {
    const std::uint64_t base = std::uint64_t(minimum) * AdHocSumScale;
    if (sum < root_threshold && minimum > 0 && sum > base)
        return base + slow_increase(static_cast<std::uint32_t>(sum - base));
    return sum;
}

// 攻方の子探索に渡す閾値。反証数の閾値は集計方法に対応する関数で逆算する。
// すでに親の閾値に達した場合や値が表現範囲外なら、子探索を開始しない。
template<typename DisproofBound>
inline std::optional<ProofDisproof> attack_child_threshold_with(
  ProofDisproof parent, std::uint32_t second_proof, std::uint32_t proof_average,
  std::uint32_t proof_cost, std::uint64_t sum_disproof, DisproofBound child_bound) {
    if (parent.is_final() || parent.proof() >= ProofDisproof::PROOF_LIMIT
        || parent.disproof() >= ProofDisproof::DISPROOF_LIMIT || sum_disproof >= parent.disproof())
        return std::nullopt;
    const auto bound = std::min<std::uint64_t>(std::uint64_t(second_proof) + proof_average,
                                                parent.proof());
    const auto disproof = child_bound(parent.disproof());
    if (bound <= proof_cost || disproof == 0 || disproof >= ProofDisproof::DISPROOF_LIMIT)
        return std::nullopt;
    return ProofDisproof(static_cast<std::uint32_t>(bound - proof_cost),
                         static_cast<std::uint32_t>(disproof));
}

inline std::optional<ProofDisproof> attack_child_threshold(
  ProofDisproof parent, std::uint32_t second_proof, std::uint32_t proof_average,
  std::uint32_t proof_cost, std::uint64_t sum_disproof, std::uint32_t child_disproof) {
    return attack_child_threshold_with(parent, second_proof, proof_average, proof_cost, sum_disproof,
      [&](std::uint32_t limit) { return limit - sum_disproof + child_disproof; });
}

inline std::optional<ProofDisproof> defense_child_threshold(
  ProofDisproof parent, std::uint32_t second_disproof, std::uint32_t disproof_average,
  std::uint64_t sum_proof, std::uint32_t child_proof) {
    if (parent.is_final() || parent.proof() >= ProofDisproof::PROOF_LIMIT
        || parent.disproof() >= ProofDisproof::DISPROOF_LIMIT || sum_proof >= parent.proof())
        return std::nullopt;
    const auto proof = std::uint64_t(parent.proof()) - sum_proof + child_proof;
    const auto bound = std::min<std::uint64_t>(std::uint64_t(second_disproof) + disproof_average,
                                                parent.disproof());
    if (proof == 0 || proof >= ProofDisproof::PROOF_LIMIT || bound == 0)
        return std::nullopt;
    return ProofDisproof(static_cast<std::uint32_t>(proof), static_cast<std::uint32_t>(bound));
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_THRESHOLD_H_INCLUDED
