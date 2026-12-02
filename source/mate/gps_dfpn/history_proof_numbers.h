// Conservative proof-number aggregation for experimental history-aware search.
#ifndef GPS_DFPN_HISTORY_PROOF_NUMBERS_H_INCLUDED
#define GPS_DFPN_HISTORY_PROOF_NUMBERS_H_INCLUDED

#include <algorithm>
#include <cstdint>
#include <vector>

#include "history_bounded_proof.h"
#include "proof_disproof.h"

namespace YaneuraOu::Mate::GpsDfpn {

// Refutedは指定された手数以内での結果。将棋全体の不詰の証明ではない。
enum class HistoryProofOutcome { Mate, Refuted, Unknown, Invalid };
struct HistoryProofNumbers {
    HistoryProofOutcome outcome = HistoryProofOutcome::Unknown;
    std::uint32_t proof = 1, disproof = 1;
    // Unknownでも、履歴によって判定できない循環は同じ経路を再探索しても進展しない。
    bool expandable = true;
};

// 循環が確実に詰みでない場合のみRefuted。判定できない連続王手はUnknown。
inline HistoryProofNumbers history_fourfold_numbers(FourfoldCheck checking, Color attacker) {
    if ((attacker == BLACK || attacker == WHITE) && fourfold_definitely_not_mate(checking, attacker))
        return {HistoryProofOutcome::Refuted, 0, 0};
    return {HistoryProofOutcome::Unknown, 1, 1, false};
}

// 子について合法性・打歩詰め・深さ・履歴を判定済みであること。
// 未確定の子の数値は正の有限値に限り、終端や未生成手の判定は呼び出し側で行う。
// 空の子集合を勝敗に変換しない。値の飽和も確定結果にしない。
inline HistoryProofNumbers aggregate_history_proof_numbers(bool attacking,
                                                            const std::vector<HistoryProofNumbers>& children) {
    if (children.empty()) return {HistoryProofOutcome::Invalid, 0, 0};
    constexpr std::uint32_t maxProof = ProofDisproof::PROOF_LIMIT - 1;
    constexpr std::uint32_t maxDisproof = ProofDisproof::DISPROOF_LIMIT - 1;
    bool anyMate = false, anyRefuted = false, anyUnknown = false;
    bool proofExpandable = false, disproofExpandable = false;
    std::uint32_t minProof = maxProof, minDisproof = maxDisproof;
    std::uint64_t sumProof = 0, sumDisproof = 0;
    for (const auto& child : children)
    {
        if (child.outcome == HistoryProofOutcome::Invalid) return {HistoryProofOutcome::Invalid, 0, 0};
        if (child.outcome == HistoryProofOutcome::Mate) { anyMate = true; continue; }
        if (child.outcome == HistoryProofOutcome::Refuted) { anyRefuted = true; continue; }
        if (child.outcome != HistoryProofOutcome::Unknown || !child.proof || !child.disproof
            || child.proof > maxProof || child.disproof > maxDisproof)
            return {HistoryProofOutcome::Invalid, 0, 0};
        anyUnknown = true;
        if (child.proof < minProof) proofExpandable = child.expandable;
        else if (child.proof == minProof) proofExpandable |= child.expandable;
        if (child.disproof < minDisproof) disproofExpandable = child.expandable;
        else if (child.disproof == minDisproof) disproofExpandable |= child.expandable;
        minProof = std::min(minProof, child.proof);
        minDisproof = std::min(minDisproof, child.disproof);
        sumProof = std::min<std::uint64_t>(maxProof, sumProof + child.proof);
        sumDisproof = std::min<std::uint64_t>(maxDisproof, sumDisproof + child.disproof);
    }
    if (attacking && anyMate) return {HistoryProofOutcome::Mate, 0, 0};
    if (!attacking && anyRefuted) return {HistoryProofOutcome::Refuted, 0, 0};
    if (!anyUnknown) return {attacking ? HistoryProofOutcome::Refuted : HistoryProofOutcome::Mate, 0, 0};
    // ORの反証済み子とANDの証明済み子はそれぞれ合計に0を加える。
    return {HistoryProofOutcome::Unknown,
            attacking ? minProof : static_cast<std::uint32_t>(sumProof),
            attacking ? static_cast<std::uint32_t>(sumDisproof) : minDisproof,
            attacking ? proofExpandable : disproofExpandable};
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_PROOF_NUMBERS_H_INCLUDED
