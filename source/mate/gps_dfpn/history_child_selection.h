// Experimental conservative child selection for history-aware proof numbers.
#ifndef GPS_DFPN_HISTORY_CHILD_SELECTION_H_INCLUDED
#define GPS_DFPN_HISTORY_CHILD_SELECTION_H_INCLUDED

#include <cstddef>
#include <limits>
#include <vector>

#include "history_proof_numbers.h"
#include "threshold.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class HistorySelectionStatus { Selected, Resolved, Threshold, Blocked, Invalid };
struct HistoryChildSelection {
    HistorySelectionStatus status = HistorySelectionStatus::Invalid;
    std::size_t index = std::numeric_limits<std::size_t>::max();
    HistoryProofNumbers parent;
    ProofDisproof child_threshold = ProofDisproof::unknown();
};

// 未確定の最小証明数(攻方) / 最小反証数(玉方)を選ぶ。
// 同値なら展開可能な子を優先する。最小値が全て循環等で展開不能なら未確定で返す。
// OR/ANDの加算は未補正の値を使用する。GPS本体の補正や枝刈りには未接続。
inline HistoryChildSelection select_history_child(bool attacking, const std::vector<HistoryProofNumbers>& children,
                                                  ProofDisproof threshold) {
    HistoryChildSelection result;
    result.parent = aggregate_history_proof_numbers(attacking, children);
    if (result.parent.outcome == HistoryProofOutcome::Invalid || threshold.is_final()
        || threshold.proof() >= ProofDisproof::PROOF_LIMIT || threshold.disproof() >= ProofDisproof::DISPROOF_LIMIT)
        return result;
    if (result.parent.outcome != HistoryProofOutcome::Unknown)
    {
        result.status = HistorySelectionStatus::Resolved;
        return result;
    }
    if (result.parent.proof >= threshold.proof() || result.parent.disproof >= threshold.disproof())
    {
        result.status = HistorySelectionStatus::Threshold;
        return result;
    }
    const auto metric = [attacking](const HistoryProofNumbers& child) {
        return attacking ? child.proof : child.disproof;
    };
    std::size_t best = std::numeric_limits<std::size_t>::max();
    for (std::size_t i = 0; i < children.size(); ++i)
        if (children[i].outcome == HistoryProofOutcome::Unknown
            && (best == std::numeric_limits<std::size_t>::max() || metric(children[i]) < metric(children[best])
                || (metric(children[i]) == metric(children[best]) && children[i].expandable && !children[best].expandable)))
            best = i;
    if (best == std::numeric_limits<std::size_t>::max()) return result;
    if (!children[best].expandable)
    {
        result.status = HistorySelectionStatus::Blocked;
        return result;
    }
    std::uint32_t second = attacking ? ProofDisproof::PROOF_LIMIT - 1 : ProofDisproof::DISPROOF_LIMIT - 1;
    for (std::size_t i = 0; i < children.size(); ++i)
        if (i != best && children[i].outcome == HistoryProofOutcome::Unknown)
            second = std::min(second, metric(children[i]));
    const auto childThreshold = attacking
        ? attack_child_threshold(threshold, second, 1, 0, result.parent.disproof, children[best].disproof)
        : defense_child_threshold(threshold, second, 1, result.parent.proof, children[best].proof);
    if (!childThreshold || childThreshold->proof() <= children[best].proof
                        || childThreshold->disproof() <= children[best].disproof)
    {
        result.status = HistorySelectionStatus::Threshold;
        return result;
    }
    result.status = HistorySelectionStatus::Selected;
    result.index = best;
    result.child_threshold = *childThreshold;
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_CHILD_SELECTION_H_INCLUDED
