// Experimental composition of sufficient lower and upper mate bounds.
#ifndef GPS_DFPN_RESTRICTED_ROOT_BOUND_STUDY_H_INCLUDED
#define GPS_DFPN_RESTRICTED_ROOT_BOUND_STUDY_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <utility>
#include <vector>

#include "meaningful_root_lower_study.h"
#include "recursive_zero_prefix_study.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class RestrictedRootBoundStatus { Established, Unknown, Limit, Stopped, Invalid };

// The lower proof uses only king moves and sole-checker captures. The upper
// proof uses restricted recursive zero terminals. Established is a bounded
// study result; no full PV or general Kakinoki algorithm is provided.
class RestrictedRootBoundStudy {
   public:
    RestrictedRootBoundStatus run(Position& root, const std::vector<ExactHistoryPosition>& history,
                                  int plies, std::uint64_t node_limit, std::size_t history_limit,
                                  const std::atomic<bool>* stop = nullptr, ZeroPrefixSample* sample = nullptr,
                                  std::vector<MeaningfulRootResponse>* lower_responses = nullptr) {
        nodes_ = lower_nodes_ = upper_nodes_ = 0;
        first_ = Move::none();
        if (sample) *sample = {};
        if (lower_responses) lower_responses->clear();
        if (stop && stop->load(std::memory_order_relaxed)) return RestrictedRootBoundStatus::Stopped;
        if (plies < 3 || !(plies & 1)) return RestrictedRootBoundStatus::Invalid;
        const auto before = root.sfen();
        MeaningfulRootLowerStudy lower;
        std::vector<MeaningfulRootResponse> responses;
        const auto lowerStatus = lower.run(root, history, plies - 2, node_limit, history_limit, stop,
                                           lower_responses ? &responses : nullptr);
        nodes_ = lower_nodes_ = lower.nodes_searched();
        if (root.sfen() != before) return RestrictedRootBoundStatus::Invalid;
        if (lowerStatus == MeaningfulLowerStatus::Stopped) return RestrictedRootBoundStatus::Stopped;
        if (lowerStatus == MeaningfulLowerStatus::Limit) return RestrictedRootBoundStatus::Limit;
        if (lowerStatus == MeaningfulLowerStatus::Invalid) return RestrictedRootBoundStatus::Invalid;
        if (lowerStatus != MeaningfulLowerStatus::Proven) return RestrictedRootBoundStatus::Unknown;
        if (nodes_ >= node_limit) return RestrictedRootBoundStatus::Limit;
        RecursiveZeroPrefixStudy upper;
        ZeroPrefixSample candidate;
        const auto upperStatus = upper.run(root, history, root.side_to_move(), plies,
                                           node_limit - nodes_, history_limit, stop, Move::none(), false
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                                           , false, false, true
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                                           , nullptr, sample ? &candidate : nullptr);
        upper_nodes_ = upper.nodes_searched();
        nodes_ += upper_nodes_;
        ExactRepetitionHistory restored;
        if (root.sfen() != before || restored.start(root, history, history_limit, 0) != HistoryStatus::Ready)
            return RestrictedRootBoundStatus::Invalid;
        if (upperStatus == ZeroPrefixStatus::Stopped) return RestrictedRootBoundStatus::Stopped;
        if (upperStatus == ZeroPrefixStatus::Limit) return RestrictedRootBoundStatus::Limit;
        if (upperStatus == ZeroPrefixStatus::Invalid) return RestrictedRootBoundStatus::Invalid;
        if (upperStatus != ZeroPrefixStatus::MateWithinBound) return RestrictedRootBoundStatus::Unknown;
        const Move first = upper.proven_root_move();
        const MoveList<LEGAL_ALL> legal(root);
        if (!first.is_ok() || std::find(legal.begin(), legal.end(), first) == legal.end() || !root.gives_check(first))
            return RestrictedRootBoundStatus::Invalid;
        if (sample) {
            if (candidate.moves.empty() || candidate.moves.front() != first || candidate.end == ZeroPrefixSampleEnd::None)
                return RestrictedRootBoundStatus::Invalid;
            *sample = std::move(candidate);
        }
        first_ = first;
        if (lower_responses) *lower_responses = std::move(responses);
        return RestrictedRootBoundStatus::Established;
    }
    std::uint64_t nodes_searched() const { return nodes_; }
    std::uint64_t lower_nodes() const { return lower_nodes_; }
    std::uint64_t upper_nodes() const { return upper_nodes_; }
    Move first_move() const { return first_; }

   private:
    std::uint64_t nodes_ = 0, lower_nodes_ = 0, upper_nodes_ = 0;
    Move first_ = Move::none();
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_RESTRICTED_ROOT_BOUND_STUDY_H_INCLUDED
