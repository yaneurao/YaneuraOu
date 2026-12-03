// Conservative lower bound for every checking first move.
#ifndef GPS_DFPN_MEANINGFUL_ROOT_LOWER_STUDY_H_INCLUDED
#define GPS_DFPN_MEANINGFUL_ROOT_LOWER_STUDY_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "meaningful_lower_bound_study.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct MeaningfulRootResponse {
    Move attack;
    Move defense;
};

// Sufficient lower bound only. For every legal checking first move, prove
// survival using king moves or captures of the sole checking piece. Failure to
// find such a defense is unknown, not a proof of mate or optimality.
class MeaningfulRootLowerStudy {
   public:
    MeaningfulLowerStatus run(Position& root, const std::vector<ExactHistoryPosition>& history,
                              int excluded_plies, std::uint64_t node_limit, std::size_t history_limit,
                              const std::atomic<bool>* stop = nullptr,
                              std::vector<MeaningfulRootResponse>* responses = nullptr) {
        nodes_ = checks_ = 0;
        if (responses) responses->clear();
        if (stop && stop->load(std::memory_order_relaxed)) return MeaningfulLowerStatus::Stopped;
        if (excluded_plies <= 0 || !(excluded_plies & 1) || excluded_plies == std::numeric_limits<int>::max()
            || root.square<KING>(~root.side_to_move()) == SQ_NB) return MeaningfulLowerStatus::Invalid;
        HistorySearchContext path(0, 0);
        const auto status = path.start(root, history, root.side_to_move(), history_limit,
                                       static_cast<std::size_t>(excluded_plies) + 1);
        if (status != HistoryStatus::Ready) return MeaningfulLowerStatus::Unknown;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (root.remaining_state_capacity() < static_cast<std::size_t>(excluded_plies) + 1)
            return MeaningfulLowerStatus::Unknown;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (!node_limit) return MeaningfulLowerStatus::Limit;
        ++nodes_;
        const MoveList<LEGAL_ALL> moves(root);
        auto childHistory = history;
        std::vector<MeaningfulRootResponse> candidate;
        for (const Move move : moves) {
            if (!root.gives_check(move)) continue;
            if (stop && stop->load(std::memory_order_relaxed)) return MeaningfulLowerStatus::Stopped;
            ++checks_;
            root.do_move(move);
            const auto entered = path.enter(root);
            auto result = MeaningfulLowerStatus::Unknown;
            Move defense = Move::none();
            if (entered == HistoryStatus::Ready) {
                childHistory.emplace_back(root);
                MeaningfulLowerBoundStudy lower;
                result = lower.run(root, childHistory, excluded_plies - 1, node_limit - nodes_, history_limit, stop);
                if (result == MeaningfulLowerStatus::Proven) defense = lower.witness();
                nodes_ += lower.nodes_searched();
                childHistory.pop_back();
                if (!path.leave(root)) result = MeaningfulLowerStatus::Invalid;
            }
            root.undo_move(move);
            if (result != MeaningfulLowerStatus::Proven) return result;
            if (responses) {
                if (!defense.is_ok()) return MeaningfulLowerStatus::Invalid;
                candidate.push_back({move, defense});
            }
        }
        if (responses) *responses = std::move(candidate);
        return MeaningfulLowerStatus::Proven;
    }
    std::uint64_t nodes_searched() const { return nodes_; }
    std::uint64_t checks_examined() const { return checks_; }

   private:
    std::uint64_t nodes_ = 0, checks_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_MEANINGFUL_ROOT_LOWER_STUDY_H_INCLUDED
