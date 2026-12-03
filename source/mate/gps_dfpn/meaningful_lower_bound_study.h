// Conservative lower bound using only clearly meaningful defenses.
#ifndef GPS_DFPN_MEANINGFUL_LOWER_BOUND_STUDY_H_INCLUDED
#define GPS_DFPN_MEANINGFUL_LOWER_BOUND_STUDY_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <vector>

#include "../../movegen.h"
#include "history_search_context.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class MeaningfulLowerStatus { Proven, Unknown, Limit, Stopped, Invalid };

// Proves that the checked defender cannot be mated within the given even
// number of plies: choose a king move or capture of the sole checker, and
// survive every checking attack with the same restricted defense choices.
// This gives a lower bound only; unknown is not a proof of mate.
class MeaningfulLowerBoundStudy {
   public:
    MeaningfulLowerStatus run(Position& root, const std::vector<ExactHistoryPosition>& history,
                              int excluded_plies, std::uint64_t node_limit, std::size_t history_limit,
                              const std::atomic<bool>* stop = nullptr, Move root_witness = Move::none()) {
        nodes_ = 0;
        witness_ = Move::none();
        limit_ = node_limit;
        stop_ = stop;
        root_witness_ = root_witness;
        if (stopped()) return MeaningfulLowerStatus::Stopped;
        if (excluded_plies < 0 || (excluded_plies & 1) || !root.checkers()
            || root.square<KING>(root.side_to_move()) == SQ_NB) return MeaningfulLowerStatus::Invalid;
        const auto path_limit = static_cast<std::size_t>(excluded_plies) + 1;
        const auto status = path_.start(root, history, ~root.side_to_move(), history_limit, path_limit);
        if (status != HistoryStatus::Ready) return MeaningfulLowerStatus::Unknown;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (root.remaining_state_capacity() < path_limit) return MeaningfulLowerStatus::Unknown;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        return defender(root, excluded_plies, true);
    }
    std::uint64_t nodes_searched() const { return nodes_; }
    Move witness() const { return witness_; }

   private:
    MeaningfulLowerStatus defender(Position& pos, int remaining, bool root) {
        if (stopped()) return MeaningfulLowerStatus::Stopped;
        if (!consume()) return MeaningfulLowerStatus::Limit;
        if (!pos.checkers() || pos.square<KING>(pos.side_to_move()) == SQ_NB) return MeaningfulLowerStatus::Invalid;
        const MoveList<LEGAL_ALL> defenses(pos);
        for (const Move defense : defenses) {
            if (root && root_witness_.is_ok() && defense != root_witness_) continue;
            if (!meaningful(pos, defense)) continue;
            pos.do_move(defense);
            const auto entered = path_.enter(pos);
            MeaningfulLowerStatus result = MeaningfulLowerStatus::Unknown;
            if (entered == HistoryStatus::Ready) {
                result = !remaining ? MeaningfulLowerStatus::Proven : attacker(pos, remaining - 1);
                if (!path_.leave(pos)) result = MeaningfulLowerStatus::Invalid;
            }
            pos.undo_move(defense);
            if (result == MeaningfulLowerStatus::Proven) {
                if (root) witness_ = defense;
                return result;
            }
            if (result == MeaningfulLowerStatus::Limit || result == MeaningfulLowerStatus::Stopped
                || result == MeaningfulLowerStatus::Invalid) return result;
        }
        return MeaningfulLowerStatus::Unknown;
    }
    MeaningfulLowerStatus attacker(Position& pos, int remaining) {
        if (stopped()) return MeaningfulLowerStatus::Stopped;
        if (!consume()) return MeaningfulLowerStatus::Limit;
        const MoveList<LEGAL_ALL> attacks(pos);
        for (const Move attack : attacks) {
            if (!pos.gives_check(attack)) continue;
            pos.do_move(attack);
            const auto entered = path_.enter(pos);
            MeaningfulLowerStatus result = MeaningfulLowerStatus::Unknown;
            if (entered == HistoryStatus::Ready) {
                result = defender(pos, remaining - 1, false);
                if (!path_.leave(pos)) result = MeaningfulLowerStatus::Invalid;
            }
            pos.undo_move(attack);
            if (result != MeaningfulLowerStatus::Proven) return result;
        }
        return MeaningfulLowerStatus::Proven;
    }
    static bool meaningful(const Position& pos, Move move) {
        if (move.is_drop()) return false;
        if (move.from_sq() == pos.square<KING>(pos.side_to_move())) return true;
        auto checkers = pos.checkers();
        return checkers && !checkers.more_than_one() && move.to_sq() == checkers.pop_lsb();
    }
    bool stopped() const { return stop_ && stop_->load(std::memory_order_relaxed); }
    bool consume() { if (nodes_ >= limit_) return false; ++nodes_; return true; }
    HistorySearchContext path_{0, 0};
    const std::atomic<bool>* stop_ = nullptr;
    std::uint64_t nodes_ = 0, limit_ = 0;
    Move witness_ = Move::none(), root_witness_ = Move::none();
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_MEANINGFUL_LOWER_BOUND_STUDY_H_INCLUDED
