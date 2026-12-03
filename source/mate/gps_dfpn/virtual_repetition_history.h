// Conservative repetition tracking across a hypothetical hand transfer.
#ifndef GPS_DFPN_VIRTUAL_REPETITION_HISTORY_H_INCLUDED
#define GPS_DFPN_VIRTUAL_REPETITION_HISTORY_H_INCLUDED

#include <algorithm>
#include <cstdint>
#include <vector>

#include "exact_repetition_history.h"
#include "virtual_return_position.h"

namespace YaneuraOu::Mate::GpsDfpn {

// Study-only: a fourfold match is always inconclusive, never adjudicated. The
// virtual transfer is not a legal move; this class is not yet connected to a solver.
// The caller must enter only legal moves from the last recorded virtual position.
class VirtualRepetitionHistory {
   public:
    HistoryStatus start(const Position& actual, const std::vector<ExactHistoryPosition>& actual_history,
                        const Position& hypothetical, Color attacker, const VirtualHandTransfers& transfers,
                        std::size_t history_limit, std::size_t path_limit) {
        positions_.clear();
        initial_size_ = 0;
        path_limit_ = path_limit;
        const auto expected = virtual_return_sfen(actual, attacker, transfers);
        if (!expected || hypothetical.sfen() != *expected || hypothetical.rep_window() != 0)
            return HistoryStatus::InvalidHistory;
        ExactRepetitionHistory validation;
        const auto status = validation.start(actual, actual_history, history_limit, 0);
        if (status != HistoryStatus::Ready) return status;
        positions_ = actual_history;
        const ExactHistoryPosition root(hypothetical);
        if (std::count(positions_.begin(), positions_.end(), root) >= 3) {
            positions_.clear();
            return HistoryStatus::Fourfold;
        }
        positions_.push_back(root);
        initial_size_ = positions_.size();
        root_ply_ = hypothetical.game_ply();
        return HistoryStatus::Ready;
    }

    HistoryStatus start(const Position& actual, const std::vector<ExactHistoryPosition>& actual_history,
                        const Position& hypothetical, Color attacker, PieceType captured,
                        std::size_t history_limit, std::size_t path_limit) {
        VirtualHandTransfers transfers;
        if (!transfers.add(captured)) {
            positions_.clear();
            initial_size_ = 0;
            return HistoryStatus::InvalidHistory;
        }
        return start(actual, actual_history, hypothetical, attacker, transfers, history_limit, path_limit);
    }

    HistoryStatus enter(const Position& pos) {
        if (!initial_size_) return HistoryStatus::InvalidHistory;
        const auto depth = positions_.size() - initial_size_;
        if (depth >= path_limit_) return HistoryStatus::PathLimit;
        const auto delta = std::int64_t(pos.game_ply()) - std::int64_t(root_ply_);
        if (delta <= 0 || static_cast<std::uint64_t>(delta - 1) != depth)
            return HistoryStatus::InvalidHistory;
        HASH_KEY previous;
        if (!pos.mate_history_key(1, previous) || previous != positions_.back().key)
            return HistoryStatus::InvalidHistory;
        const ExactHistoryPosition current(pos);
        if (positions_.back().turn == current.turn) return HistoryStatus::InvalidHistory;
        if (std::count(positions_.begin(), positions_.end(), current) >= 3) return HistoryStatus::Fourfold;
        positions_.push_back(current);
        return HistoryStatus::Ready;
    }

    bool current(const Position& pos) const {
        return initial_size_ && positions_.back() == ExactHistoryPosition(pos)
            && positions_.back().checked == bool(pos.checkers());
    }
    bool can_leave(const Position& pos) const {
        return initial_size_ && positions_.size() > initial_size_ && current(pos);
    }
    bool leave(const Position& pos) {
        if (!can_leave(pos)) return false;
        positions_.pop_back();
        return true;
    }
    std::size_t size() const { return positions_.size(); }

   private:
    std::vector<ExactHistoryPosition> positions_;
    std::size_t initial_size_ = 0, path_limit_ = 0;
    int root_ply_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_VIRTUAL_REPETITION_HISTORY_H_INCLUDED
