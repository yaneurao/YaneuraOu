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
        entries_.clear();
        move_depth_ = 0;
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
            entries_.clear();
            move_depth_ = 0;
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
            entries_.clear();
            move_depth_ = 0;
            initial_size_ = 0;
            return HistoryStatus::InvalidHistory;
        }
        return start(actual, actual_history, hypothetical, attacker, transfers, history_limit, path_limit);
    }

    HistoryStatus enter(const Position& pos) {
        if (!initial_size_) return HistoryStatus::InvalidHistory;
        if (entries_.size() >= path_limit_) return HistoryStatus::PathLimit;
        const auto delta = std::int64_t(pos.game_ply()) - std::int64_t(root_ply_);
        if (delta <= 0 || static_cast<std::uint64_t>(delta - 1) != move_depth_)
            return HistoryStatus::InvalidHistory;
        HASH_KEY previous;
        if (!pos.mate_history_key(1, previous) || previous != positions_.back().key)
            return HistoryStatus::InvalidHistory;
        const ExactHistoryPosition current(pos);
        if (positions_.back().turn == current.turn) return HistoryStatus::InvalidHistory;
        if (std::count(positions_.begin(), positions_.end(), current) >= 3) return HistoryStatus::Fourfold;
        positions_.push_back(current);
        entries_.push_back(false);
        ++move_depth_;
        return HistoryStatus::Ready;
    }

    // A new hypothetical return is a same-ply state transition, not a move.
    // Both positions must remain available so the caller can undo this transition.
    HistoryStatus enter_transfer(const Position& before, const Position& after, Color attacker, PieceType piece) {
        if (!current(before) || std::int64_t(before.game_ply()) - std::int64_t(root_ply_)
                                    != static_cast<std::int64_t>(move_depth_))
            return HistoryStatus::InvalidHistory;
        if (entries_.size() >= path_limit_) return HistoryStatus::PathLimit;
        const auto expected = virtual_return_sfen(before, attacker, piece);
        if (!expected || after.sfen() != *expected || after.rep_window() != 0)
            return HistoryStatus::InvalidHistory;
        const ExactHistoryPosition next(after);
        if (std::count(positions_.begin(), positions_.end(), next) >= 3) return HistoryStatus::Fourfold;
        positions_.push_back(next);
        entries_.push_back(true);
        return HistoryStatus::Ready;
    }

    bool current(const Position& pos) const {
        return initial_size_ && positions_.back() == ExactHistoryPosition(pos)
            && positions_.back().checked == bool(pos.checkers())
            && std::int64_t(pos.game_ply()) - std::int64_t(root_ply_) == static_cast<std::int64_t>(move_depth_);
    }
    bool can_leave(const Position& pos) const {
        return initial_size_ && !entries_.empty() && !entries_.back() && current(pos);
    }
    bool leave(const Position& pos) {
        if (!can_leave(pos)) return false;
        positions_.pop_back();
        entries_.pop_back();
        --move_depth_;
        return true;
    }
    bool leave_transfer(const Position& before, const Position& after) {
        if (!initial_size_ || entries_.empty() || !entries_.back() || !current(after)
            || before.game_ply() != after.game_ply()
            || std::int64_t(after.game_ply()) - std::int64_t(root_ply_) != static_cast<std::int64_t>(move_depth_)
            || !(positions_[positions_.size() - 2] == ExactHistoryPosition(before))
            || positions_[positions_.size() - 2].checked != bool(before.checkers())) return false;
        positions_.pop_back();
        entries_.pop_back();
        return true;
    }
    std::size_t size() const { return positions_.size(); }

   private:
    std::vector<ExactHistoryPosition> positions_;
    std::vector<bool> entries_; // true: same-ply transfer, false: legal move
    std::size_t initial_size_ = 0, path_limit_ = 0, move_depth_ = 0;
    int root_ply_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_VIRTUAL_REPETITION_HISTORY_H_INCLUDED
