// Study-only correspondence between an actual and a virtual hand-return path.
#ifndef GPS_DFPN_PAIRED_VIRTUAL_HISTORY_H_INCLUDED
#define GPS_DFPN_PAIRED_VIRTUAL_HISTORY_H_INCLUDED

#include <algorithm>
#include <vector>

#include "../../movegen.h"
#include "virtual_repetition_history.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class PairedHistoryStatus { Ready, Invalid, Limit, ActualFourfold, VirtualFourfold, BothFourfold, Unmapped };

// The caller must call can_follow before making the same move on both positions,
// call enter afterwards, and undo both moves after leave or an unsuccessful enter.
// Repetition is inconclusive; no side is declared to win or lose. A virtual move
// unavailable in the actual position cannot be mirrored and is not adjudicated.
class PairedVirtualHistory {
   public:
    PairedHistoryStatus start(const Position& actual, const std::vector<ExactHistoryPosition>& history,
                              const Position& hypothetical, Color attacker, const VirtualHandTransfers& transfers,
                              std::size_t history_limit, std::size_t path_limit) {
        active_ = false;
        detached_depth_ = 0;
        transfer_stack_.clear();
        attacker_ = attacker;
        transfers_ = transfers;
        const auto real = actual_.start(actual, history, history_limit, path_limit);
        if (real != HistoryStatus::Ready) return translate(real, true);
        const auto virtual_status = virtual_.start(actual, history, hypothetical, attacker, transfers,
                                                   history_limit, path_limit);
        if (virtual_status != HistoryStatus::Ready) return translate(virtual_status, false);
        initial_actual_size_ = actual_.size();
        initial_actual_ply_ = actual.game_ply();
        active_ = true;
        return PairedHistoryStatus::Ready;
    }

    PairedHistoryStatus start(const Position& actual, const std::vector<ExactHistoryPosition>& history,
                              const Position& hypothetical, Color attacker, PieceType captured,
                              std::size_t history_limit, std::size_t path_limit) {
        VirtualHandTransfers transfers;
        if (!transfers.add(captured)) {
            active_ = false;
            return PairedHistoryStatus::Invalid;
        }
        return start(actual, history, hypothetical, attacker, transfers, history_limit, path_limit);
    }

    bool can_follow(const Position& actual, const Position& hypothetical, Move move) const {
        if (!active_ || detached_depth_ || !current_actual(actual) || !virtual_.current(hypothetical)
            || !same_transfer(actual, hypothetical))
            return false;
        const MoveList<LEGAL_ALL> actual_moves(actual), virtual_moves(hypothetical);
        return std::find(actual_moves.begin(), actual_moves.end(), move) != actual_moves.end()
            && std::find(virtual_moves.begin(), virtual_moves.end(), move) != virtual_moves.end();
    }

    // A virtual proof can only cover the actual defender if every actual
    // defense is also present in the virtual legal-move set.
    bool actual_defenses_covered(const Position& actual, const Position& hypothetical) const {
        if (!active_ || detached_depth_ || hypothetical.side_to_move() == attacker_
            || !current_actual(actual) || !virtual_.current(hypothetical) || !same_transfer(actual, hypothetical))
            return false;
        const MoveList<LEGAL_ALL> actual_moves(actual), virtual_moves(hypothetical);
        for (const Move move : actual_moves)
            if (std::find(virtual_moves.begin(), virtual_moves.end(), move) == virtual_moves.end()) return false;
        return true;
    }

    // A virtual-only defense has no corresponding actual move. The caller
    // checks this before entering a detached branch and makes the move only there.
    bool can_detach_defense(const Position& actual, const Position& hypothetical, Move move) const {
        if (!active_ || detached_depth_ || hypothetical.side_to_move() == attacker_
            || !current_actual(actual) || !virtual_.current(hypothetical) || !same_transfer(actual, hypothetical))
            return false;
        const MoveList<LEGAL_ALL> actual_moves(actual), virtual_moves(hypothetical);
        return std::find(virtual_moves.begin(), virtual_moves.end(), move) != virtual_moves.end()
            && std::find(actual_moves.begin(), actual_moves.end(), move) == actual_moves.end();
    }
    // On failure no state is appended. Call only after checking the first
    // virtual-only defense, or after a legal move within that detached branch.
    HistoryStatus enter_detached(const Position& hypothetical) {
        if (!active_) return HistoryStatus::InvalidHistory;
        const auto status = virtual_.enter(hypothetical);
        if (status == HistoryStatus::Ready) ++detached_depth_;
        return status;
    }
    bool leave_detached(const Position& hypothetical) {
        if (!active_ || !detached_depth_ || !virtual_.leave(hypothetical)) return false;
        --detached_depth_;
        return true;
    }

    // In a detached branch there is no actual continuation to map. Preserve
    // the virtual path and leave the actual position at the fork unchanged.
    HistoryStatus enter_detached_transfer(const Position& actual, const Position& before,
                                          const Position& after, PieceType piece) {
        if (!active_ || !detached_depth_ || !current_actual(actual)) return HistoryStatus::InvalidHistory;
        return virtual_.enter_transfer(before, after, attacker_, piece);
    }
    bool leave_detached_transfer(const Position& actual, const Position& before, const Position& after) {
        return active_ && detached_depth_ && current_actual(actual) && virtual_.leave_transfer(before, after);
    }

    // A further same-ply transfer changes only the virtual position. The
    // actual and virtual histories stay intact, and the transfer difference
    // can be restored only after all subsequent moves have been unwound.
    PairedHistoryStatus enter_transfer(const Position& actual, const Position& before,
                                       const Position& after, PieceType piece) {
        if (!active_ || detached_depth_ || !current_actual(actual) || !virtual_.current(before)
            || !same_transfer(actual, before)) return PairedHistoryStatus::Invalid;
        auto next = transfers_;
        if (!next.add(piece)) return PairedHistoryStatus::Invalid;
        const auto expected = virtual_return_sfen(actual, attacker_, next);
        if (!expected || *expected != after.sfen()) return PairedHistoryStatus::Unmapped;
        const auto status = virtual_.enter_transfer(before, after, attacker_, piece);
        if (status != HistoryStatus::Ready) return translate(status, false);
        transfer_stack_.push_back({transfers_, actual_.size(), virtual_.size()});
        transfers_ = next;
        return PairedHistoryStatus::Ready;
    }

    bool leave_transfer(const Position& actual, const Position& before, const Position& after) {
        if (!active_ || detached_depth_ || transfer_stack_.empty() || !current_actual(actual)
            || !same_transfer(actual, after)) return false;
        const auto& saved = transfer_stack_.back();
        if (actual_.size() != saved.actual_size || virtual_.size() != saved.virtual_size) return false;
        const auto expected = virtual_return_sfen(actual, attacker_, saved.transfers);
        if (!expected || *expected != before.sfen() || !virtual_.leave_transfer(before, after)) return false;
        transfers_ = saved.transfers;
        transfer_stack_.pop_back();
        return true;
    }

    PairedHistoryStatus enter(const Position& actual, const Position& hypothetical) {
        if (!active_ || detached_depth_) return PairedHistoryStatus::Invalid;
        if (!same_transfer(actual, hypothetical)) return PairedHistoryStatus::Unmapped;
        HASH_KEY previous;
        if (!actual.mate_history_key(1, previous) || actual_.positions().empty()
            || previous != actual_.positions().back().key) return PairedHistoryStatus::Invalid;
        const auto real = actual_.enter(actual);
        const auto virtual_status = virtual_.enter(hypothetical);
        const bool real_entered = real == HistoryStatus::Ready;
        const bool virtual_entered = virtual_status == HistoryStatus::Ready;
        if (real_entered && virtual_entered) return PairedHistoryStatus::Ready;
        if (real_entered && !actual_.leave()) { active_ = false; return PairedHistoryStatus::Invalid; }
        if (virtual_entered && !virtual_.leave(hypothetical)) { active_ = false; return PairedHistoryStatus::Invalid; }
        if (real == HistoryStatus::Fourfold && virtual_status == HistoryStatus::Fourfold)
            return PairedHistoryStatus::BothFourfold;
        if (real != HistoryStatus::Ready && real != HistoryStatus::Fourfold) return translate(real, true);
        if (virtual_status != HistoryStatus::Ready && virtual_status != HistoryStatus::Fourfold)
            return translate(virtual_status, false);
        return real == HistoryStatus::Fourfold ? PairedHistoryStatus::ActualFourfold : PairedHistoryStatus::VirtualFourfold;
    }

    bool leave(const Position& actual, const Position& hypothetical) {
        if (!active_ || detached_depth_ || actual_.size() <= initial_actual_size_ || !current_actual(actual)
            || !virtual_.can_leave(hypothetical) || !same_transfer(actual, hypothetical)) return false;
        if (!actual_.leave() || !virtual_.leave(hypothetical)) { active_ = false; return false; }
        return true;
    }
    std::size_t actual_size() const { return actual_.size(); }
    std::size_t virtual_size() const { return virtual_.size(); }
    bool current(const Position& actual, const Position& hypothetical, Color attacker, bool detached) const {
        return active_ && attacker == attacker_ && current_actual(actual) && virtual_.current(hypothetical)
            && (detached ? detached_depth_ != 0 : !detached_depth_ && same_transfer(actual, hypothetical));
    }

   private:
    static PairedHistoryStatus translate(HistoryStatus status, bool real) {
        if (status == HistoryStatus::Fourfold)
            return real ? PairedHistoryStatus::ActualFourfold : PairedHistoryStatus::VirtualFourfold;
        if (status == HistoryStatus::HistoryLimit || status == HistoryStatus::PathLimit) return PairedHistoryStatus::Limit;
        return PairedHistoryStatus::Invalid;
    }
    bool current_actual(const Position& pos) const {
        return !actual_.positions().empty() && actual_.positions().back() == ExactHistoryPosition(pos)
            && actual_.positions().back().checked == bool(pos.checkers())
            && std::int64_t(pos.game_ply()) - std::int64_t(initial_actual_ply_)
                   == static_cast<std::int64_t>(actual_.size() - initial_actual_size_);
    }
    bool same_transfer(const Position& actual, const Position& hypothetical) const {
        const auto expected = virtual_return_sfen(actual, attacker_, transfers_);
        return expected && *expected == hypothetical.sfen();
    }

    ExactRepetitionHistory actual_;
    VirtualRepetitionHistory virtual_;
    struct TransferFrame {
        VirtualHandTransfers transfers;
        std::size_t actual_size, virtual_size;
    };
    std::vector<TransferFrame> transfer_stack_;
    std::size_t initial_actual_size_ = 0, detached_depth_ = 0;
    int initial_actual_ply_ = 0;
    Color attacker_ = BLACK;
    VirtualHandTransfers transfers_;
    bool active_ = false;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_PAIRED_VIRTUAL_HISTORY_H_INCLUDED
