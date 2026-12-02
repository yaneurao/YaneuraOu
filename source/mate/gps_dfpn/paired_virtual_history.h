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
                              const Position& hypothetical, Color attacker, PieceType captured,
                              std::size_t history_limit, std::size_t path_limit) {
        active_ = false;
        attacker_ = attacker;
        captured_ = captured;
        const auto real = actual_.start(actual, history, history_limit, path_limit);
        if (real != HistoryStatus::Ready) return translate(real, true);
        const auto virtual_status = virtual_.start(actual, history, hypothetical, attacker, captured,
                                                   history_limit, path_limit);
        if (virtual_status != HistoryStatus::Ready) return translate(virtual_status, false);
        initial_actual_size_ = actual_.size();
        active_ = true;
        return PairedHistoryStatus::Ready;
    }

    bool can_follow(const Position& actual, const Position& hypothetical, Move move) const {
        if (!active_ || !current_actual(actual) || !virtual_.current(hypothetical) || !same_transfer(actual, hypothetical))
            return false;
        const MoveList<LEGAL_ALL> actual_moves(actual), virtual_moves(hypothetical);
        return std::find(actual_moves.begin(), actual_moves.end(), move) != actual_moves.end()
            && std::find(virtual_moves.begin(), virtual_moves.end(), move) != virtual_moves.end();
    }

    PairedHistoryStatus enter(const Position& actual, const Position& hypothetical) {
        if (!active_) return PairedHistoryStatus::Invalid;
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
        if (!active_ || actual_.size() <= initial_actual_size_ || !current_actual(actual)
            || !virtual_.can_leave(hypothetical) || !same_transfer(actual, hypothetical)) return false;
        if (!actual_.leave() || !virtual_.leave(hypothetical)) { active_ = false; return false; }
        return true;
    }
    std::size_t actual_size() const { return actual_.size(); }
    std::size_t virtual_size() const { return virtual_.size(); }

   private:
    static PairedHistoryStatus translate(HistoryStatus status, bool real) {
        if (status == HistoryStatus::Fourfold)
            return real ? PairedHistoryStatus::ActualFourfold : PairedHistoryStatus::VirtualFourfold;
        if (status == HistoryStatus::HistoryLimit || status == HistoryStatus::PathLimit) return PairedHistoryStatus::Limit;
        return PairedHistoryStatus::Invalid;
    }
    bool current_actual(const Position& pos) const {
        return !actual_.positions().empty() && actual_.positions().back() == ExactHistoryPosition(pos)
            && actual_.positions().back().checked == bool(pos.checkers());
    }
    bool same_transfer(const Position& actual, const Position& hypothetical) const {
        const auto expected = virtual_return_sfen(actual, attacker_, captured_);
        return expected && *expected == hypothetical.sfen();
    }

    ExactRepetitionHistory actual_;
    VirtualRepetitionHistory virtual_;
    std::size_t initial_actual_size_ = 0;
    Color attacker_ = BLACK;
    PieceType captured_ = NO_PIECE_TYPE;
    bool active_ = false;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_PAIRED_VIRTUAL_HISTORY_H_INCLUDED
