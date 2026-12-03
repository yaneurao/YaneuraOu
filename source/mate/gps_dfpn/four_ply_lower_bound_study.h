// Sufficient lower bound using non-interposition defenses.
#ifndef GPS_DFPN_FOUR_PLY_LOWER_BOUND_STUDY_H_INCLUDED
#define GPS_DFPN_FOUR_PLY_LOWER_BOUND_STUDY_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <vector>

#include "history_search_context.h"
#include "../../movegen.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class FourPlyLowerStatus { AtLeastFour, Unknown, Limit, Stopped, Invalid };

// A sufficient lower bound, not an exact mate length: one legal king move or
// capture of the sole checker must survive every checking reply by another
// legal, non-repeating defense of the same kinds. Other defenses and all
// repetitions are inconclusive; paths and positions are restored.
class FourPlyLowerBoundStudy {
   public:
    FourPlyLowerStatus run(Position& root, const std::vector<ExactHistoryPosition>& history,
                           std::uint64_t node_limit, std::size_t history_limit,
                           const std::atomic<bool>* stop = nullptr, Move root_witness = Move::none()) {
        nodes_ = 0;
        checking_moves_ = 0;
        witness_ = Move::none();
        limit_ = node_limit;
        stop_ = stop;
        if (stop_ && stop_->load(std::memory_order_relaxed)) return FourPlyLowerStatus::Stopped;
        if (!root.checkers() || root.square<KING>(root.side_to_move()) == SQ_NB) return FourPlyLowerStatus::Invalid;
        const auto status = path_.start(root, history, ~root.side_to_move(), history_limit, 3);
        if (status != HistoryStatus::Ready) return FourPlyLowerStatus::Unknown;
        if (!consume()) return FourPlyLowerStatus::Limit;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (root.remaining_state_capacity() < 3) return FourPlyLowerStatus::Unknown;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        const MoveList<LEGAL_ALL> defenses(root);
        for (const Move escape : defenses) {
            if (root_witness.is_ok() && escape != root_witness) continue;
            if (!is_meaningful_defense(root, escape)) continue;
            if (stopped()) return FourPlyLowerStatus::Stopped;
            if (!consume()) return FourPlyLowerStatus::Limit;
            root.do_move(escape);
            const auto entered = path_.enter(root);
            FourPlyLowerStatus result = FourPlyLowerStatus::Unknown;
            if (entered == HistoryStatus::Ready) {
                result = after_escape(root);
                if (!path_.leave(root)) result = FourPlyLowerStatus::Invalid;
            }
            root.undo_move(escape);
            if (result == FourPlyLowerStatus::AtLeastFour) { witness_ = escape; return result; }
            if (result == FourPlyLowerStatus::Stopped || result == FourPlyLowerStatus::Limit
                || result == FourPlyLowerStatus::Invalid) return result;
        }
        return FourPlyLowerStatus::Unknown;
    }
    std::uint64_t nodes_searched() const { return nodes_; }
    std::uint64_t checking_moves() const { return checking_moves_; }
    Move witness() const { return witness_; }

   private:
    FourPlyLowerStatus after_escape(Position& pos) {
        const MoveList<LEGAL_ALL> attacks(pos);
        for (const Move attack : attacks) {
            if (stopped()) return FourPlyLowerStatus::Stopped;
            if (!pos.gives_check(attack)) continue;
            ++checking_moves_;
            if (!consume()) return FourPlyLowerStatus::Limit;
            pos.do_move(attack);
            const auto entered = path_.enter(pos);
            FourPlyLowerStatus result = FourPlyLowerStatus::Unknown;
            if (entered == HistoryStatus::Ready) {
                result = has_safe_defense(pos);
                if (!path_.leave(pos)) result = FourPlyLowerStatus::Invalid;
            }
            pos.undo_move(attack);
            if (result != FourPlyLowerStatus::AtLeastFour) return result;
        }
        return FourPlyLowerStatus::AtLeastFour;
    }
    FourPlyLowerStatus has_safe_defense(Position& pos) {
        const auto king = pos.square<KING>(pos.side_to_move());
        if (king == SQ_NB || !pos.checkers()) return FourPlyLowerStatus::Invalid;
        const MoveList<LEGAL_ALL> defenses(pos);
        for (const Move move : defenses) {
            if (!is_meaningful_defense(pos, move)) continue;
            if (stopped()) return FourPlyLowerStatus::Stopped;
            if (!consume()) return FourPlyLowerStatus::Limit;
            pos.do_move(move);
            const auto entered = path_.enter(pos);
            bool restored = true;
            if (entered == HistoryStatus::Ready) restored = path_.leave(pos);
            pos.undo_move(move);
            if (!restored) return FourPlyLowerStatus::Invalid;
            if (entered == HistoryStatus::Ready) return FourPlyLowerStatus::AtLeastFour;
        }
        return FourPlyLowerStatus::Unknown;
    }
    static bool is_meaningful_defense(const Position& pos, Move move) {
        if (move.is_drop()) return false;
        if (move.from_sq() == pos.square<KING>(pos.side_to_move())) return true;
        auto checkers = pos.checkers();
        return checkers && !checkers.more_than_one() && move.to_sq() == checkers.pop_lsb();
    }
    bool stopped() const { return stop_ && stop_->load(std::memory_order_relaxed); }
    bool consume() { if (nodes_ >= limit_) return false; ++nodes_; return true; }
    HistorySearchContext path_{0, 0};
    const std::atomic<bool>* stop_ = nullptr;
    std::uint64_t nodes_ = 0, limit_ = 0, checking_moves_ = 0;
    Move witness_ = Move::none();
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_FOUR_PLY_LOWER_BOUND_STUDY_H_INCLUDED
