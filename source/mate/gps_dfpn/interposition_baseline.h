// Study-only baseline when immediate interpositions are excluded.
#ifndef GPS_DFPN_INTERPOSITION_BASELINE_H_INCLUDED
#define GPS_DFPN_INTERPOSITION_BASELINE_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <vector>

#include "../../attacks.h"
#include "history_bounded_proof.h"
#include "history_search_context.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class InterpositionBaselineStatus { ExactOrdinary, NotExactOrdinary, Unknown, Limit, Stopped, Invalid };

// Finds whether an even bound is exactly the ordinary mate length after
// excluding all immediate interpositions. This is a baseline experiment, not
// recursive Kakinoki adjudication; nested interpositions are still counted.
class InterpositionBaseline {
   public:
    InterpositionBaselineStatus run(Position& actual, const std::vector<ExactHistoryPosition>& history,
                                    int bound, std::uint64_t node_limit, std::size_t history_limit,
                                    const std::atomic<bool>* stop = nullptr) {
        nodes_ = 0;
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
        nested_interposition_seen_ = false;
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
        limit_ = node_limit;
        stop_ = stop;
        if (stop_ && stop_->load(std::memory_order_relaxed)) return InterpositionBaselineStatus::Stopped;
        if (bound < 0 || (bound & 1)) return InterpositionBaselineStatus::Invalid;
        const auto current = within(actual, history, bound, history_limit);
        if (current == BoundStatus::Exceeds) return InterpositionBaselineStatus::NotExactOrdinary;
        if (current != BoundStatus::Within) return translate(current);
        if (!bound) return InterpositionBaselineStatus::ExactOrdinary;
        const auto shorter = within(actual, history, bound - 2, history_limit);
        if (shorter == BoundStatus::Exceeds) return InterpositionBaselineStatus::ExactOrdinary;
        if (shorter == BoundStatus::Within) return InterpositionBaselineStatus::NotExactOrdinary;
        return translate(shorter);
    }
    std::uint64_t nodes_searched() const { return nodes_; }
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
    bool nested_interposition_seen() const { return nested_interposition_seen_; }
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)

   private:
    enum class BoundStatus { Within, Exceeds, Unknown, Limit, Stopped, Invalid };
    static InterpositionBaselineStatus translate(BoundStatus status) {
        switch (status) {
        case BoundStatus::Limit: return InterpositionBaselineStatus::Limit;
        case BoundStatus::Stopped: return InterpositionBaselineStatus::Stopped;
        case BoundStatus::Invalid: return InterpositionBaselineStatus::Invalid;
        default: return InterpositionBaselineStatus::Unknown;
        }
    }
    BoundStatus within(Position& actual, const std::vector<ExactHistoryPosition>& history,
                       int bound, std::size_t history_limit) {
        if (stop_ && stop_->load(std::memory_order_relaxed)) return BoundStatus::Stopped;
        if (nodes_ >= limit_) return BoundStatus::Limit;
        ++nodes_;
        auto checkers = actual.checkers();
        const auto defender = actual.side_to_move();
        const auto king = actual.square<KING>(defender);
        if (!checkers || checkers.more_than_one() || king == SQ_NB) return BoundStatus::Invalid;
        const auto checker = checkers.pop_lsb();
        const auto between = Attacks::between_exclusive_bb(king, checker);
        if (!between) return BoundStatus::Invalid;
        HistorySearchContext context(0, 0);
        if (context.start(actual, history, ~defender, history_limit, 1) != HistoryStatus::Ready)
            return BoundStatus::Unknown;
        const MoveList<LEGAL_ALL> defenses(actual);
        bool unresolved = false;
        for (const Move move : defenses) {
            if (stop_ && stop_->load(std::memory_order_relaxed)) return BoundStatus::Stopped;
            if (between.test(move.to_sq())) continue;
            // A legal non-interposition prevents mate in zero further plies.
            if (!bound) return BoundStatus::Exceeds;
            if (history.size() > history_limit) return BoundStatus::Unknown;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
            if (!actual.remaining_state_capacity()) return BoundStatus::Unknown;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
            if (nodes_ >= limit_) return BoundStatus::Limit;
            ++nodes_;
            actual.do_move(move);
            const auto entered = context.enter(actual);
            BoundStatus result = BoundStatus::Unknown;
            if (entered == HistoryStatus::Ready) {
                auto extended = history;
                extended.emplace_back(actual);
                HistoryBoundedProof proof;
                const auto line = proof.run(actual, bound - 1, limit_ - nodes_, history_limit, stop_,
                                            &extended, false, nullptr, Move::none(), nullptr, true);
                nodes_ += proof.nodes_searched();
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                nested_interposition_seen_ |= proof.nested_interposition_seen();
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                if (line.status == ProofLineStatus::Complete && !line.moves.empty()) result = BoundStatus::Within;
                else if (line.status == ProofLineStatus::MissingProof) result = BoundStatus::Exceeds;
                else if (line.status == ProofLineStatus::NodeLimit) result = BoundStatus::Limit;
                else if (line.status == ProofLineStatus::Stopped) result = BoundStatus::Stopped;
                if (!context.leave(actual)) result = BoundStatus::Unknown;
            }
            actual.undo_move(move);
            if (result == BoundStatus::Exceeds || result == BoundStatus::Limit || result == BoundStatus::Stopped)
                return result;
            if (result != BoundStatus::Within) unresolved = true;
        }
        return unresolved ? BoundStatus::Unknown : BoundStatus::Within;
    }

#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
    bool nested_interposition_seen_ = false;
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
    const std::atomic<bool>* stop_ = nullptr;
    std::uint64_t nodes_ = 0, limit_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_INTERPOSITION_BASELINE_H_INCLUDED
