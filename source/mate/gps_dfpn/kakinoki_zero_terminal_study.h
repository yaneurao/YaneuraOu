// Restricted Kakinoki-style terminal study; not a production mate solver.
#ifndef GPS_DFPN_KAKINOKI_ZERO_TERMINAL_STUDY_H_INCLUDED
#define GPS_DFPN_KAKINOKI_ZERO_TERMINAL_STUDY_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <vector>

#include "../../attacks.h"
#include "interposition_continuation.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class ZeroTerminalStatus { OrdinaryMate, ReturnedPieceMate, RecursiveReturnedPieceMate, NonInterpositionDefense, Unknown, Limit, Stopped, Invalid };

// A sufficient N=0 case only: every legal defense is an interposition that the
// checking piece can capture, and returning that piece still gives ordinary mate.
// Non-interpositions prevent this terminal result; all other cases are unknown.
// Optional recursion remains a restricted study; there is no solver configuration here.
class KakinokiZeroTerminalStudy {
   public:
    ZeroTerminalStatus run(Position& actual, const std::vector<ExactHistoryPosition>& history,
                           std::uint64_t node_limit, std::size_t history_limit,
                           const std::atomic<bool>* stop = nullptr, bool recursive = false) {
        nodes_ = 0;
        if (stop && stop->load(std::memory_order_relaxed)) return ZeroTerminalStatus::Stopped;
        if (!node_limit) return ZeroTerminalStatus::Limit;
        ++nodes_;
        auto checkers = actual.checkers();
        const auto king = actual.square<KING>(actual.side_to_move());
        if (!checkers || king == SQ_NB) return ZeroTerminalStatus::Invalid;
        HistorySearchContext context(0, 0);
        if (context.start(actual, history, ~actual.side_to_move(), history_limit, 0) != HistoryStatus::Ready)
            return ZeroTerminalStatus::Unknown;
        const MoveList<LEGAL_ALL> defenses(actual);
        if (!defenses.size()) return ZeroTerminalStatus::OrdinaryMate;
        if (checkers.more_than_one()) return ZeroTerminalStatus::NonInterpositionDefense;
        const auto between = Attacks::between_exclusive_bb(king, checkers.pop_lsb());
        if (!between) return ZeroTerminalStatus::NonInterpositionDefense;
        // A legal king move or checker capture is meaningful and rules out N=0.
        for (const Move defense : defenses)
            if (!between.test(defense.to_sq())) return ZeroTerminalStatus::NonInterpositionDefense;
        for (const Move defense : defenses) {
            if (stop && stop->load(std::memory_order_relaxed)) return ZeroTerminalStatus::Stopped;
            bool proven = false;
            for (const bool promote : {false, true}) {
                InterpositionContinuation continuation;
                const auto status = continuation.run(actual, history, defense, promote, 0,
                                                     node_limit - nodes_, history_limit, stop, true, recursive);
                nodes_ += continuation.nodes_searched();
                if (status == InterpositionContinuationStatus::VirtualMateWithinBound
                    || status == InterpositionContinuationStatus::RecursiveZeroMate) { proven = true; break; }
                if (status == InterpositionContinuationStatus::Limit) return ZeroTerminalStatus::Limit;
                if (status == InterpositionContinuationStatus::Stopped) return ZeroTerminalStatus::Stopped;
            }
            if (!proven) return ZeroTerminalStatus::Unknown;
        }
        return recursive ? ZeroTerminalStatus::RecursiveReturnedPieceMate : ZeroTerminalStatus::ReturnedPieceMate;
    }
    std::uint64_t nodes_searched() const { return nodes_; }

   private:
    std::uint64_t nodes_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_KAKINOKI_ZERO_TERMINAL_STUDY_H_INCLUDED
