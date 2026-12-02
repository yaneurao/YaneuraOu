// Experimental sufficient test for one terminal case of Kakinoki's method.
#ifndef GPS_DFPN_HISTORY_FUTILE_TERMINAL_H_INCLUDED
#define GPS_DFPN_HISTORY_FUTILE_TERMINAL_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <vector>

#include "../../movegen.h"
#include "history_search_context.h"

namespace YaneuraOu::Mate::GpsDfpn {

// AllFutile proves only the special case N=0: every legal defense is a drop
// captured by the checking piece with immediate ordinary checkmate. Anything
// else is NotProven, not evidence that an interposition is useful.
enum class FutileTerminalStatus { AllFutile, AlreadyMated, NotProven, HistoryUnsupported, Limit, Stopped };

class HistoryFutileTerminal {
   public:
    FutileTerminalStatus run(Position& pos, const std::vector<ExactHistoryPosition>& history,
                             std::size_t history_limit, std::uint64_t node_limit,
                             const std::atomic<bool>* stop = nullptr) {
        nodes_ = 0;
        if (stop && stop->load(std::memory_order_relaxed)) return FutileTerminalStatus::Stopped;
        if (!node_limit) return FutileTerminalStatus::Limit;
        ++nodes_;
        auto checkers = pos.checkers();
        if (!checkers || checkers.more_than_one() || pos.square<KING>(pos.side_to_move()) == SQ_NB)
            return FutileTerminalStatus::NotProven;
        const Square checker = checkers.pop_lsb();
        HistorySearchContext context(0, 0);
        if (context.start(pos, history, ~pos.side_to_move(), history_limit, 2) != HistoryStatus::Ready)
            return FutileTerminalStatus::HistoryUnsupported;
        const MoveList<LEGAL_ALL> defenses(pos);
        if (defenses.size() == 0) return FutileTerminalStatus::AlreadyMated;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (pos.remaining_state_capacity() < 2) return FutileTerminalStatus::HistoryUnsupported;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        for (const Move defense : defenses) {
            if (stop && stop->load(std::memory_order_relaxed)) return FutileTerminalStatus::Stopped;
            if (!defense.is_drop()) return FutileTerminalStatus::NotProven;
            if (nodes_ >= node_limit) return FutileTerminalStatus::Limit;
            ++nodes_;
            pos.do_move(defense);
            const auto entered = context.enter(pos);
            FutileTerminalStatus status = FutileTerminalStatus::NotProven;
            if (entered != HistoryStatus::Ready) status = FutileTerminalStatus::HistoryUnsupported;
            else {
                const MoveList<LEGAL_ALL> captures(pos);
                for (const Move capture : captures) {
                    if (stop && stop->load(std::memory_order_relaxed)) { status = FutileTerminalStatus::Stopped; break; }
                    if (capture.is_drop() || capture.from_sq() != checker || capture.to_sq() != defense.to_sq()
                        || !pos.gives_check(capture)) continue;
                    if (nodes_ >= node_limit) { status = FutileTerminalStatus::Limit; break; }
                    ++nodes_;
                    pos.do_move(capture);
                    const auto captured = context.enter(pos);
                    if (captured != HistoryStatus::Ready) status = FutileTerminalStatus::HistoryUnsupported;
                    else {
                        if (pos.is_mated()) status = FutileTerminalStatus::AllFutile;
                        if (!context.leave(pos)) status = FutileTerminalStatus::HistoryUnsupported;
                    }
                    pos.undo_move(capture);
                    if (status != FutileTerminalStatus::NotProven) break;
                }
                if (!context.leave(pos)) status = FutileTerminalStatus::HistoryUnsupported;
            }
            pos.undo_move(defense);
            if (status != FutileTerminalStatus::AllFutile) return status;
        }
        return FutileTerminalStatus::AllFutile;
    }
    std::uint64_t nodes_searched() const { return nodes_; }

   private:
    std::uint64_t nodes_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_FUTILE_TERMINAL_H_INCLUDED
