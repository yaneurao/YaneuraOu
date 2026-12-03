// Study of ordinary immediate mate after capturing each interposition.
#ifndef GPS_DFPN_HISTORY_IMMEDIATE_CAPTURE_STUDY_H_INCLUDED
#define GPS_DFPN_HISTORY_IMMEDIATE_CAPTURE_STUDY_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <vector>

#include "../../movegen.h"
#include "history_search_context.h"

namespace YaneuraOu::Mate::GpsDfpn {

// AllCapturedMate means every legal defense is a drop captured by the checking
// piece with immediate ordinary checkmate. It does NOT prove futility: returning
// the captured piece may create another defense. Anything else is NotProven.
enum class ImmediateCaptureStatus { AllCapturedMate, AlreadyMated, NotProven, HistoryUnsupported, Limit, Stopped };

class HistoryImmediateCaptureStudy {
   public:
    ImmediateCaptureStatus run(Position& pos, const std::vector<ExactHistoryPosition>& history,
                             std::size_t history_limit, std::uint64_t node_limit,
                             const std::atomic<bool>* stop = nullptr) {
        nodes_ = 0;
        if (stop && stop->load(std::memory_order_relaxed)) return ImmediateCaptureStatus::Stopped;
        if (!node_limit) return ImmediateCaptureStatus::Limit;
        ++nodes_;
        auto checkers = pos.checkers();
        if (!checkers || checkers.more_than_one() || pos.square<KING>(pos.side_to_move()) == SQ_NB)
            return ImmediateCaptureStatus::NotProven;
        const Square checker = checkers.pop_lsb();
        HistorySearchContext context(0, 0);
        if (context.start(pos, history, ~pos.side_to_move(), history_limit, 2) != HistoryStatus::Ready)
            return ImmediateCaptureStatus::HistoryUnsupported;
        const MoveList<LEGAL_ALL> defenses(pos);
        if (defenses.size() == 0) return ImmediateCaptureStatus::AlreadyMated;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (pos.remaining_state_capacity() < 2) return ImmediateCaptureStatus::HistoryUnsupported;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        for (const Move defense : defenses) {
            if (stop && stop->load(std::memory_order_relaxed)) return ImmediateCaptureStatus::Stopped;
            if (!defense.is_drop()) return ImmediateCaptureStatus::NotProven;
            if (nodes_ >= node_limit) return ImmediateCaptureStatus::Limit;
            ++nodes_;
            pos.do_move(defense);
            const auto entered = context.enter(pos);
            ImmediateCaptureStatus status = ImmediateCaptureStatus::NotProven;
            if (entered != HistoryStatus::Ready) status = ImmediateCaptureStatus::HistoryUnsupported;
            else {
                const MoveList<LEGAL_ALL> captures(pos);
                for (const Move capture : captures) {
                    if (stop && stop->load(std::memory_order_relaxed)) { status = ImmediateCaptureStatus::Stopped; break; }
                    if (capture.is_drop() || capture.from_sq() != checker || capture.to_sq() != defense.to_sq()
                        || !pos.gives_check(capture)) continue;
                    if (nodes_ >= node_limit) { status = ImmediateCaptureStatus::Limit; break; }
                    ++nodes_;
                    pos.do_move(capture);
                    const auto captured = context.enter(pos);
                    if (captured != HistoryStatus::Ready) status = ImmediateCaptureStatus::HistoryUnsupported;
                    else {
                        if (pos.is_mated()) status = ImmediateCaptureStatus::AllCapturedMate;
                        if (!context.leave(pos)) status = ImmediateCaptureStatus::HistoryUnsupported;
                    }
                    pos.undo_move(capture);
                    if (status != ImmediateCaptureStatus::NotProven) break;
                }
                if (!context.leave(pos)) status = ImmediateCaptureStatus::HistoryUnsupported;
            }
            pos.undo_move(defense);
            if (status != ImmediateCaptureStatus::AllCapturedMate) return status;
        }
        return ImmediateCaptureStatus::AllCapturedMate;
    }
    std::uint64_t nodes_searched() const { return nodes_; }

   private:
    std::uint64_t nodes_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_IMMEDIATE_CAPTURE_STUDY_H_INCLUDED
