// Conservative proof experiment for paired actual and virtual positions.
#ifndef GPS_DFPN_PAIRED_VIRTUAL_PROOF_H_INCLUDED
#define GPS_DFPN_PAIRED_VIRTUAL_PROOF_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <vector>

#include "../../movegen.h"
#include "paired_virtual_history.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class PairedProofStatus { Mate, RefutedWithinDepth, Unknown, Limit, Stopped, Invalid };

// Tests ordinary mate in the virtual position while mirroring each move in the
// actual position. This is not Kakinoki adjudication: a move without an actual
// counterpart, or a repetition on either path, is inconclusive. It supplies no
// shortest line, and it is not connected to a production solver.
class PairedVirtualProof {
   public:
    PairedProofStatus run(Position& actual, Position& hypothetical,
                          const std::vector<ExactHistoryPosition>& history,
                          Color attacker, PieceType captured, int max_plies,
                          std::uint64_t node_limit, std::size_t history_limit,
                          const std::atomic<bool>* stop = nullptr) {
        nodes_ = 0;
        limit_ = node_limit;
        stop_ = stop;
        attacker_ = attacker;
        if (stop_ && stop_->load(std::memory_order_relaxed)) return PairedProofStatus::Stopped;
        if (max_plies < 0 || (attacker != BLACK && attacker != WHITE)) return PairedProofStatus::Invalid;
        if (actual.square<KING>(~attacker) == SQ_NB || hypothetical.square<KING>(~attacker) == SQ_NB)
            return PairedProofStatus::Invalid;
        const auto status = path_.start(actual, history, hypothetical, attacker, captured,
                                        history_limit, static_cast<std::size_t>(max_plies));
        if (status == PairedHistoryStatus::Limit) return PairedProofStatus::Limit;
        if (status == PairedHistoryStatus::ActualFourfold || status == PairedHistoryStatus::VirtualFourfold
            || status == PairedHistoryStatus::BothFourfold) return PairedProofStatus::Unknown;
        if (status != PairedHistoryStatus::Ready) return PairedProofStatus::Invalid;
        return search(actual, hypothetical, max_plies);
    }
    std::uint64_t nodes_searched() const { return nodes_; }

   private:
    PairedProofStatus search(Position& actual, Position& hypothetical, int remaining) {
        if (stop_ && stop_->load(std::memory_order_relaxed)) return PairedProofStatus::Stopped;
        if (nodes_ >= limit_) return PairedProofStatus::Limit;
        ++nodes_;
        const bool attacking = hypothetical.side_to_move() == attacker_;
        if (!attacking && !hypothetical.checkers()) return PairedProofStatus::Invalid;
        const MoveList<LEGAL_ALL> generated(hypothetical);
        if (!attacking && generated.size() == 0) return PairedProofStatus::Mate;
        if (!remaining) return PairedProofStatus::RefutedWithinDepth;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (!actual.remaining_state_capacity() || !hypothetical.remaining_state_capacity())
            return PairedProofStatus::Unknown;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        bool unresolved = false;
        for (const Move move : generated) {
            if (stop_ && stop_->load(std::memory_order_relaxed)) return PairedProofStatus::Stopped;
            if (attacking && !hypothetical.gives_check(move)) continue;
            if (!path_.can_follow(actual, hypothetical, move)) { unresolved = true; continue; }
            actual.do_move(move);
            hypothetical.do_move(move);
            const auto entered = path_.enter(actual, hypothetical);
            PairedProofStatus result = PairedProofStatus::Unknown;
            if (entered == PairedHistoryStatus::Ready) {
                result = search(actual, hypothetical, remaining - 1);
                if (!path_.leave(actual, hypothetical)) result = PairedProofStatus::Invalid;
            } else if (entered == PairedHistoryStatus::Limit) result = PairedProofStatus::Limit;
            else if (entered == PairedHistoryStatus::Invalid) result = PairedProofStatus::Invalid;
            hypothetical.undo_move(move);
            actual.undo_move(move);
            if (result == PairedProofStatus::Stopped || result == PairedProofStatus::Limit
                || result == PairedProofStatus::Invalid) return result;
            if (result == PairedProofStatus::Unknown) { unresolved = true; continue; }
            if (attacking && result == PairedProofStatus::Mate) return result;
            if (!attacking && result == PairedProofStatus::RefutedWithinDepth) return result;
        }
        if (unresolved) return PairedProofStatus::Unknown;
        return attacking ? PairedProofStatus::RefutedWithinDepth : PairedProofStatus::Mate;
    }

    PairedVirtualHistory path_;
    Color attacker_ = BLACK;
    std::uint64_t nodes_ = 0, limit_ = 0;
    const std::atomic<bool>* stop_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_PAIRED_VIRTUAL_PROOF_H_INCLUDED
