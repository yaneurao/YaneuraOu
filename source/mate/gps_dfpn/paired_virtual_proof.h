// Conservative proof experiment for paired actual and virtual positions.
#ifndef GPS_DFPN_PAIRED_VIRTUAL_PROOF_H_INCLUDED
#define GPS_DFPN_PAIRED_VIRTUAL_PROOF_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <vector>

#include "../../movegen.h"
#include "paired_virtual_history.h"
#include "recursive_zero_study.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class PairedProofStatus { Mate, RefutedWithinDepth, Unknown, Limit, Stopped, Invalid };

// Tests ordinary mate in the virtual position, mirroring moves when possible.
// Optionally, a virtual-only defender move starts a detached virtual branch;
// virtual-only attack moves on a mapped branch and all repetitions remain
// inconclusive. This is not Kakinoki adjudication or a production solver.
class PairedVirtualProof {
   public:
    PairedProofStatus run(Position& actual, Position& hypothetical,
                          const std::vector<ExactHistoryPosition>& history,
                          Color attacker, PieceType captured, int max_plies,
                          std::uint64_t node_limit, std::size_t history_limit,
                          const std::atomic<bool>* stop = nullptr,
                          bool examine_virtual_only_defenses = false,
                          bool examine_recursive_zero = false) {
        nodes_ = 0;
        detached_branches_ = 0;
        examine_virtual_only_defenses_ = examine_virtual_only_defenses;
        examine_recursive_zero_ = examine_recursive_zero;
        recursive_terminals_ = 0;
        limit_ = node_limit;
        stop_ = stop;
        attacker_ = attacker;
        if (stop_ && stop_->load(std::memory_order_relaxed)) return PairedProofStatus::Stopped;
        if (max_plies < 0 || (attacker != BLACK && attacker != WHITE)) return PairedProofStatus::Invalid;
        if (actual.square<KING>(~attacker) == SQ_NB || hypothetical.square<KING>(~attacker) == SQ_NB)
            return PairedProofStatus::Invalid;
        const auto status = path_.start(actual, history, hypothetical, attacker, captured,
                                        history_limit, static_cast<std::size_t>(max_plies)
                                                         + (examine_recursive_zero ? 64 : 0));
        if (status == PairedHistoryStatus::Limit) return PairedProofStatus::Limit;
        if (status == PairedHistoryStatus::ActualFourfold || status == PairedHistoryStatus::VirtualFourfold
            || status == PairedHistoryStatus::BothFourfold) return PairedProofStatus::Unknown;
        if (status != PairedHistoryStatus::Ready) return PairedProofStatus::Invalid;
        return search(actual, hypothetical, max_plies, false);
    }
    std::uint64_t nodes_searched() const { return nodes_; }
    std::uint64_t detached_branches() const { return detached_branches_; }
    std::uint64_t recursive_terminals() const { return recursive_terminals_; }

   private:
    PairedProofStatus search(Position& actual, Position& hypothetical, int remaining, bool detached) {
        if (stop_ && stop_->load(std::memory_order_relaxed)) return PairedProofStatus::Stopped;
        if (nodes_ >= limit_) return PairedProofStatus::Limit;
        ++nodes_;
        const bool attacking = hypothetical.side_to_move() == attacker_;
        if (!attacking && !hypothetical.checkers()) return PairedProofStatus::Invalid;
        if (!attacking && !detached && !path_.actual_defenses_covered(actual, hypothetical))
            return PairedProofStatus::Unknown;
        const MoveList<LEGAL_ALL> generated(hypothetical);
        if (!attacking && generated.size() == 0) return PairedProofStatus::Mate;
        if (!remaining) {
            if (!attacking && examine_recursive_zero_) {
                RecursiveZeroStudy terminal;
                const auto status = terminal.run_on_path(actual, hypothetical, path_, attacker_, detached,
                                                         limit_ - nodes_, stop_);
                nodes_ += terminal.nodes_searched();
                if (status == RecursiveZeroStatus::Mate) { ++recursive_terminals_; return PairedProofStatus::Mate; }
                if (status == RecursiveZeroStatus::Limit) return PairedProofStatus::Limit;
                if (status == RecursiveZeroStatus::Stopped) return PairedProofStatus::Stopped;
                if (status == RecursiveZeroStatus::Invalid) return PairedProofStatus::Invalid;
                return PairedProofStatus::Unknown;
            }
            return PairedProofStatus::RefutedWithinDepth;
        }
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if ((!detached && !actual.remaining_state_capacity()) || !hypothetical.remaining_state_capacity())
            return PairedProofStatus::Unknown;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        bool unresolved = false;
        for (const Move move : generated) {
            if (stop_ && stop_->load(std::memory_order_relaxed)) return PairedProofStatus::Stopped;
            if (attacking && !hypothetical.gives_check(move)) continue;
            const bool mapped = !detached && path_.can_follow(actual, hypothetical, move);
            const bool detach_here = !detached && !mapped && !attacking && examine_virtual_only_defenses_
                                  && path_.can_detach_defense(actual, hypothetical, move);
            if (!detached && !mapped && !detach_here) { unresolved = true; continue; }
            if (mapped) actual.do_move(move);
            hypothetical.do_move(move);
            PairedProofStatus result = PairedProofStatus::Unknown;
            if (mapped) {
                const auto entered = path_.enter(actual, hypothetical);
                if (entered == PairedHistoryStatus::Ready) {
                    result = search(actual, hypothetical, remaining - 1, false);
                    if (!path_.leave(actual, hypothetical)) result = PairedProofStatus::Invalid;
                } else if (entered == PairedHistoryStatus::Limit) result = PairedProofStatus::Limit;
                else if (entered == PairedHistoryStatus::Invalid) result = PairedProofStatus::Invalid;
            } else {
                const auto entered = path_.enter_detached(hypothetical);
                if (entered == HistoryStatus::Ready) {
                    if (detach_here) ++detached_branches_;
                    result = search(actual, hypothetical, remaining - 1, true);
                    if (!path_.leave_detached(hypothetical)) result = PairedProofStatus::Invalid;
                } else if (entered == HistoryStatus::PathLimit || entered == HistoryStatus::HistoryLimit)
                    result = PairedProofStatus::Limit;
                else if (entered == HistoryStatus::InvalidHistory) result = PairedProofStatus::Invalid;
            }
            hypothetical.undo_move(move);
            if (mapped) actual.undo_move(move);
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
    std::uint64_t nodes_ = 0, limit_ = 0, detached_branches_ = 0;
    std::uint64_t recursive_terminals_ = 0;
    bool examine_virtual_only_defenses_ = false;
    bool examine_recursive_zero_ = false;
    const std::atomic<bool>* stop_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_PAIRED_VIRTUAL_PROOF_H_INCLUDED
