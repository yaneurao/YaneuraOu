// Study-only virtual continuation after an interposition and checker capture.
#ifndef GPS_DFPN_INTERPOSITION_CONTINUATION_H_INCLUDED
#define GPS_DFPN_INTERPOSITION_CONTINUATION_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <new>
#include <vector>

#include "../../attacks.h"
#include "paired_virtual_proof.h"
#include "recursive_zero_study.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class InterpositionContinuationStatus { VirtualMateWithinBound, RecursiveZeroMate, RecursiveTerminalMate, NoVirtualProofWithinBound, Unknown, Limit, Stopped, Invalid };

// The supplied root is the checked defender position with validated actual history.
// Only a legal interposition captured by the original checker is considered.
// Bound is the number of plies *after* that capture. This does not establish a
// baseline or classify the move as futile, and is not connected to a solver.
// The optional recursive N=0 study has a distinct result from ordinary mate.
class InterpositionContinuation {
   public:
    InterpositionContinuationStatus run(Position& actual, const std::vector<ExactHistoryPosition>& history,
                                        Move defense, bool promote_capture, int bound,
                                        std::uint64_t node_limit, std::size_t history_limit,
                                        const std::atomic<bool>* stop = nullptr,
                                        bool examine_virtual_only_defenses = false,
                                        bool examine_recursive_zero = false,
                                        bool examine_recursive_terminal = false) {
        nodes_ = 0;
        detached_branches_ = 0;
        if (stop && stop->load(std::memory_order_relaxed)) return InterpositionContinuationStatus::Stopped;
        if (bound < 0 || (examine_recursive_zero && (bound != 0 || examine_recursive_terminal)))
            return InterpositionContinuationStatus::Invalid;
        if (!node_limit) return InterpositionContinuationStatus::Limit;
        ++nodes_;
        auto checkers = actual.checkers();
        const auto defender = actual.side_to_move();
        const auto king = actual.square<KING>(defender);
        if (!checkers || checkers.more_than_one() || king == SQ_NB || !defense.is_ok()
            || defense.to_sq() < SQ_ZERO || defense.to_sq() >= SQ_NB)
            return InterpositionContinuationStatus::Invalid;
        const auto checker = checkers.pop_lsb();
        if (!Attacks::between_exclusive_bb(king, checker).test(defense.to_sq()))
            return InterpositionContinuationStatus::Invalid;
        const MoveList<LEGAL_ALL> legal_defenses(actual);
        if (std::find(legal_defenses.begin(), legal_defenses.end(), defense) == legal_defenses.end())
            return InterpositionContinuationStatus::Invalid;
        HistorySearchContext context(0, 0);
        if (context.start(actual, history, ~defender, history_limit, 2) != HistoryStatus::Ready)
            return InterpositionContinuationStatus::Unknown;
        // Two actual plies must remain in the retained history as well as the state ring.
        if (history.size() > history_limit || history_limit - history.size() < 1)
            return InterpositionContinuationStatus::Unknown;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (actual.remaining_state_capacity() < 2) return InterpositionContinuationStatus::Unknown;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (nodes_ >= node_limit) return InterpositionContinuationStatus::Limit;
        ++nodes_;
        actual.do_move(defense);
        const auto defense_status = context.enter(actual);
        InterpositionContinuationStatus result = InterpositionContinuationStatus::Unknown;
        if (defense_status == HistoryStatus::Ready) {
            if (stop && stop->load(std::memory_order_relaxed)) result = InterpositionContinuationStatus::Stopped;
            else {
                const auto captured = raw_type_of(actual.piece_on(defense.to_sq()));
                Move capture = Move::none();
                const MoveList<LEGAL_ALL> legal_captures(actual);
                for (const auto move : legal_captures)
                    if (!move.is_drop() && move.from_sq() == checker && move.to_sq() == defense.to_sq()
                        && move.is_promote() == promote_capture && actual.gives_check(move)) {
                        capture = move;
                        break;
                    }
                if (capture == Move::none() || captured < PAWN || captured > GOLD)
                    result = InterpositionContinuationStatus::Invalid;
                else if (nodes_ >= node_limit) result = InterpositionContinuationStatus::Limit;
                else {
                    const ExactHistoryPosition after_defense(actual);
                    ++nodes_;
                    actual.do_move(capture);
                    const auto capture_status = context.enter(actual);
                    if (capture_status == HistoryStatus::Ready) {
                        auto extended = history;
                        // Add the actual positions in chronological order.
                        extended.push_back(after_defense);
                        extended.emplace_back(actual);
                        const auto virtualSfen = virtual_return_sfen(actual, ~defender, captured);
                        auto hypothetical = std::unique_ptr<Position>(new (std::nothrow) Position());
                        if (!hypothetical || !virtualSfen || hypothetical->set(*virtualSfen))
                            result = InterpositionContinuationStatus::Unknown;
                        else if (examine_recursive_zero) {
                            RecursiveZeroStudy proof;
                            const auto status = proof.run(actual, *hypothetical, extended, ~defender, captured,
                                                          node_limit - nodes_, history_limit, 64, stop);
                            nodes_ += proof.nodes_searched();
                            switch (status) {
                            case RecursiveZeroStatus::Mate: result = InterpositionContinuationStatus::RecursiveZeroMate; break;
                            case RecursiveZeroStatus::Limit: result = InterpositionContinuationStatus::Limit; break;
                            case RecursiveZeroStatus::Stopped: result = InterpositionContinuationStatus::Stopped; break;
                            case RecursiveZeroStatus::Invalid: result = InterpositionContinuationStatus::Invalid; break;
                            default: result = InterpositionContinuationStatus::Unknown; break;
                            }
                        } else {
                            PairedVirtualProof proof;
                            const auto status = proof.run(actual, *hypothetical, extended, ~defender, captured,
                                                          bound, node_limit - nodes_, history_limit, stop,
                                                          examine_virtual_only_defenses, examine_recursive_terminal);
                            nodes_ += proof.nodes_searched();
                            detached_branches_ = proof.detached_branches();
                            switch (status) {
                            case PairedProofStatus::Mate:
                                result = examine_recursive_terminal && proof.recursive_terminals()
                                       ? InterpositionContinuationStatus::RecursiveTerminalMate
                                       : InterpositionContinuationStatus::VirtualMateWithinBound;
                                break;
                            case PairedProofStatus::RefutedWithinDepth: result = InterpositionContinuationStatus::NoVirtualProofWithinBound; break;
                            case PairedProofStatus::Limit: result = InterpositionContinuationStatus::Limit; break;
                            case PairedProofStatus::Stopped: result = InterpositionContinuationStatus::Stopped; break;
                            default: result = InterpositionContinuationStatus::Unknown; break;
                            }
                        }
                        if (!context.leave(actual)) result = InterpositionContinuationStatus::Unknown;
                    }
                    actual.undo_move(capture);
                }
            }
            if (!context.leave(actual)) result = InterpositionContinuationStatus::Unknown;
        }
        actual.undo_move(defense);
        return result;
    }
    std::uint64_t nodes_searched() const { return nodes_; }
    std::uint64_t detached_branches() const { return detached_branches_; }

   private:
    std::uint64_t nodes_ = 0, detached_branches_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_INTERPOSITION_CONTINUATION_H_INCLUDED
