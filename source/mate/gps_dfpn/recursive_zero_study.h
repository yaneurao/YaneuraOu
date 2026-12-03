// Experimental sufficient N=0 proof with recursively returned interpositions.
#ifndef GPS_DFPN_RECURSIVE_ZERO_STUDY_H_INCLUDED
#define GPS_DFPN_RECURSIVE_ZERO_STUDY_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <memory>
#include <new>
#include <vector>

#include "../../attacks.h"
#include "paired_virtual_history.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class RecursiveZeroStatus { Mate, Unknown, Limit, Stopped, Invalid };

// Only a sufficient terminal proof: every defender move must be an interposition
// capturable by the original checker. After capture, return that piece and prove
// the resulting virtual terminal recursively. No general shortest-mate claim.
class RecursiveZeroStudy {
   public:
    RecursiveZeroStudy() = default;
    RecursiveZeroStudy(const RecursiveZeroStudy&) = delete;
    RecursiveZeroStudy& operator=(const RecursiveZeroStudy&) = delete;
    RecursiveZeroStatus run(Position& actual, Position& hypothetical,
                            const std::vector<ExactHistoryPosition>& history,
                            Color attacker, PieceType returned, std::uint64_t node_limit,
                            std::size_t history_limit, std::size_t path_limit,
                            const std::atomic<bool>* stop = nullptr) {
        nodes_ = 0;
        limit_ = node_limit;
        attacker_ = attacker;
        stop_ = stop;
        if (stop_ && stop_->load(std::memory_order_relaxed)) return RecursiveZeroStatus::Stopped;
        path_ = &owned_path_;
        const auto status = path_->start(actual, history, hypothetical, attacker, returned, history_limit, path_limit);
        if (status == PairedHistoryStatus::Limit) return RecursiveZeroStatus::Limit;
        if (status == PairedHistoryStatus::ActualFourfold || status == PairedHistoryStatus::VirtualFourfold
            || status == PairedHistoryStatus::BothFourfold) return RecursiveZeroStatus::Unknown;
        if (status != PairedHistoryStatus::Ready) return RecursiveZeroStatus::Invalid;
        return search(actual, hypothetical, false);
    }
    // Borrow an already validated path. The search restores it before return.
    RecursiveZeroStatus run_on_path(Position& actual, Position& hypothetical, PairedVirtualHistory& path,
                                    Color attacker, bool detached, std::uint64_t node_limit,
                                    const std::atomic<bool>* stop = nullptr) {
        nodes_ = 0;
        limit_ = node_limit;
        attacker_ = attacker;
        stop_ = stop;
        path_ = &path;
        if (stop_ && stop_->load(std::memory_order_relaxed)) return RecursiveZeroStatus::Stopped;
        if (!path_->current(actual, hypothetical, attacker, detached)) return RecursiveZeroStatus::Invalid;
        return search(actual, hypothetical, detached);
    }
    std::uint64_t nodes_searched() const { return nodes_; }

   private:
    RecursiveZeroStatus search(Position& actual, Position& hypothetical, bool detached) {
        if (stop_ && stop_->load(std::memory_order_relaxed)) return RecursiveZeroStatus::Stopped;
        if (nodes_ >= limit_) return RecursiveZeroStatus::Limit;
        ++nodes_;
        if (hypothetical.side_to_move() == attacker_) return RecursiveZeroStatus::Invalid;
        const auto king = hypothetical.square<KING>(hypothetical.side_to_move());
        auto checkers = hypothetical.checkers();
        if (king == SQ_NB || !checkers) return RecursiveZeroStatus::Invalid;
        if (!detached && !path_->actual_defenses_covered(actual, hypothetical)) return RecursiveZeroStatus::Unknown;
        const MoveList<LEGAL_ALL> defenses(hypothetical);
        if (!defenses.size()) return RecursiveZeroStatus::Mate;
        if (checkers.more_than_one()) return RecursiveZeroStatus::Unknown;
        const auto checker = checkers.pop_lsb();
        const auto between = Attacks::between_exclusive_bb(king, checker);
        if (!between) return RecursiveZeroStatus::Unknown;
        for (const Move defense : defenses)
            if (!between.test(defense.to_sq())) return RecursiveZeroStatus::Unknown;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if ((!detached && actual.remaining_state_capacity() < 2) || hypothetical.remaining_state_capacity() < 2)
            return RecursiveZeroStatus::Unknown;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        for (const Move defense : defenses) {
            if (stop_ && stop_->load(std::memory_order_relaxed)) return RecursiveZeroStatus::Stopped;
            const bool mapped = !detached && path_->can_follow(actual, hypothetical, defense);
            const bool detach_here = !detached && !mapped && path_->can_detach_defense(actual, hypothetical, defense);
            if (!detached && !mapped && !detach_here) return RecursiveZeroStatus::Unknown;
            if (mapped) actual.do_move(defense);
            hypothetical.do_move(defense);
            const auto entered = enter(actual, hypothetical, mapped);
            RecursiveZeroStatus result = entered;
            if (entered == RecursiveZeroStatus::Mate) {
                result = capture(actual, hypothetical, checker, defense.to_sq(), detached || detach_here);
                if (!leave(actual, hypothetical, mapped)) result = RecursiveZeroStatus::Invalid;
            }
            hypothetical.undo_move(defense);
            if (mapped) actual.undo_move(defense);
            if (result != RecursiveZeroStatus::Mate) return result;
        }
        return RecursiveZeroStatus::Mate;
    }

    RecursiveZeroStatus capture(Position& actual, Position& hypothetical, Square checker, Square target, bool detached) {
        const PieceType piece = raw_type_of(hypothetical.piece_on(target));
        if (piece < PAWN || piece > GOLD) return RecursiveZeroStatus::Unknown;
        const MoveList<LEGAL_ALL> captures(hypothetical);
        for (const Move move : captures) {
            if (move.is_drop() || move.from_sq() != checker || move.to_sq() != target || !hypothetical.gives_check(move))
                continue;
            if (!detached && !path_->can_follow(actual, hypothetical, move)) continue;
            if (!detached) actual.do_move(move);
            hypothetical.do_move(move);
            const auto entered = enter(actual, hypothetical, !detached);
            RecursiveZeroStatus result = entered;
            if (entered == RecursiveZeroStatus::Mate) {
                const auto sfen = virtual_return_sfen(hypothetical, attacker_, piece);
                auto next = std::unique_ptr<Position>(new (std::nothrow) Position());
                result = RecursiveZeroStatus::Unknown;
                if (sfen && next && !next->set(*sfen)) {
                    if (detached) {
                        const auto status = path_->enter_detached_transfer(actual, hypothetical, *next, piece);
                        result = translate(status);
                        if (status == HistoryStatus::Ready) {
                            result = search(actual, *next, true);
                            if (!path_->leave_detached_transfer(actual, hypothetical, *next)) result = RecursiveZeroStatus::Invalid;
                        }
                    } else {
                        const auto status = path_->enter_transfer(actual, hypothetical, *next, piece);
                        result = translate(status);
                        if (status == PairedHistoryStatus::Ready) {
                            result = search(actual, *next, false);
                            if (!path_->leave_transfer(actual, hypothetical, *next)) result = RecursiveZeroStatus::Invalid;
                        }
                    }
                }
                if (!leave(actual, hypothetical, !detached)) result = RecursiveZeroStatus::Invalid;
            }
            hypothetical.undo_move(move);
            if (!detached) actual.undo_move(move);
            if (result == RecursiveZeroStatus::Mate || result == RecursiveZeroStatus::Limit
                || result == RecursiveZeroStatus::Stopped || result == RecursiveZeroStatus::Invalid) return result;
        }
        return RecursiveZeroStatus::Unknown;
    }

    RecursiveZeroStatus enter(const Position& actual, const Position& hypothetical, bool mapped) {
        return mapped ? translate(path_->enter(actual, hypothetical)) : translate(path_->enter_detached(hypothetical));
    }
    bool leave(const Position& actual, const Position& hypothetical, bool mapped) {
        return mapped ? path_->leave(actual, hypothetical) : path_->leave_detached(hypothetical);
    }
    static RecursiveZeroStatus translate(HistoryStatus status) {
        if (status == HistoryStatus::Ready) return RecursiveZeroStatus::Mate; // entered, not a proof
        if (status == HistoryStatus::PathLimit || status == HistoryStatus::HistoryLimit) return RecursiveZeroStatus::Limit;
        return status == HistoryStatus::InvalidHistory ? RecursiveZeroStatus::Invalid : RecursiveZeroStatus::Unknown;
    }
    static RecursiveZeroStatus translate(PairedHistoryStatus status) {
        if (status == PairedHistoryStatus::Ready) return RecursiveZeroStatus::Mate; // entered, not a proof
        if (status == PairedHistoryStatus::Limit) return RecursiveZeroStatus::Limit;
        return status == PairedHistoryStatus::Invalid ? RecursiveZeroStatus::Invalid : RecursiveZeroStatus::Unknown;
    }
    PairedVirtualHistory owned_path_;
    PairedVirtualHistory* path_ = &owned_path_;
    Color attacker_ = BLACK;
    std::uint64_t nodes_ = 0, limit_ = 0;
    const std::atomic<bool>* stop_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_RECURSIVE_ZERO_STUDY_H_INCLUDED
