// Experimental, conservative full-width proof reconstruction with retained history.
#ifndef GPS_DFPN_HISTORY_BOUNDED_PROOF_H_INCLUDED
#define GPS_DFPN_HISTORY_BOUNDED_PROOF_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <utility>
#include <vector>

#include "check_moves.h"
#include "exact_repetition_history.h"
#include "proof_line.h"
#include "repetition_history.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 試験用の全幅探索。4回目の一致は勝敗を決めず未確定にする。
// 履歴の切り詰めを検出できないためSolverには接続しない。
class HistoryBoundedProof {
   public:
    ProofLine run(Position& pos, int max_plies, std::uint64_t node_limit,
                  std::size_t history_limit, const std::atomic<bool>* stop = nullptr,
                  const std::vector<ExactHistoryPosition>* replayed_history = nullptr) {
        nodes_ = 0;
        limit_ = node_limit;
        stop_ = stop;
        exact_history_ = replayed_history != nullptr;
        attack_ = pos.side_to_move();
        if (stop_ && stop_->load(std::memory_order_relaxed))
            return {ProofLineStatus::Stopped, {}};
        if (max_plies < 0) return {ProofLineStatus::PlyLimit, {}};
        if (pos.square<KING>(~attack_) == SQ_NB) return {ProofLineStatus::InvalidMove, {}};
        const auto initial = exact_history_
                           ? exactHistory_.start(pos, *replayed_history, history_limit, static_cast<std::size_t>(max_plies))
                           : history_.start(pos, history_limit, static_cast<std::size_t>(max_plies));
        if (initial == HistoryStatus::Fourfold) return {ProofLineStatus::Cycle, {}};
        if (initial != HistoryStatus::Ready) return {ProofLineStatus::HistoryUnsupported, {}};
        return search(pos, max_plies);
    }

    std::uint64_t nodes_searched() const { return nodes_; }

   private:
    ProofLine search(Position& pos, int remaining) {
        if (stop_ && stop_->load(std::memory_order_relaxed)) return {ProofLineStatus::Stopped, {}};
        if (nodes_ >= limit_) return {ProofLineStatus::NodeLimit, {}};
        ++nodes_;
        const bool attacking = pos.side_to_move() == attack_;
        if (!attacking && !pos.checkers()) return {ProofLineStatus::InvalidMove, {}};
        std::vector<Move> moves;
        if (attacking)
            moves = generate_check_moves(pos).moves;
        else
            for (Move move : MoveList<LEGAL_ALL>(pos)) moves.push_back(move);
        if (!attacking && moves.empty()) return {ProofLineStatus::Complete, {}};
        if (remaining == 0) return {ProofLineStatus::MissingProof, {}};
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (pos.remaining_state_capacity() == 0) return {ProofLineStatus::PlyLimit, {}};
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        ProofLine best{ProofLineStatus::MissingProof, {}};
        // 循環候補の勝敗は決めず、残る候補で結論が出せるか調べる。
        bool unresolvedCycle = false;
        for (Move move : moves)
        {
            if (stop_ && stop_->load(std::memory_order_relaxed)) return {ProofLineStatus::Stopped, {}};
            pos.do_move(move);
            const auto historyStatus = exact_history_ ? exactHistory_.enter(pos) : history_.enter(pos);
            if (historyStatus != HistoryStatus::Ready)
            {
                pos.undo_move(move);
                if (historyStatus == HistoryStatus::Fourfold)
                {
                    unresolvedCycle = true;
                    continue;
                }
                return {ProofLineStatus::HistoryUnsupported, {}};
            }
            auto child = search(pos, remaining - 1);
            const bool left = exact_history_ ? exactHistory_.leave() : history_.leave();
            assert(left);
            (void) left;
            pos.undo_move(move);
            if (child.status == ProofLineStatus::Cycle)
            {
                unresolvedCycle = true;
                continue;
            }
            if (child.status != ProofLineStatus::Complete && child.status != ProofLineStatus::MissingProof)
                return child;
            if (child.status == ProofLineStatus::MissingProof)
            {
                // 玉方に残り手数では詰まない応手があれば、他の未確定応手は不要。
                if (!attacking) return child;
                continue;
            }
            child.moves.insert(child.moves.begin(), move);
            if (best.status != ProofLineStatus::Complete
                || (attacking ? child.moves.size() < best.moves.size() : child.moves.size() > best.moves.size()))
                best = std::move(child);
            // 1手より短い詰みはないため、他の未確定候補を待たずに最短と確定できる。
            if (attacking && best.moves.size() == 1) return best;
        }
        return unresolvedCycle ? ProofLine{ProofLineStatus::Cycle, {}} : best;
    }

    RepetitionHistory history_;
    ExactRepetitionHistory exactHistory_;
    bool exact_history_ = false;
    const std::atomic<bool>* stop_ = nullptr;
    Color attack_ = BLACK;
    std::uint64_t limit_ = 0;
    std::uint64_t nodes_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_HISTORY_BOUNDED_PROOF_H_INCLUDED
