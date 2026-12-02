// Experimental, conservative full-width proof reconstruction with retained history.
#ifndef GPS_DFPN_HISTORY_BOUNDED_PROOF_H_INCLUDED
#define GPS_DFPN_HISTORY_BOUNDED_PROOF_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <vector>

#include "check_moves.h"
#include "proof_line.h"
#include "repetition_history.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 試験用の全幅探索。4回目の一致は勝敗を決めず未確定にする。
// 履歴の切り詰めを検出できないためSolverには接続しない。
class HistoryBoundedProof {
   public:
    ProofLine run(Position& pos, int max_plies, std::uint64_t node_limit,
                  std::size_t history_limit, const std::atomic<bool>* stop = nullptr) {
        nodes_ = 0;
        limit_ = node_limit;
        stop_ = stop;
        attack_ = pos.side_to_move();
        if (stop_ && stop_->load(std::memory_order_relaxed))
            return {ProofLineStatus::Stopped, {}};
        if (max_plies < 0) return {ProofLineStatus::PlyLimit, {}};
        if (pos.square<KING>(~attack_) == SQ_NB) return {ProofLineStatus::InvalidMove, {}};
        const auto initial = history_.start(pos, history_limit, static_cast<std::size_t>(max_plies));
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
        for (Move move : moves)
        {
            if (stop_ && stop_->load(std::memory_order_relaxed)) return {ProofLineStatus::Stopped, {}};
            pos.do_move(move);
            const auto historyStatus = history_.enter(pos);
            if (historyStatus != HistoryStatus::Ready)
            {
                pos.undo_move(move);
                return {historyStatus == HistoryStatus::Fourfold ? ProofLineStatus::Cycle
                                                                  : ProofLineStatus::HistoryUnsupported, {}};
            }
            auto child = search(pos, remaining - 1);
            const bool left = history_.leave();
            assert(left);
            (void) left;
            pos.undo_move(move);
            if (child.status != ProofLineStatus::Complete && child.status != ProofLineStatus::MissingProof)
                return child;
            if (child.status == ProofLineStatus::MissingProof)
            {
                if (!attacking) return child;
                continue;
            }
            child.moves.insert(child.moves.begin(), move);
            if (best.status != ProofLineStatus::Complete
                || (attacking ? child.moves.size() < best.moves.size() : child.moves.size() > best.moves.size()))
                best = std::move(child);
        }
        return best;
    }

    RepetitionHistory history_;
    const std::atomic<bool>* stop_ = nullptr;
    Color attack_ = BLACK;
    std::uint64_t limit_ = 0;
    std::uint64_t nodes_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_HISTORY_BOUNDED_PROOF_H_INCLUDED
