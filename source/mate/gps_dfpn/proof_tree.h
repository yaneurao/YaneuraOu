// Proof-tree traversal for the experimental GPS df-pn port.
// Based on OpenShogiLib std/osl/checkmate/proofTreeDepthDfpn.cc.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PROOF_TREE_H_INCLUDED
#define GPS_DFPN_PROOF_TREE_H_INCLUDED

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "proof_line.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 攻方は証明に記録された手を使い、受方は全合法応手のうち最長の手順を選ぶ。
// 全応手の証明をたどれない場合はCompleteにしない。OSLのオラクル復元と
// 3手詰め探索は未接続なので、証明済みでも復元できないことがある。
class ProofTreeTraversal {
   public:
    ProofLine run(Position& pos, const RecordTable& records, const Record& root,
                  int max_plies, std::uint64_t node_limit,
                  const std::atomic<bool>* stop = nullptr) {
        if (!root.proof_disproof.is_checkmate_success())
            return {};
        records_ = &records;
        stop_ = stop;
        attack_ = pos.side_to_move();
        max_plies_ = max_plies;
        limit_ = node_limit;
        nodes_ = 0;
        visited_.clear();
        if (max_plies < 0)
            return {ProofLineStatus::PlyLimit, {}};
        return walk(pos, root, 0);
    }

   private:
    struct Visit { HASH_KEY board; Hand black; };

    ProofLine walk(Position& pos, const Record& record, int ply) {
        if (stop_ && stop_->load(std::memory_order_relaxed))
            return {ProofLineStatus::Stopped, {}};
        if (nodes_ >= limit_)
            return {ProofLineStatus::NodeLimit, {}};
        ++nodes_;
        const bool attacking = pos.side_to_move() == attack_;
        if (!attacking)
        {
            if (!pos.checkers())
                return {ProofLineStatus::InvalidMove, {}};
            if (MoveList<LEGAL_ALL>(pos).size() == 0)
                return {ProofLineStatus::Complete, {}};
        }
        if (ply >= max_plies_)
            return {ProofLineStatus::PlyLimit, {}};
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (pos.remaining_state_capacity() == 0)
            return {ProofLineStatus::PlyLimit, {}};
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        const auto board = pos.board_key();
        const Hand black = pos.hand_of(BLACK);
        if (std::any_of(visited_.begin(), visited_.end(), [&](const Visit& v) {
                return v.board == board && v.black == black;
            }))
            return {ProofLineStatus::Cycle, {}};
        visited_.push_back({board, black});

        ProofLine result;
        if (attacking)
            result = attack_line(pos, record, ply);
        else
            result = defense_line(pos, ply);
        visited_.pop_back();
        return result;
    }

    ProofLine attack_line(Position& pos, const Record& record, int ply) {
        Move move = record.proof_disproof.is_checkmate_success() ? record.best_move : Move::none();
        if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move) || !pos.gives_check(move))
        {
            const bool had_move = move.is_ok();
            // 証明や有効な指し手がない場合、全応手を確認した1手詰めを使う。
            move = proof_line_mate_in_one(pos);
            if (!move.is_ok())
                return {had_move ? ProofLineStatus::InvalidMove : ProofLineStatus::MissingProof, {}};
        }
        pos.do_move(move);
        const Record child = records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
        auto line = walk(pos, child, ply + 1);
        pos.undo_move(move);
        if (line.status == ProofLineStatus::Complete)
            line.moves.insert(line.moves.begin(), move);
        return line;
    }

    ProofLine defense_line(Position& pos, int ply) {
        ProofLine longest{ProofLineStatus::Complete, {}};
        for (Move move : MoveList<LEGAL_ALL>(pos))
        {
            pos.do_move(move);
            const Record child = records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
            auto line = walk(pos, child, ply + 1);
            pos.undo_move(move);
            if (line.status != ProofLineStatus::Complete)
                return line;
            line.moves.insert(line.moves.begin(), move);
            if (line.moves.size() > longest.moves.size())
                longest = std::move(line);
        }
        return longest;
    }

    const RecordTable* records_ = nullptr;
    const std::atomic<bool>* stop_ = nullptr;
    Color attack_ = BLACK;
    int max_plies_ = 0;
    std::uint64_t limit_ = 0, nodes_ = 0;
    std::vector<Visit> visited_;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PROOF_TREE_H_INCLUDED
