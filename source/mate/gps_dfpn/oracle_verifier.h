// Experimental proof-oracle verification for the GPS df-pn port.
// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, proofOracleAttack/Defense.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_ORACLE_VERIFIER_H_INCLUDED
#define GPS_DFPN_ORACLE_VERIFIER_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <utility>
#include <vector>

#include "node_result.h"
#include "record_table.h"
#include "terminal.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class OracleVerifyStatus { Proven, Incomplete, NodeLimit, DepthLimit, Stopped, Unsupported };
struct OracleVerifyResult {
    OracleVerifyStatus status = OracleVerifyStatus::Incomplete;
    Record record;
    std::uint64_t nodes = 0;
    std::vector<Move> line{};
};

// 同じ盤面の証明オラクルを攻方の候補手として使い、対象局面の全応手を再検証する。
// 手順が不足・循環した場合はIncompleteであり、不詰や詰みとは断定しない。
// 指し手調整、異なる盤面のオラクル追跡、表への保存、並列探索は未接続。
class OracleProofVerifier {
   public:
    OracleVerifyResult verify(Position& pos, const RecordTable& records, std::uint64_t node_limit,
                              int depth_limit, const std::atomic<bool>* stop = nullptr) {
        records_ = &records;
        attack_ = pos.side_to_move();
        limit_ = node_limit;
        depth_limit_ = depth_limit;
        nodes_ = 0;
        stop_ = stop;
        visited_.clear();
        Record initial(pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (depth_limit < 0 || pos.square<KING>(~attack_) == SQ_NB)
            return {OracleVerifyStatus::Unsupported, initial, 0};
        auto result = walk(pos, Move::none(), 0);
        return {result.status, result.record, nodes_, std::move(result.line)};
    }

   private:
    struct Result {
        OracleVerifyStatus status;
        Record record;
        std::vector<Move> line{};
    };
    struct Visit { HASH_KEY board; Hand black; };

    Result walk(Position& pos, Move last_move, int depth) {
        Record empty(pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (stop_ && stop_->load(std::memory_order_relaxed))
            return {OracleVerifyStatus::Stopped, empty};
        if (nodes_ >= limit_)
            return {OracleVerifyStatus::NodeLimit, empty};
        if (depth > depth_limit_)
            return {OracleVerifyStatus::DepthLimit, empty};
        ++nodes_;
        const HASH_KEY board = pos.board_key();
        const Hand black = pos.hand_of(BLACK);
        if (std::any_of(visited_.begin(), visited_.end(), [&](const Visit& v) {
                return v.board == board && v.black == black;
            }))
            return {OracleVerifyStatus::Incomplete, empty};
        visited_.push_back({board, black});
        auto result = pos.side_to_move() == attack_ ? attack(pos, last_move, depth)
                                                    : defense(pos, depth);
        visited_.pop_back();
        return result;
    }

    bool can_move(const Position& pos, int depth) const {
        if (depth >= depth_limit_)
            return false;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (pos.remaining_state_capacity() == 0)
            return false;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        return true;
    }

    Result attack(Position& pos, Move last_move, int depth) {
        Record result(pos.hand_of(BLACK), pos.hand_of(WHITE));
        const Record oracle = records_->find_proof_oracle(pos.board_key(), pos.hand_of(BLACK),
                                                           pos.hand_of(WHITE), last_move);
        if (stop_ && stop_->load(std::memory_order_relaxed))
            return {OracleVerifyStatus::Stopped, result};
        const Move check = oracle.best_move;
        if (!oracle.proof_disproof.is_checkmate_success() || !check.is_ok()
            || !pos.pseudo_legal(check, true) || !pos.legal(check) || !pos.gives_check(check))
            return {OracleVerifyStatus::Incomplete, result};
        if (!can_move(pos, depth))
            return {OracleVerifyStatus::DepthLimit, result};
        const Piece captured = pos.piece_on(check.to_sq());
        pos.do_move(check);
        auto child = walk(pos, check, depth + 1);
        pos.undo_move(check);
        if (child.status != OracleVerifyStatus::Proven)
            return {child.status, result};
        if (!result_after_move(child.record.proof_disproof, check).is_checkmate_success())
            return {OracleVerifyStatus::Incomplete, result};
        set_checkmate_attack(result, attack_, child.record, check, captured);
        child.line.insert(child.line.begin(), check);
        return {OracleVerifyStatus::Proven, result, std::move(child.line)};
    }

    Result defense(Position& pos, int depth) {
        Record result(pos.hand_of(BLACK), pos.hand_of(WHITE));
        const auto escapes = generate_escape_moves(pos);
        if (stop_ && stop_->load(std::memory_order_relaxed))
            return {OracleVerifyStatus::Stopped, result};
        if (!escapes.in_check)
            return {OracleVerifyStatus::Incomplete, result};
        if (escapes.moves.empty())
        {
            if (!set_defense_leaf(pos, escapes, result))
                return {OracleVerifyStatus::Incomplete, result};
            return {OracleVerifyStatus::Proven, result};
        }
        if (escapes.moves.size() > MAX_MOVES)
            return {OracleVerifyStatus::Unsupported, result};
        if (!can_move(pos, depth))
            return {OracleVerifyStatus::DepthLimit, result};
        std::vector<Move> longest;
        for (std::size_t i = 0; i < escapes.moves.size(); ++i)
        {
            const Move escape = escapes.moves[i];
            pos.do_move(escape);
            auto child = walk(pos, escape, depth + 1);
            pos.undo_move(escape);
            if (child.status != OracleVerifyStatus::Proven)
                return {child.status, result};
            if (!add_checkmate_child_in_defense(result, child.record, i))
                return {OracleVerifyStatus::Incomplete, result};
            child.line.insert(child.line.begin(), escape);
            if (child.line.size() > longest.size())
                longest = std::move(child.line);
        }
        result.proof_disproof = ProofDisproof::checkmate();
        set_checkmate_defense(result, attack_, unblockable_check(pos));
        return {OracleVerifyStatus::Proven, result, std::move(longest)};
    }

    const RecordTable* records_ = nullptr;
    const std::atomic<bool>* stop_ = nullptr;
    Color attack_ = BLACK;
    std::uint64_t limit_ = 0, nodes_ = 0;
    int depth_limit_ = 0;
    std::vector<Visit> visited_;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_ORACLE_VERIFIER_H_INCLUDED
