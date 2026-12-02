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
#include "oracle_adjust.h"
#include "path_table.h"
#include "record_table.h"
#include "short_mate.h"
#include "terminal.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class OracleVerifyStatus { Proven, Incomplete, NodeLimit, DepthLimit, Stopped, Unsupported };
struct OracleVerifierConfig {
    bool one_ply_fallback = false;
    const PathTable* ancestor_paths = nullptr;
    NodeProgress progress = {};
    Move source_last_move = Move::none(); // 証明元の根へ進めた手。
};
struct OracleVerifyResult {
    OracleVerifyStatus status = OracleVerifyStatus::Incomplete;
    Record record;
    std::uint64_t nodes = 0;
    std::vector<Move> line{};
};

// 同じ盤面の証明オラクルを攻方の候補手として使い、対象局面の全応手を再検証する。
// 手順が不足・循環した場合はIncompleteであり、不詰や詰みとは断定しない。
// 異なる盤面では両局面を合法手で追跡できる範囲に限る。表への保存・並列探索は未接続。
class OracleProofVerifier {
   public:
    OracleVerifyResult verify(Position& pos, const RecordTable& records, std::uint64_t node_limit,
                              int depth_limit, const std::atomic<bool>* stop = nullptr,
                              OracleVerifierConfig config = {}) {
        return run(pos, nullptr, records, node_limit, depth_limit, stop, config);
    }

    // oracle_posは証明元、posは検証対象。双方の局面は呼び出し前後で変わらない。
    OracleVerifyResult verify_guided(Position& pos, Position& oracle_pos, const RecordTable& records,
                                     std::uint64_t node_limit, int depth_limit,
                                     const std::atomic<bool>* stop = nullptr,
                                     OracleVerifierConfig config = {}) {
        if (&pos == &oracle_pos)
            return {OracleVerifyStatus::Unsupported, Record(pos.hand_of(BLACK), pos.hand_of(WHITE)), 0};
        return run(pos, &oracle_pos, records, node_limit, depth_limit, stop, config);
    }

   private:
    OracleVerifyResult run(Position& pos, Position* oracle_pos, const RecordTable& records,
                           std::uint64_t node_limit, int depth_limit, const std::atomic<bool>* stop,
                           OracleVerifierConfig config) {
        records_ = &records;
        oracle_pos_ = oracle_pos;
        config_ = config;
        attack_ = pos.side_to_move();
        limit_ = node_limit;
        depth_limit_ = depth_limit;
        nodes_ = 0;
        stop_ = stop;
        visited_.clear();
        Record initial(pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (depth_limit < 0 || pos.square<KING>(~attack_) == SQ_NB
            || (config.ancestor_paths && config.ancestor_paths->attack() != attack_)
            || (oracle_pos && (oracle_pos->side_to_move() != attack_
                               || oracle_pos->square<KING>(~attack_) == SQ_NB)))
            return {OracleVerifyStatus::Unsupported, initial, 0};
        auto result = walk(pos, config_.source_last_move, 0);
        return {result.status, result.record, nodes_, std::move(result.line)};
    }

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
        config_.progress.publish(nodes_);
        const HASH_KEY board = pos.board_key();
        const Hand black = pos.hand_of(BLACK);
        if (config_.ancestor_paths && config_.ancestor_paths->may_repeat(board, black))
            return {OracleVerifyStatus::Incomplete, empty};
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
        if (pos.remaining_state_capacity() == 0
            || (oracle_pos_ && oracle_pos_->remaining_state_capacity() == 0))
            return false;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        return true;
    }

    Result attack(Position& pos, Move last_move, int depth) {
        Record result(pos.hand_of(BLACK), pos.hand_of(WHITE));
        const Position& source = oracle_pos_ ? *oracle_pos_ : pos;
        const Record oracle = records_->find_proof_oracle(source.board_key(), source.hand_of(BLACK),
                                                           source.hand_of(WHITE), last_move);
        if (stop_ && stop_->load(std::memory_order_relaxed))
            return {OracleVerifyStatus::Stopped, result};
        const Move source_check = oracle.best_move;
        const Move check = oracle_pos_ ? adjust_oracle_check(pos, source_check) : source_check;
        if (!oracle.proof_disproof.is_checkmate_success() || !well_formed_oracle_move(check)
            || !pos.pseudo_legal(check, true) || !pos.legal(check) || !pos.gives_check(check))
            return try_one_ply(pos, depth);
        if (oracle_pos_)
        {
            const auto source_checks = generate_check_moves(*oracle_pos_);
            if (std::find(source_checks.moves.begin(), source_checks.moves.end(), source_check)
                == source_checks.moves.end())
                return try_one_ply(pos, depth);
        }
        if (!can_move(pos, depth))
            return {OracleVerifyStatus::DepthLimit, result};
        const Piece captured = pos.piece_on(check.to_sq());
        pos.do_move(check);
        if (oracle_pos_)
            oracle_pos_->do_move(source_check);
        auto child = walk(pos, oracle_pos_ ? source_check : check, depth + 1);
        if (oracle_pos_)
            oracle_pos_->undo_move(source_check);
        pos.undo_move(check);
        if (child.status != OracleVerifyStatus::Proven)
            return {child.status, result};
        if (!result_after_move(child.record.proof_disproof, check).is_checkmate_success())
            return {OracleVerifyStatus::Incomplete, result};
        set_checkmate_attack(result, attack_, child.record, check, captured);
        child.line.insert(child.line.begin(), check);
        return {OracleVerifyStatus::Proven, result, std::move(child.line)};
    }

    Result try_one_ply(Position& pos, int depth) {
        Record empty(pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (!config_.one_ply_fallback)
            return {OracleVerifyStatus::Incomplete, empty};
        if (!can_move(pos, depth))
            return {OracleVerifyStatus::DepthLimit, empty};
        const auto proof = find_one_ply_mate(pos, limit_ - nodes_, stop_,
                                             {config_.progress.value, config_.progress.base + nodes_});
        nodes_ += proof.nodes;
        config_.progress.publish(nodes_);
        if (proof.status == ShortMateStatus::Found)
        {
            if (config_.ancestor_paths)
            {
                const Move mate = proof.record.best_move;
                pos.do_move(mate);
                const bool repeats = config_.ancestor_paths->may_repeat(pos.board_key(), pos.hand_of(BLACK));
                pos.undo_move(mate);
                if (repeats)
                    return {OracleVerifyStatus::Incomplete, empty};
            }
            return {OracleVerifyStatus::Proven, proof.record, {proof.record.best_move}};
        }
        if (proof.status == ShortMateStatus::NodeLimit)
            return {OracleVerifyStatus::NodeLimit, empty};
        if (proof.status == ShortMateStatus::PlyLimit)
            return {OracleVerifyStatus::DepthLimit, empty};
        if (proof.status == ShortMateStatus::Stopped)
            return {OracleVerifyStatus::Stopped, empty};
        if (proof.status == ShortMateStatus::Unsupported)
            return {OracleVerifyStatus::Unsupported, empty};
        return {OracleVerifyStatus::Incomplete, empty};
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
            Move source_escape = escape;
            if (oracle_pos_)
            {
                source_escape = Move::none();
                for (Move candidate : MoveList<LEGAL_ALL>(*oracle_pos_))
                    if (candidate.to_sq() == escape.to_sq() && candidate.is_drop() == escape.is_drop()
                        && candidate.moved_after_piece() == escape.moved_after_piece()
                        && (candidate.is_drop() ? candidate.move_dropped_piece() == escape.move_dropped_piece()
                                                : candidate.from_sq() == escape.from_sq()
                                                    && candidate.is_promote() == escape.is_promote()))
                    {
                        source_escape = candidate;
                        break;
                    }
                if (!source_escape.is_ok())
                    return {OracleVerifyStatus::Incomplete, result};
            }
            pos.do_move(escape);
            if (oracle_pos_)
                oracle_pos_->do_move(source_escape);
            auto child = walk(pos, source_escape, depth + 1);
            if (oracle_pos_)
                oracle_pos_->undo_move(source_escape);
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
    Position* oracle_pos_ = nullptr;
    OracleVerifierConfig config_;
    const std::atomic<bool>* stop_ = nullptr;
    Color attack_ = BLACK;
    std::uint64_t limit_ = 0, nodes_ = 0;
    int depth_limit_ = 0;
    std::vector<Visit> visited_;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_ORACLE_VERIFIER_H_INCLUDED
