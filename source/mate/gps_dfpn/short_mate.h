// Fixed-depth proof search for the experimental GPS df-pn port.
// Based on OpenShogiLib's fixed-depth checkmate search and df-pn proof pieces.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_SHORT_MATE_H_INCLUDED
#define GPS_DFPN_SHORT_MATE_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <utility>

#include "node_result.h"
#include "path_table.h"
#include "terminal.h"
#if defined(USE_MATE_1PLY)
#include "../mate.h"
#endif // defined(USE_MATE_1PLY)

namespace YaneuraOu::Mate::GpsDfpn {

// 探索を実行するスレッドだけが書き込み、他のスレッドは値だけを読む。
struct NodeProgress {
    std::atomic<std::uint64_t>* value = nullptr;
    std::uint64_t base = 0;
    void publish(std::uint64_t nodes) const {
        if (value)
            value->store(base + nodes, std::memory_order_relaxed);
    }
};

enum class ShortMateStatus { Found, NotFound, NodeLimit, PlyLimit, Stopped, Unsupported };
struct ShortMateResult {
    ShortMateStatus status = ShortMateStatus::NotFound;
    Record record;
    std::uint64_t nodes = 0;
    int proof_plies = 0; // Found時の証明手数の上限。その他は0。
};

// 高速な近接王手の検出だけを試す。見つからなくても1手詰めの不在を意味しない。
// 検出器の呼び出しを1ノードとして数え、見つかった手は全合法応手で検証する。
inline ShortMateResult find_one_ply_mate_quick(Position& pos, std::uint64_t node_limit,
                                               const std::atomic<bool>* stop = nullptr, NodeProgress progress = {}) {
    ShortMateResult result;
    const Color attack = pos.side_to_move();
    result.record = Record(pos.hand_of(BLACK), pos.hand_of(WHITE));
    if (stop && stop->load(std::memory_order_relaxed))
    {
        result.status = ShortMateStatus::Stopped;
        return result;
    }
    if (pos.square<KING>(~attack) == SQ_NB)
    {
        result.status = ShortMateStatus::Unsupported;
        return result;
    }
#if defined(USE_MATE_1PLY)
    if (pos.checkers() || pos.square<KING>(attack) == SQ_NB)
        return result;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (pos.remaining_state_capacity() == 0)
    {
        result.status = ShortMateStatus::PlyLimit;
        return result;
    }
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (!node_limit)
    {
        result.status = ShortMateStatus::NodeLimit;
        return result;
    }
    ++result.nodes;
    progress.publish(result.nodes);
    const Move move = Mate::mate_1ply(pos);
    if (stop && stop->load(std::memory_order_relaxed))
    {
        result.status = ShortMateStatus::Stopped;
        return result;
    }
    if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move) || !pos.gives_check(move))
        return result;
    const Piece captured = pos.piece_on(move.to_sq());
    pos.do_move(move);
    Record child(pos.hand_of(BLACK), pos.hand_of(WHITE));
    const bool mate = set_defense_leaf(pos, generate_escape_moves(pos), child);
    pos.undo_move(move);
    if (stop && stop->load(std::memory_order_relaxed))
    {
        result.status = ShortMateStatus::Stopped;
        return result;
    }
    if (mate && result_after_move(child.proof_disproof, move).is_checkmate_success())
    {
        set_checkmate_attack(result.record, attack, child, move, captured);
        result.status = ShortMateStatus::Found;
        result.proof_plies = 1;
    }
#else
    (void) node_limit;
    (void) progress;
#endif // defined(USE_MATE_1PLY)
    return result;
}

// 全合法王手を調べ、1手詰めがあれば局面表に使える証明駒を生成する。
// NotFoundは1手詰めがなかったことだけを表し、一般の不詰ではない。
// ノード数は調べた王手の数。呼び出し前後で局面は同じ状態になる。
// generated_checksとgenerated_escapesを指定した場合は、生成した王手とその応手を返す。
// 応手は王手と同じ順序。途中で停止した場合や循環を避けた王手には未生成の要素が残る。
inline ShortMateResult find_one_ply_mate(Position& pos, std::uint64_t node_limit,
                                         const std::atomic<bool>* stop = nullptr, NodeProgress progress = {},
                                         const PathTable* ancestor_paths = nullptr,
                                         CheckMoves* generated_checks = nullptr,
                                         std::vector<EscapeMoves>* generated_escapes = nullptr) {
    ShortMateResult result;
    if (generated_checks)
        *generated_checks = {};
    if (generated_escapes)
        generated_escapes->clear();
    const Color attack = pos.side_to_move();
    assert(!ancestor_paths || ancestor_paths->attack() == attack);
    result.record = Record(pos.hand_of(BLACK), pos.hand_of(WHITE));
    if (stop && stop->load(std::memory_order_relaxed))
    {
        result.status = ShortMateStatus::Stopped;
        return result;
    }
    if (pos.square<KING>(~attack) == SQ_NB)
    {
        result.status = ShortMateStatus::Unsupported;
        return result;
    }
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (pos.remaining_state_capacity() == 0)
    {
        result.status = ShortMateStatus::PlyLimit;
        return result;
    }
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    auto checks = generate_check_moves(pos);
    if (generated_checks)
        *generated_checks = std::move(checks);
    const auto& moves = generated_checks ? generated_checks->moves : checks.moves;
    if (generated_escapes)
        generated_escapes->resize(moves.size());
    if (stop && stop->load(std::memory_order_relaxed))
    {
        result.status = ShortMateStatus::Stopped;
        return result;
    }
    for (std::size_t index = 0; index < moves.size(); ++index)
    {
        const Move move = moves[index];
        if (stop && stop->load(std::memory_order_relaxed))
        {
            result.status = ShortMateStatus::Stopped;
            return result;
        }
        if (result.nodes >= node_limit)
        {
            result.status = ShortMateStatus::NodeLimit;
            return result;
        }
        ++result.nodes;
        progress.publish(result.nodes);
        const Piece captured = pos.piece_on(move.to_sq());
        pos.do_move(move);
        if (ancestor_paths && ancestor_paths->may_repeat(pos.board_key(), pos.hand_of(BLACK)))
        {
            pos.undo_move(move);
            continue;
        }
        Record child(pos.hand_of(BLACK), pos.hand_of(WHITE));
        auto escapes = generate_escape_moves(pos);
        const bool mate = set_defense_leaf(pos, escapes, child);
        if (generated_escapes)
            (*generated_escapes)[index] = std::move(escapes);
        pos.undo_move(move);
        if (stop && stop->load(std::memory_order_relaxed))
        {
            result.status = ShortMateStatus::Stopped;
            return result;
        }
        if (mate && result_after_move(child.proof_disproof, move).is_checkmate_success())
        {
            set_checkmate_attack(result.record, attack, child, move, captured);
            result.status = ShortMateStatus::Found;
            result.proof_plies = 1;
            return result;
        }
    }
    if (stop && stop->load(std::memory_order_relaxed))
        result.status = ShortMateStatus::Stopped;
    return result;
}

// 1手詰めを優先し、見つからなければ3手以内の詰みを全合法応手で確認する。
// 王手・応手と、最後の王手をそれぞれ1ノードとして数える。
// NotFoundは3手以内に見つからなかったことだけを表す。
// ancestor_pathsを指定した場合、探索中の祖先または保存された循環と
// 優越関係がある局面を含む候補は保守的に除外する。
inline ShortMateResult find_three_ply_mate(Position& pos, std::uint64_t node_limit,
                                           const std::atomic<bool>* stop = nullptr, NodeProgress progress = {},
                                           const PathTable* ancestor_paths = nullptr) {
    CheckMoves checks;
    std::vector<EscapeMoves> escapes_by_check;
    ShortMateResult result = find_one_ply_mate(pos, node_limit, stop, progress, ancestor_paths, &checks,
                                               &escapes_by_check);
    if (result.status != ShortMateStatus::NotFound)
        return result;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (pos.remaining_state_capacity() < 3)
    {
        result.status = ShortMateStatus::PlyLimit;
        return result;
    }
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    const Color attack = pos.side_to_move();
    assert(!ancestor_paths || ancestor_paths->attack() == attack);
    const auto root_board = pos.board_key();
    const Hand root_black = pos.hand_of(BLACK);
    for (std::size_t check_index = 0; check_index < checks.moves.size(); ++check_index)
    {
        const Move check = checks.moves[check_index];
        if (stop && stop->load(std::memory_order_relaxed))
        {
            result.status = ShortMateStatus::Stopped;
            return result;
        }
        if (result.nodes >= node_limit)
        {
            result.status = ShortMateStatus::NodeLimit;
            return result;
        }
        ++result.nodes;
        progress.publish(result.nodes);
        const Piece captured = pos.piece_on(check.to_sq());
        pos.do_move(check);
        if (ancestor_paths && ancestor_paths->may_repeat(pos.board_key(), pos.hand_of(BLACK)))
        {
            pos.undo_move(check);
            continue;
        }
        const auto& escapes = escapes_by_check[check_index];
        Record defense(pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (escapes.moves.size() > MAX_MOVES)
        {
            pos.undo_move(check);
            result.status = ShortMateStatus::Unsupported;
            return result;
        }
        bool all_mated = !escapes.moves.empty();
        for (std::size_t i = 0; i < escapes.moves.size(); ++i)
        {
            if (stop && stop->load(std::memory_order_relaxed))
            {
                pos.undo_move(check);
                result.status = ShortMateStatus::Stopped;
                return result;
            }
            if (result.nodes >= node_limit)
            {
                pos.undo_move(check);
                result.status = ShortMateStatus::NodeLimit;
                return result;
            }
            ++result.nodes;
            progress.publish(result.nodes);
            const Move escape = escapes.moves[i];
            pos.do_move(escape);
            const Hand black = pos.hand_of(BLACK);
            const bool root_dominates = pos.board_key() == root_board
                                     && (attack == BLACK ? hand_is_equal_or_superior(root_black, black)
                                                         : hand_is_equal_or_superior(black, root_black));
            const bool repeats = ancestor_paths
                              && (root_dominates || ancestor_paths->may_repeat(pos.board_key(), black));
            if (repeats)
            {
                pos.undo_move(escape);
                all_mated = false;
                break;
            }
            const auto child = find_one_ply_mate(pos, node_limit - result.nodes, stop,
                                                 {progress.value, progress.base + result.nodes}, ancestor_paths);
            result.nodes += child.nodes;
            progress.publish(result.nodes);
            pos.undo_move(escape);
            if (child.status == ShortMateStatus::NotFound)
            {
                all_mated = false;
                break;
            }
            if (child.status != ShortMateStatus::Found)
            {
                pos.undo_move(check);
                result.status = child.status;
                return result;
            }
            if (!add_checkmate_child_in_defense(defense, child.record, i))
            {
                pos.undo_move(check);
                result.status = ShortMateStatus::Unsupported;
                return result;
            }
        }
        if (all_mated)
        {
            defense.proof_disproof = ProofDisproof::checkmate();
            set_checkmate_defense(defense, attack, unblockable_check(pos));
        }
        pos.undo_move(check);
        if (stop && stop->load(std::memory_order_relaxed))
        {
            result.status = ShortMateStatus::Stopped;
            return result;
        }
        if (all_mated)
        {
            set_checkmate_attack(result.record, attack, defense, check, captured);
            result.status = ShortMateStatus::Found;
            result.proof_plies = 3;
            return result;
        }
    }
    if (stop && stop->load(std::memory_order_relaxed))
        result.status = ShortMateStatus::Stopped;
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_SHORT_MATE_H_INCLUDED
