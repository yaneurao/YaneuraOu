// Fixed-depth proof search for the experimental GPS df-pn port.
// Based on OpenShogiLib's fixed-depth checkmate search and df-pn proof pieces.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_SHORT_MATE_H_INCLUDED
#define GPS_DFPN_SHORT_MATE_H_INCLUDED

#include <atomic>
#include <cstdint>

#include "node_result.h"
#include "terminal.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class ShortMateStatus { Found, NotFound, NodeLimit, PlyLimit, Stopped, Unsupported };
struct ShortMateResult {
    ShortMateStatus status = ShortMateStatus::NotFound;
    Record record;
    std::uint64_t nodes = 0;
};

// 全合法王手を調べ、1手詰めがあれば局面表に使える証明駒を生成する。
// NotFoundは1手詰めがなかったことだけを表し、一般の不詰ではない。
// ノード数は調べた王手の数。呼び出し前後で局面は同じ状態になる。
inline ShortMateResult find_one_ply_mate(Position& pos, std::uint64_t node_limit,
                                         const std::atomic<bool>* stop = nullptr) {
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
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (pos.remaining_state_capacity() == 0)
    {
        result.status = ShortMateStatus::PlyLimit;
        return result;
    }
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    const auto checks = generate_check_moves(pos);
    if (stop && stop->load(std::memory_order_relaxed))
    {
        result.status = ShortMateStatus::Stopped;
        return result;
    }
    for (Move move : checks.moves)
    {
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
        const Piece captured = pos.piece_on(move.to_sq());
        pos.do_move(move);
        Record child(pos.hand_of(BLACK), pos.hand_of(WHITE));
        const auto escapes = generate_escape_moves(pos);
        const bool mate = set_defense_leaf(pos, escapes, child);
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
            return result;
        }
    }
    if (stop && stop->load(std::memory_order_relaxed))
        result.status = ShortMateStatus::Stopped;
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_SHORT_MATE_H_INCLUDED
