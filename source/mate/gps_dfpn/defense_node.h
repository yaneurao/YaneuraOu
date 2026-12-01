// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::defense.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_DEFENSE_NODE_H_INCLUDED
#define GPS_DFPN_DEFENSE_NODE_H_INCLUDED

#include <cassert>
#include <cstddef>
#include <limits>
#include <vector>

#include "defense_child.h"
#include "escape_moves.h"
#include "node_result.h"
#include "terminal.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class DefenseNodeStatus { Ready, Final, Loop, NotInCheck, Unsupported };

struct DefenseNode {
    struct Child {
        Move move;
        DefenseChild state;
        bool skipped = false;
    };
    Record record;
    std::vector<Child> children;
    DefenseNodeStatus status = DefenseNodeStatus::Ready;
};

// 受方の全合法応手を展開する。表の保存、訪問ロックとLoop時の
// 親手順の記録は呼び出し側が担う。固定深さ探索等はまだ未接続。
// solvedは現在64bitなので、それを超える場合はUnsupportedを返す。
inline DefenseNode prepare_defense_node(Position& pos, const RecordTable& records,
                                        const PathTable& paths, const PathEncoding& path) {
    assert(path.turn() == pos.side_to_move());
    DefenseNode node;
    node.record = records.probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
    if (node.record.proof_disproof.is_final())
    {
        node.status = DefenseNodeStatus::Final;
        return node;
    }
    const auto escapes = generate_escape_moves(pos);
    if (!escapes.in_check)
    {
        node.status = DefenseNodeStatus::NotInCheck;
        return node;
    }
    if (node.record.need_full_width == 0)
        node.record.need_full_width = 1;
    if (escapes.moves.empty())
    {
        node.status = set_defense_leaf(pos, escapes, node.record) ? DefenseNodeStatus::Final
                                                                  : DefenseNodeStatus::Unsupported;
        return node;
    }
    if (escapes.moves.size() > std::numeric_limits<std::uint64_t>::digits)
    {
        node.status = DefenseNodeStatus::Unsupported;
        return node;
    }
    node.children.reserve(escapes.moves.size());
    for (std::size_t i = 0; i < escapes.moves.size(); ++i)
    {
        const Move move = escapes.moves[i];
        if (node.record.solved & (std::uint64_t(1) << i))
        {
            node.children.push_back({move, {}, true});
            continue;
        }
        auto child = probe_defense_child(pos, move, records, paths);
        if (child.record.proof_disproof.is_checkmate_fail())
        {
            if (child.record.proof_disproof.is_loop_detection()
                || child.record.pieces_type != RecordBase::PiecesType::Disproof)
                node.status = DefenseNodeStatus::Unsupported;
            else
            {
                set_no_checkmate_defense(node.record, ~pos.side_to_move(), child.record, move,
                                         pos.piece_on(move.to_sq()));
                node.status = DefenseNodeStatus::Final;
            }
        }
        else if (child.record.proof_disproof.is_checkmate_success())
        {
            if (!add_checkmate_child_in_defense(node.record, child.record, i))
                node.status = DefenseNodeStatus::Unsupported;
        }
        else if (child.path)
        {
            PathEncoding child_path = path;
            child_path.push(move);
            if (child.path->is_loop(child_path, false))
            {
                node.record.proof_disproof = ProofDisproof::unknown();
                node.status = DefenseNodeStatus::Loop;
            }
        }
        node.children.push_back({move, child, false});
        if (node.status != DefenseNodeStatus::Ready)
            return node;
    }
    return node;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_DEFENSE_NODE_H_INCLUDED
