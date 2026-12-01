// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::attack.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_ATTACK_NODE_H_INCLUDED
#define GPS_DFPN_ATTACK_NODE_H_INCLUDED

#include <cassert>
#include <cstddef>
#include <limits>
#include <vector>

#include "attack_child.h"
#include "check_moves.h"
#include "terminal.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class AttackNodeStatus { Ready, Final, Unsupported };

struct AttackNode {
    struct Child {
        Move move;
        AttackChild state;
        bool skipped = false;
    };
    Record record;
    std::vector<Child> children;
    AttackNodeStatus status = AttackNodeStatus::Ready;
};

// 攻方の局面を展開する。探索ループ、記録の保存、訪問ロックは呼び出し側が担う。
// 局面表と手順表は攻方・駒総数を固定し、記録された子の順序を維持すること。
// 現状のsolvedは64bitなので、それを超える場合は探索せずUnsupportedを返す。
inline AttackNode prepare_attack_node(Position& pos, const RecordTable& records,
                                      const PathTable& paths, const PathEncoding& path) {
    assert(path.turn() == pos.side_to_move());
    AttackNode node;
    node.record = records.probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
    if (node.record.proof_disproof.is_final())
    {
        node.status = AttackNodeStatus::Final;
        return node;
    }
    if (pos.square<KING>(~pos.side_to_move()) == SQ_NB)
    {
        node.status = AttackNodeStatus::Unsupported;
        return node;
    }
    const auto checks = generate_check_moves(pos);
    if (checks.moves.empty())
    {
        if (!set_attack_leaf(pos, checks, node.record))
            node.status = AttackNodeStatus::Unsupported;
        else
            node.status = AttackNodeStatus::Final;
        return node;
    }
    if (checks.moves.size() > std::numeric_limits<std::uint64_t>::digits)
    {
        node.status = AttackNodeStatus::Unsupported;
        return node;
    }
    node.children.reserve(checks.moves.size());
    for (std::size_t i = 0; i < checks.moves.size(); ++i)
    {
        const Move move = checks.moves[i];
        if (node.record.solved & (std::uint64_t(1) << i))
        {
            node.children.push_back({move, {}, true});
            continue;
        }
        auto child = probe_attack_child(pos, move, records, paths);
        if (!child)
        {
            node.status = AttackNodeStatus::Unsupported;
            return node;
        }
        if (child->pawn_foul)
        {
            if (!add_pawn_foul_child_in_attack(node.record, ProofDisproof::no_escape(), move, i))
                node.status = AttackNodeStatus::Unsupported;
        }
        else if (child->record.proof_disproof.is_checkmate_fail())
        {
            if (!add_no_checkmate_child_in_attack(node.record, child->record, i))
                node.status = AttackNodeStatus::Unsupported;
        }
        else if (child->record.proof_disproof.is_checkmate_success())
        {
            if (child->record.pieces_type != RecordBase::PiecesType::Proof)
                node.status = AttackNodeStatus::Unsupported;
            else
            {
                set_checkmate_attack(node.record, pos.side_to_move(), child->record, move,
                                     pos.piece_on(move.to_sq()));
                node.status = AttackNodeStatus::Final;
            }
        }
        else if (child->path)
        {
            PathEncoding child_path = path;
            child_path.push(move);
            if (child->path->is_loop(child_path, false))
                child->record.proof_disproof = ProofDisproof::loop_detection();
        }
        node.children.push_back({move, *child, false});
        if (node.status != AttackNodeStatus::Ready)
            return node;
    }
    return node;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_ATTACK_NODE_H_INCLUDED
