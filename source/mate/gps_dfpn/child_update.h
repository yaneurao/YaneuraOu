// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::attack and defense.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CHILD_UPDATE_H_INCLUDED
#define GPS_DFPN_CHILD_UPDATE_H_INCLUDED

#include <cstddef>

#include "attack_node.h"
#include "defense_node.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class ChildUpdateStatus { Continue, Final, Loop, Unsupported };

// 攻方の子探索から戻った結果を反映する。表の保存・ノード数・訪問状態は
// 呼び出し側が管理する。循環は子の手順依存の結果として扱う。
inline ChildUpdateStatus update_attack_child(const Position& pos, AttackNode& node, std::size_t index,
                                              const Record& child_record, const PathRecord* path) {
    if (node.status != AttackNodeStatus::Ready || index >= node.children.size() || index >= 64
        || node.children[index].skipped || (node.record.solved & (std::uint64_t(1) << index)))
        return ChildUpdateStatus::Unsupported;
    auto& child = node.children[index];
    const bool foul = child_record.proof_disproof.is_pawn_drop_foul(child.move);
    const auto value = result_after_move(child_record.proof_disproof, child.move);
    if (value.is_checkmate_success() && child_record.pieces_type != RecordBase::PiecesType::Proof)
        return ChildUpdateStatus::Unsupported;
    if (value.is_checkmate_fail() && !value.is_loop_detection() && !foul
        && child_record.pieces_type != RecordBase::PiecesType::Disproof)
        return ChildUpdateStatus::Unsupported;

    child.state.record = child_record;
    child.state.record.proof_disproof = value;
    child.state.path = path;
    child.state.pawn_foul = foul;
    if (foul)
    {
        // 再帰後も打歩詰めを解決済みとして扱い、証明駒を反証駒に混ぜない。
        if (!add_pawn_foul_child_in_attack(node.record, child_record.proof_disproof, child.move, index))
            return ChildUpdateStatus::Unsupported;
    }
    else if (value.is_checkmate_success())
    {
        set_checkmate_attack(node.record, pos.side_to_move(), child_record, child.move,
                             pos.piece_on(child.move.to_sq()));
        node.status = AttackNodeStatus::Final;
        return ChildUpdateStatus::Final;
    }
    else if (value.is_checkmate_fail() && !value.is_loop_detection())
    {
        if (!add_no_checkmate_child_in_attack(node.record, child_record, index))
            return ChildUpdateStatus::Unsupported;
    }
    return ChildUpdateStatus::Continue;
}

// 受方で子が循環した場合は不詰として保存せず、親の手順に伝える。
inline ChildUpdateStatus update_defense_child(const Position& pos, DefenseNode& node, std::size_t index,
                                               const Record& child_record, const PathRecord* path) {
    if (node.status != DefenseNodeStatus::Ready || index >= node.children.size() || index >= 64
        || node.children[index].skipped || (node.record.solved & (std::uint64_t(1) << index)))
        return ChildUpdateStatus::Unsupported;
    const auto value = child_record.proof_disproof;
    if (value.is_checkmate_success() && child_record.pieces_type != RecordBase::PiecesType::Proof)
        return ChildUpdateStatus::Unsupported;
    if (value.is_checkmate_fail() && !value.is_loop_detection()
        && child_record.pieces_type != RecordBase::PiecesType::Disproof)
        return ChildUpdateStatus::Unsupported;
    auto& child = node.children[index];
    child.state.record = child_record;
    child.state.path = path;
    if (value.is_loop_detection())
    {
        node.record.proof_disproof = ProofDisproof::unknown();
        node.status = DefenseNodeStatus::Loop;
        return ChildUpdateStatus::Loop;
    }
    if (value.is_checkmate_fail())
    {
        set_no_checkmate_defense(node.record, ~pos.side_to_move(), child_record, child.move,
                                 pos.piece_on(child.move.to_sq()));
        node.status = DefenseNodeStatus::Final;
        return ChildUpdateStatus::Final;
    }
    if (value.is_checkmate_success() && !add_checkmate_child_in_defense(node.record, child_record, index))
        return ChildUpdateStatus::Unsupported;
    return ChildUpdateStatus::Continue;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_CHILD_UPDATE_H_INCLUDED
