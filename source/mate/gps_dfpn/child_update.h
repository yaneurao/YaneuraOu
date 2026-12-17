// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::attack and defense.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CHILD_UPDATE_H_INCLUDED
#define GPS_DFPN_CHILD_UPDATE_H_INCLUDED

#include <cstddef>

#include "attack_node.h"
#include "defense_node.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class ChildUpdateStatus { Continue, Final, Loop, Unsupported };

// 証明数が同じでも解決済み候補が増えたなら一度だけ再訪する。
// GCや他ワーカーとの競合で同じ状態が繰り返されても、親ごとに各子一回に制限する。
inline bool retry_after_solved_progress(std::size_t index, std::size_t previous_solved,
                                        const ChildMask& current_solved, ChildMask& retried) {
    if (index >= MAX_MOVES || retried.test(index) || current_solved.count() <= previous_solved) return false;
    retried.set(index);
    return true;
}

// 全幅への移行も進捗である。共有表の競合などで同じ子が繰り返されても一度だけ再訪する。
inline bool retry_after_full_width_progress(std::size_t index, unsigned previous_width,
                                            unsigned current_width, ChildMask& retried) {
    if (index >= MAX_MOVES || retried.test(index) || current_width <= previous_width) return false;
    retried.set(index);
    return true;
}

// 攻方の子探索から戻った結果を反映する。表の保存・ノード数・訪問状態は
// 呼び出し側が管理する。循環は子の手順依存の結果として扱う。
inline ChildUpdateStatus update_attack_child(const Position& pos, AttackNode& node, std::size_t index,
                                              const Record& child_record, const PathRecord* path) {
    if (node.status != AttackNodeStatus::Ready || index >= node.children.size() || index >= MAX_MOVES
        || node.children[index].skipped || node.record.solved.test(index))
        return ChildUpdateStatus::Unsupported;
    auto&& child = node.children[index];
    const bool foul = child_record.proof_disproof.is_pawn_drop_foul(child.move);
    const auto value = result_after_move(child_record.proof_disproof, child.move);
    if (value.is_checkmate_success() && child_record.pieces_type != RecordBase::PiecesType::Proof)
        return ChildUpdateStatus::Unsupported;
    if (value.is_checkmate_fail() && !value.is_loop_detection() && !foul
        && child_record.pieces_type != RecordBase::PiecesType::Disproof)
        return ChildUpdateStatus::Unsupported;

    child.state.record = child_record;
    child.state.working = child_record.working_thread_count();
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
    if (node.status != DefenseNodeStatus::Ready || index >= node.children.size() || index >= MAX_MOVES
        || node.children[index].skipped || node.record.solved.test(index))
        return ChildUpdateStatus::Unsupported;
    const auto value = child_record.proof_disproof;
    if (value.is_checkmate_success() && child_record.pieces_type != RecordBase::PiecesType::Proof)
        return ChildUpdateStatus::Unsupported;
    if (value.is_checkmate_fail() && !value.is_loop_detection()
        && child_record.pieces_type != RecordBase::PiecesType::Disproof)
        return ChildUpdateStatus::Unsupported;
    auto&& child = node.children[index];
    child.state.record = child_record;
    child.state.working = child_record.working_thread_count();
    child.state.path = path;
    if (value.is_loop_detection())
    {
        // 循環は手順に依存するため、表に保存する親の既存の推定値は変えない。
        // 循環自体は呼び出し側が経路へ記録し、戻り値として伝える。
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

// 履歴付き試験では子が保存した記録を、実際の着手を再現して照合する。
// 循環、容量不足、記録なしは親の値を変更せず未対応にする。
// 対象の着手が合法であり、子局面の空きがあることは呼び出し側が保証する。
// 記録の結論はnode.history.remaining手以内の結果に限り、無制限の不詰と解釈しない。
inline ChildUpdateStatus update_history_attack_child(Position& pos, AttackNode& node, std::size_t index,
                                                      HistorySearchContext& history, const Record* returned = nullptr) {
    if (node.status != AttackNodeStatus::Ready || !node.history.matches(pos, history)
        || node.history.remaining < 1 || node.record.dag_moves.count() || node.record.false_branch
        || index >= node.children.size() || index >= MAX_MOVES || node.children[index].skipped || node.children[index].history_blocked
        || node.record.solved.test(index) || node.children[index].state.path)
        return ChildUpdateStatus::Unsupported;
    const Move move = node.children[index].move;
    const auto child = history.probe_child(pos, move, node.history.remaining - 1, pos.piece_on(move.to_sq()));
    // 子の保存後から再照会までにGCされても、直前の探索結果は使用できる。
    // 記録が残っていれば、他ワーカーの確定結果を含む表側を優先する。
    const Record* result_record = child.found ? &child.record : returned;
    if (child.status != HistoryStatus::Ready || !result_record || result_record->proof_disproof.is_loop_detection()
        || result_record->dag_moves.count() || result_record->false_branch)
        return ChildUpdateStatus::Unsupported;
    const auto result = update_attack_child(pos, node, index, *result_record, nullptr);
    node.children[index].state.working = child.working;
    return result;
}

inline ChildUpdateStatus update_history_defense_child(Position& pos, DefenseNode& node, std::size_t index,
                                                       HistorySearchContext& history, const Record* returned = nullptr) {
    if (node.status != DefenseNodeStatus::Ready || !node.history.matches(pos, history)
        || node.history.remaining < 1 || node.record.dag_moves.count() || node.record.false_branch
        || index >= node.children.size() || index >= MAX_MOVES || node.children[index].skipped || node.children[index].history_blocked
        || node.record.solved.test(index) || node.children[index].state.path)
        return ChildUpdateStatus::Unsupported;
    const Move move = node.children[index].move;
    const auto child = history.probe_child(pos, move, node.history.remaining - 1, pos.piece_on(move.to_sq()));
    const Record* result_record = child.found ? &child.record : returned;
    if (child.status != HistoryStatus::Ready || !result_record || result_record->proof_disproof.is_loop_detection()
        || result_record->dag_moves.count() || result_record->false_branch)
        return ChildUpdateStatus::Unsupported;
    const auto result = update_defense_child(pos, node, index, *result_record, nullptr);
    node.children[index].state.working = child.working;
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_CHILD_UPDATE_H_INCLUDED
