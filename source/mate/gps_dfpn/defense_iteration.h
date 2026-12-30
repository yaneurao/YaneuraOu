// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::defense main loop.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_DEFENSE_ITERATION_H_INCLUDED
#define GPS_DFPN_DEFENSE_ITERATION_H_INCLUDED

#include <algorithm>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <optional>

#include "child_selection.h"
#include "defense_node.h"
#include "grouped_contribution.h"
#include "grouped_move.h"
#include "move_validation.h"
#include "predecessor.h"
#include "threshold.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class DefenseIterationStatus { Descend, Threshold, NodeLimit, NoCandidate, Blocked, Loop, FinalChild, Unsupported };

struct DefenseIteration {
    DefenseIterationStatus status = DefenseIterationStatus::Unsupported;
    std::size_t next_index; // 本家の next_i と同じく、未選択なら子の総数。
    std::uint32_t minimum = 0;
    std::uint32_t second = 0;
    std::uint64_t proof_sum = 0;
    int max_child_distance = 0;
    bool false_branch = false;
    ProofDisproof threshold;
    std::optional<ProofDisproof> child_threshold;
};

// 対象の応手とその子のbest_moveの後、全て同一局面に合流するかを調べる。
// 手の適用ができない場合は判定不能。いずれの場合も局面は元に戻す。
template<std::size_t Capacity>
inline std::optional<bool> detect_false_branch(Position& pos, const DefenseNode& node,
                                                const std::bitset<Capacity>& targets) {
    if (node.children.size() > targets.size())
        return std::nullopt;
    std::optional<HASH_KEY> goal_board;
    Hand goal_black = HAND_ZERO;
    for (std::size_t index = 0; index < node.children.size(); ++index)
    {
        if (!targets[index])
            continue;
        const auto& child = node.children[index];
        const Move response = child.move;
        const Move continuation = child.state.record.best_move;
        if (!valid_position_move(pos, response))
            return std::nullopt;
        pos.do_move(response);
        if (!valid_position_move(pos, continuation))
        {
            pos.undo_move(response);
            return std::nullopt;
        }
        // 保存手の合法性検査には応手後の局面が必要。検査後は本家の
        // newHashWithMove と同様に、保存手を指さず合流先のキーを求める。
        const auto goal = successor_key(pos.board_key(), {pos.hand_of(BLACK), pos.hand_of(WHITE)},
                                        pos.side_to_move(), continuation, pos.piece_on(continuation.to_sq()));
        pos.undo_move(response);
        if (!goal) return std::nullopt;
        const auto& board = goal->board;
        const Hand black = goal->stands[BLACK];
        if (!goal_board)
        {
            goal_board = board;
            goal_black = black;
        }
        else if (*goal_board != board || goal_black != black)
            return false;
    }
    return true;
}

// 受方の1巡を集計する。再帰探索・表への保存と距離の更新は呼び出し側が担う。
// false_branchの結果は呼び出し側がnode.recordに反映する。
// blockedは履歴付き研究経路のみ。印の子も集計に残すが、再帰対象には選ばない。
// 攻方と同じく、局面表を使う探索では履歴用の除外手を扱わず、
// 本家の Dfpn::defense と同じ１組の候補だけを集計する。
template<bool PositionOnly = false, bool FixedOnly = PositionOnly>
inline DefenseIteration select_defense_iteration(Position& pos, const DefenseNode& node,
                                                  const PathEncoding& path, int parent_distance,
                                                  ProofDisproof threshold, std::uint32_t disproof_average,
                                                  std::uint64_t nodes, std::uint64_t node_limit,
                                                  bool first_iteration, const ChildMask* blocked = nullptr,
                                                  bool use_working = false, ChildSearchPolicy policy = {}) {
    // 固定容量を超える場合は先頭から拡張領域対応の経路で走査する。
    // 境界をまたぐ成・不成も隣接したまま判定できる。
    if constexpr (FixedOnly)
        if (node.children.size() > ChildFixedCapacity)
            return select_defense_iteration<PositionOnly, false>(
              pos, node, path, parent_distance, threshold, disproof_average, nodes, node_limit,
              first_iteration, blocked, use_working, policy);
    DefenseIteration out;
    out.next_index = node.children.size();
    out.threshold = threshold;
    out.false_branch = node.record.false_branch;
    if (node.status != DefenseNodeStatus::Ready || node.children.size() > MAX_MOVES
        || threshold.is_final() || threshold.proof() >= ProofDisproof::PROOF_LIMIT
        || threshold.disproof() >= ProofDisproof::DISPROOF_LIMIT || disproof_average == 0
        || path.turn() != pos.side_to_move())
        return out;
    // 同じ盤面への合流でも履歴が違い得るため、履歴付き試験では合流補正を使わない。
    // 特に部分幅の全候補が解決済みであっても、全幅の応手が合流する証拠にはならない。
    if constexpr (PositionOnly)
        if (node.history.context || blocked)
            return out;
    const bool exactHistory = !PositionOnly && node.history.context != nullptr;
    if (blocked && !exactHistory) return out;
    if (exactHistory && (!node.history.matches(pos, *node.history.context) || node.record.dag_moves.count()
                         || node.record.false_branch))
        return out;
    std::uint32_t freeDisproof = node.record.min_pdp;
    std::size_t freeIndex = node.children.size();
    ChildSelection selection(node.record.min_pdp, node.children.size(), policy.worker);
    ChildSelection available(node.record.min_pdp, node.children.size());
    SacrificeBlockContributions blocks;
    std::uint64_t dag_max = 0, max_proof = 0;
    bool possible_false_branch = !exactHistory && !node.record.false_branch;
    // 合流候補は巡回ごとの一時的な印。64手を超えても追加確保せず、
    // 未選択時は候補の有無をワード単位で判定する。
    // 固定配列内では候補の印もその容量分だけ用意する。
    std::bitset<FixedOnly ? ChildFixedCapacity : MAX_MOVES> targets;
    Square king_to = SQ_NB;
    const auto solved = node.record.solved.low_bits();
    for (std::size_t i = 0; i < node.children.size(); ++i)
    {
        const auto child = FixedOnly ? node.children.fixed_child(i) : node.children[i];
        if (exactHistory && child.state.path) return out;
        if (child.history_blocked && (!exactHistory || !blocked || !blocked->test(i))) return out;
        if (i < 64 ? (solved & (std::uint64_t(1) << i)) != 0 : node.record.solved.test(i))
            continue;
        if (child.skipped)
            return out;
        if (!exactHistory && i && selection.minimum() < ProofDisproof::DISPROOF_LIMIT && !child.move.is_drop())
        {
            const Move previous = FixedOnly ? node.children.fixed_child(i - 1).move : node.children.move_at(i - 1);
            // OSL の fromTo() に相当。成りだけを除き、直前の駒打ちは区別する。
            if (((child.move.raw() ^ previous.raw()) & ~MOVE_PROMOTE) == 0)
            {
                if (!previous.is_promote() || child.move.is_promote())
                    return out;
                continue;
            }
        }
        const ProofDisproof value = child.state.record.proof_disproof;
        if (value.is_checkmate_fail())
        {
            out.next_index = i;
            out.status = value.is_loop_detection() ? DefenseIterationStatus::Loop
                                                   : DefenseIterationStatus::FinalChild;
            return out;
        }
        const bool fresh = policy.scores && !value.is_final() && child.state.record.node_count == 0;
        const int score = fresh ? policy.scores[i] : 0;
        std::uint32_t proof = value.proof();
        if (child.state.path)
        {
            if (!value.is_final())
            {
                if (child.state.path->is_loop_after_move(path, child.move))
                {
                    out.status = DefenseIterationStatus::Loop;
                    return out;
                }
                out.max_child_distance = std::max(out.max_child_distance, child.state.path->distance);
                if (child.state.path->distance <= parent_distance
                    && (!node.record.need_full_width || selection.minimum() < ProofDisproof::DISPROOF_LIMIT)
                    && proof >= threshold.proof() && threshold.proof() > 100)
                {
                    possible_false_branch = false;
                    continue;
                }
                // 本家と同じく先頭64手はビットで判定し、65手目以降は拡張領域を使う。
                if (i < 64 ? (node.record.dag_moves.low_bits() & (std::uint64_t(1) << i)) != 0
                           : node.record.dag_moves.test(i))
                {
                    dag_max = std::max<std::uint64_t>(dag_max, proof);
                    proof = 0;
                }
                else if (is_sacrifice_block(pos, child.move, value, true))
                    proof = blocks.add(proof);
            }
        }
        else
            out.max_child_distance = parent_distance + 1;
        std::uint64_t disproof = value.disproof();
        disproof += std::max(0, -(fresh && policy.costs ? policy.costs[i] : score) / 2);
        if (!value.is_final() && use_working && policy.use_worker_cost())
            disproof += child.state.working;
        if (disproof > std::numeric_limits<std::uint32_t>::max()) return out;
        // 同点の未担当の応手に切り替える場合も、補助ワーカーごとに順位を変える。
        if (policy.consider_unclaimed_moves() && !value.is_final() && !child.state.working
            && (disproof < freeDisproof
                || (disproof == freeDisproof && freeIndex < node.children.size()
                    && selection.prefer_worker_index(i, freeIndex)))) {
            freeIndex = i;
            freeDisproof = static_cast<std::uint32_t>(disproof);
        }
        // 未展開で担当者のいない応手は、反証数が同じなら守備玉からの
        // 相対位置を含む成功率を比較する。反証数と探索閾値は変えない。
        int tieScore = fresh && policy.costs && !child.state.working ? policy.costs[i] : score;
        if (fresh && policy.bonuses) tieScore += policy.bonuses[i];
        if (fresh && !child.state.working && int(i) == policy.preferred)
            tieScore = 64;
        selection.add(i, static_cast<std::uint32_t>(disproof), proof, value.proof(), tieScore);
        if (blocked && !blocked->test(i))
            available.add(i, static_cast<std::uint32_t>(disproof), proof, value.proof());
        // 合流の可能性が消えた後は、この巡回で targets を参照することはない。
        if (possible_false_branch)
        {
            if (!value.is_final() && (child.state.record.node_count == 0
                || !child.state.record.best_move.is_ok() || child.move.is_drop()
                || type_of(pos.moved_piece(child.move)) != KING || !pos.empty(child.move.to_sq())))
                possible_false_branch = false;
            else
            {
                // 次の攻方の合法手で受方玉は動かない。逃げ先の違いは候補を
                // 集めながら判定し、合流判定のための再走査を省く。
                if (!child.move.is_drop() && type_of(child.move.moved_after_piece()) == KING)
                {
                    possible_false_branch = king_to == SQ_NB || king_to == child.move.to_sq();
                    king_to = child.move.to_sq();
                }
                targets[i] = true;
            }
        }
        max_proof = std::max<std::uint64_t>(max_proof, proof);
    }
    out.minimum = selection.minimum();
    out.second = blocked ? available.second() : selection.second();
    out.next_index = blocked ? available.next_index() : selection.next_index();
    if (out.next_index >= node.children.size())
    {
        // OSLは、解決済みの子を除いた後に合流候補が空でも印を立てる。
        // 部分幅から全幅に移る際、この印を局面記録に引き継ぐ。
        // 履歴付き探索では経路依存のため合流補正を使わない。
        if (possible_false_branch && selection.next_index() >= node.children.size() && targets.none())
            out.false_branch = true;
        out.status = blocked && selection.next_index() < node.children.size()
                   ? DefenseIterationStatus::Blocked : DefenseIterationStatus::NoCandidate;
        return out;
    }
    if (possible_false_branch)
    {
        const auto converges = detect_false_branch(pos, node, targets);
        if (!converges)
            return out;
        out.false_branch = *converges;
    }
    auto sum = (out.false_branch ? max_proof : selection.sum()) + blocks.adjustment() + dag_max;
    if (first_iteration && sum >= threshold.proof() && sum > 100)
    {
        if (sum + 1 >= ProofDisproof::PROOF_LIMIT)
            return out;
        out.threshold = ProofDisproof(static_cast<std::uint32_t>(sum + 1), threshold.disproof());
    }
    sum = restrict_sum(sum, out.minimum, RootProofThreshold);
    out.proof_sum = sum;
    if (out.minimum >= out.threshold.disproof() || sum >= out.threshold.proof())
        out.status = DefenseIterationStatus::Threshold;
    else if (blocked && available.minimum() >= out.threshold.disproof())
        out.status = DefenseIterationStatus::Blocked;
    else if (nodes >= node_limit || sum >= node_limit - nodes)
        out.status = DefenseIterationStatus::NodeLimit;
    else
    {
        // 攻方と同様、僅差の未担当手があるときだけ補助ワーカーの探索先を変える。
        // 親の集計は維持し、子の反証閾値は選んだ応手の反証数を超えるようにする。
        auto second = out.second;
        if (freeIndex < node.children.size() && freeDisproof <= out.minimum + 2
            && freeDisproof < out.threshold.disproof() && node.children[out.next_index].state.working) {
            out.next_index = freeIndex;
            second = std::max(second, freeDisproof);
        }
        const auto& chosen = node.children[out.next_index].state.record;
        out.child_threshold = defense_child_threshold(out.threshold, second, policy.margin(second, disproof_average),
                                                     sum, chosen.proof_disproof.proof());
        out.status = out.child_threshold ? DefenseIterationStatus::Descend
                                         : DefenseIterationStatus::Unsupported;
    }
    return out;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_DEFENSE_ITERATION_H_INCLUDED
