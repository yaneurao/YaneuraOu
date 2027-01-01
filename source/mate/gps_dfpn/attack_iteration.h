// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::attack main loop.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_ATTACK_ITERATION_H_INCLUDED
#define GPS_DFPN_ATTACK_ITERATION_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "attack_node.h"
#include "child_selection.h"
#include "grouped_contribution.h"
#include "grouped_move.h"
#include "threshold.h"
#include "smooth_sum.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class AttackIterationStatus { Descend, Threshold, NodeLimit, NoCandidate, Blocked, Unsupported };

struct AttackIteration {
    AttackIterationStatus status = AttackIterationStatus::Unsupported;
    bool alternative = false;
    std::size_t next_index; // 本家の next_i と同じく、未選択なら子の総数。
    std::uint32_t minimum = 0;
    std::uint32_t second = 0;
    std::uint64_t disproof_sum = 0;
    int max_child_distance = 0;
    ChildMask dag_moves;
    ProofDisproof threshold;
    bool unpromoted_deferred = false;
    std::size_t study_grouped = 0;
    std::size_t study_long_grouped = 0;
    std::optional<ProofDisproof> child_threshold;
};

// OSLのPROOF_AVERAGE。探索前の未確定・未探索の子だけを対象にする。
inline std::uint32_t attack_frontier_proof_average(const AttackNode& node) {
    if (node.initial_frontier_average)
        return *node.initial_frontier_average;
    std::uint64_t sum = 0, count = 0;
    for (const auto& child : node.children)
        if (!child.skipped && !child.history_blocked && !child.state.record.proof_disproof.is_final()
            && child.state.record.node_count == 0)
        {
            sum += child.state.record.proof_disproof.proof();
            ++count;
        }
    return static_cast<std::uint32_t>(count ? sum / count : 1);
}

// 攻方の1巡を集計する。子局面の再帰探索・表への保存、距離の更新、
// 合流の発見・シミュレーションは行わない。成・不成の順序がOSLと
// 逆の場合はUnsupportedを返す。平均値は呼び出し側で用意する。
// blockedは履歴付き研究経路のみ。印の子も集計に残すが、再帰対象には選ばない。
// 局面表だけを使う探索では、本家と同じく候補の集計は１組で足りる。
// 履歴付き探索の除外手・研究用の合流判定を子ごとに調べずに済むようにする。
template<bool PositionOnly = false, bool FixedOnly = PositionOnly, bool Smooth = false>
inline AttackIteration select_attack_iteration(const Position& pos, const AttackNode& node,
                                                const PathEncoding& path, ProofDisproof threshold,
                                                std::uint32_t proof_average, std::uint64_t nodes,
                                                std::uint64_t node_limit, bool first_iteration,
                                                int parent_distance = 0, const ChildMask* blocked = nullptr,
                                                bool use_working = false, bool defer_unpromoted = false,
                                                const ChildMask* study_visited = nullptr,
                                                const ChildMask* study_dag = nullptr,
                                                bool study_long_checks = false, ChildSearchPolicy policy = {}) {
    // OSL と同じ固定配列に収まる場合、子ごとに拡張領域との参照先を切り替えない。
    // 超過時は先頭から通常の添字で走査し、境界をまたぐ成・不成も同じ順で扱う。
    if constexpr (FixedOnly)
        if (node.children.size() > ChildFixedCapacity)
            return select_attack_iteration<PositionOnly, false, Smooth>(
              pos, node, path, threshold, proof_average, nodes, node_limit, first_iteration,
              parent_distance, blocked, use_working, defer_unpromoted, study_visited, study_dag, study_long_checks, policy);
    AttackIteration out;
    out.next_index = node.children.size();
    out.threshold = threshold;
    // Smoothでは合流の印を集計に使わない。拡張領域の複製も避ける。
    if constexpr (!Smooth)
        out.dag_moves = study_dag ? *study_dag : node.record.dag_moves;
    if (node.status != AttackNodeStatus::Ready || node.children.size() > MAX_MOVES
        || threshold.is_final() || threshold.proof() >= ProofDisproof::PROOF_LIMIT
        || threshold.disproof() >= ProofDisproof::DISPROOF_LIMIT || proof_average == 0
        || path.turn() != pos.side_to_move())
        return out;
    // 通常の履歴付き探索では合流を仮定しない。明示された研究設定だけで訪問記録を使う。
    if constexpr (PositionOnly)
        if (node.history.context || blocked || study_visited || study_dag || study_long_checks)
            return out;
    const bool exactHistory = !PositionOnly && node.history.context != nullptr;
    if ((study_visited == nullptr) != (study_dag == nullptr) || (study_visited && !exactHistory)
        || (study_long_checks && !study_visited)) return out;
    if (blocked && !exactHistory) return out;
    if (exactHistory && (!node.history.matches(pos, *node.history.context) || node.record.dag_moves.count()
                         || node.record.false_branch))
        return out;
    ChildSelection selection(node.record.min_pdp, node.children.size(), policy.worker);
    std::uint32_t freeProof = node.record.min_pdp;
    SmoothDisproof smooth;
    std::size_t freeIndex = node.children.size();
    ChildSelection available(node.record.min_pdp, node.children.size());
    LongCheckContributions long_checks;
    std::uint64_t dag_max = 0;
    // この巡回中は solved が変わらないので、先頭64手は本家と同じビット判定にする。
    // 64手目の印が拡張領域にある場合も low_bits() で取り出せる。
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
        if ((!exactHistory || defer_unpromoted) && i && selection.minimum() < ProofDisproof::PROOF_LIMIT && !child.move.is_drop())
        {
            const Move previous = FixedOnly ? node.children.fixed_child(i - 1).move : node.children.move_at(i - 1);
            // OSL の fromTo() に相当。成りだけを除き、直前の駒打ちは区別する。
            if (((child.move.raw() ^ previous.raw()) & ~MOVE_PROMOTE) == 0)
            {
                if ((!previous.is_promote() || child.move.is_promote())
                    && !(node.allow_duplicate_moves && previous == child.move))
                    return out;
                if (!Smooth && (!exactHistory || study_visited)) {
                    // 本家同様、隣接する成り・不成の印をまとめて立てる。
                    // 64手目と65手目にまたがる組からは拡張領域も使う。
                    if (i < 64)
                        out.dag_moves.merge_bits(std::uint64_t(3) << (i - 1), nullptr);
                    else {
                        out.dag_moves.set(i);
                        out.dag_moves.set(i - 1);
                    }
                }
                // 履歴付き探索では成りの結果を不成に流用せず、未解決で選択可能な
                // 成り手が残る間だけ後回しにする。成り手が解決・循環したら調べる。
                const bool previous_available = !exactHistory
                    || (!node.record.solved.test(i - 1) && !node.children[i - 1].history_blocked
                        && (!blocked || !blocked->test(i - 1))
                        && !node.children[i - 1].state.record.proof_disproof.is_final());
                if (previous_available && threshold.proof() < 100 && threshold.disproof() < 200) {
                    out.unpromoted_deferred = exactHistory;
                    continue;
                }
            }
        }
        const auto* child_path = child.state.path;
        if (!child_path)
            out.max_child_distance = parent_distance + 1;

        ProofDisproof value = child.state.record.proof_disproof;
        const bool fresh = policy.scores && !value.is_final() && child.state.record.node_count == 0;
        int score = fresh ? policy.scores[i] : 0;
        if (fresh && policy.bonuses) score += policy.bonuses[i];
        std::uint32_t proof = value.proof();
        std::uint32_t disproof = value.disproof();
        // 本家と同じく、循環した子は距離・コスト・合流の集計から外す。
        // 確定済みの結果は手順記録に優先する。元の局面表の値は変更しない。
        if (!value.is_final())
        {
            if (child_path && child_path->is_loop_after_move(path, child.move))
            {
                value = ProofDisproof::loop_detection();
                proof = value.proof();
                disproof = 0;
            }
            else
            {
                // 証明数の幅で加算し、桁あふれは各加算の直後に検出する。
                proof += std::max(0, -(fresh && policy.costs ? policy.costs[i] : score) / 2);
                proof += child.state.proof_cost;
                if (proof < value.proof()) return out;
                if (int(i) == policy.preferred && child.state.record.node_count == 0) {
                    proof = 1;
                    score = 64;
                }
                if (use_working && policy.use_worker_cost())
                {
                    proof += child.state.working;
                    if (proof < child.state.working) return out;
                }
                if (child_path)
                    out.max_child_distance = std::max(out.max_child_distance, child_path->distance);
                // Smoothでは合流を個別に分類せず、反証数の寄与を割り引く。
                // 経路上の循環と解決済みの手はここに来ない。
                if constexpr (Smooth) {
                    // 受方と同様、同点の未担当手にはワーカーごとに異なる順位を使う。
                    if (policy.consider_unclaimed_moves() && !child.state.working
                        && (proof < freeProof
                            || (proof == freeProof && freeIndex < node.children.size()
                                && selection.prefer_worker_index(i, freeIndex)
                                // 同一の移動元・移動先なら、直前の成りを優先する。
                                && !(i == freeIndex + 1
                                     && std::uint16_t(node.children.move_at(freeIndex).raw() ^ child.move.raw()) == MOVE_PROMOTE)))) {
                        freeProof = proof;
                        freeIndex = i;
                    }
                    smooth.add(disproof, proof);
                }
                else if (child_path || (study_visited && study_visited->test(i)))
                {
                    // solved と違って同じ巡回中に成り・不成の印が増える。
                    // 本家と同じく、この子までの更新を反映した値で判定する。
                    if (i < 64 ? (out.dag_moves.low_bits() & (std::uint64_t(1) << i)) != 0
                               : out.dag_moves.test(i))
                    {
                        dag_max = std::max<std::uint64_t>(dag_max, disproof);
                        disproof = 0;
                        if (exactHistory) ++out.study_grouped;
                    }
                    else if (!exactHistory || study_long_checks) {
                        if (const auto group = long_check_group(pos, child.move, value, true)) {
                            disproof = long_checks.add(*group, disproof);
                            if (exactHistory) ++out.study_long_grouped;
                        }
                    }
                }
            }
        }
        selection.add(i, proof, disproof,
                      value.disproof(), score);
        if (blocked && !blocked->test(i))
            available.add(i, proof, disproof, value.disproof());
    }
    out.minimum = selection.minimum();
    out.second = blocked ? available.second() : selection.second();
    out.next_index = blocked ? available.next_index() : selection.next_index();
    auto sum = selection.sum() + long_checks.adjustment() + dag_max;
    if constexpr (Smooth)
        sum = smooth.total();
    if (first_iteration && sum >= threshold.disproof() && sum > 100)
    {
        if (sum + 1 >= ProofDisproof::DISPROOF_LIMIT)
            return out;
        out.threshold = ProofDisproof(threshold.proof(), static_cast<std::uint32_t>(sum + 1));
    }
    if constexpr (!Smooth) sum = restrict_sum(sum, out.minimum, RootDisproofThreshold);
    out.disproof_sum = sum;
    if (out.next_index >= node.children.size() && blocked && selection.next_index() < node.children.size())
        out.status = AttackIterationStatus::Blocked;
    else if (out.next_index >= node.children.size())
        out.status = AttackIterationStatus::NoCandidate;
    else if (out.minimum >= out.threshold.proof() || sum >= out.threshold.disproof())
        out.status = AttackIterationStatus::Threshold;
    else if (blocked && available.minimum() >= out.threshold.proof())
        out.status = AttackIterationStatus::Blocked;
    else if (nodes >= node_limit || (blocked ? available.minimum() : out.minimum) >= node_limit - nodes)
        out.status = AttackIterationStatus::NodeLimit;
    else
    {
        // 攻方で最小の手を別のワーカーが読んでいれば、証明数が近い
        // 未担当の王手を補助ワーカーに回す。親に戻す最小値と次点は変えない。
        auto second = out.second;
        if constexpr (Smooth) {
            if (freeIndex < node.children.size() && freeProof <= out.minimum + 2
                && freeProof < out.threshold.proof() && freeProof < node_limit - nodes
                && node.children[out.next_index].state.working) {
                out.alternative = true;
                out.next_index = freeIndex;
                // 選んだ子が直ちに閾値で戻るのを避ける。
                second = std::max(second, freeProof);
            }
        }
        const auto child = node.children[out.next_index];
        const auto& chosen = child.state;
        const auto cost = int(out.next_index) == policy.preferred && chosen.record.node_count == 0
                        ? 0 : chosen.proof_cost;
        const auto d = chosen.record.proof_disproof.disproof();
        const auto margin = policy.margin(second, proof_average);
        if constexpr (Smooth) {
            // 未担当の手に切り替えたときも、集計時と同じ補正後の証明数を使う。
            const auto p = out.next_index == freeIndex ? freeProof : out.minimum;
            out.child_threshold = attack_child_threshold_with(out.threshold, second, margin, cost, sum,
              [&](std::uint32_t limit) { return smooth.bound(limit, d, p); });
        }
        else
            out.child_threshold = attack_child_threshold(out.threshold, second, margin, cost, sum, d);
        out.status = out.child_threshold ? AttackIterationStatus::Descend
                                         : AttackIterationStatus::Unsupported;
    }
    return out;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_ATTACK_ITERATION_H_INCLUDED
