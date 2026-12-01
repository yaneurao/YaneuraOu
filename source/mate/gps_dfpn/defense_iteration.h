// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::defense main loop.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_DEFENSE_ITERATION_H_INCLUDED
#define GPS_DFPN_DEFENSE_ITERATION_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>

#include "child_selection.h"
#include "defense_node.h"
#include "grouped_contribution.h"
#include "grouped_move.h"
#include "threshold.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class DefenseIterationStatus { Descend, Threshold, NodeLimit, NoCandidate, Loop, FinalChild, Unsupported };

struct DefenseIteration {
    DefenseIterationStatus status = DefenseIterationStatus::Unsupported;
    std::optional<std::size_t> selected;
    std::uint32_t minimum = 0;
    std::uint32_t second = 0;
    std::uint64_t proof_sum = 0;
    ProofDisproof threshold;
    std::optional<ProofDisproof> child_threshold;
};

// 受方の1巡を集計する。再帰探索・表への保存と距離の更新は呼び出し側が担う。
// false branchの新規判定が必要な場合はUnsupportedを返す。既知のfalse branch
// については元実装どおり合計を最大値に置き換える。
inline DefenseIteration select_defense_iteration(const Position& pos, const DefenseNode& node,
                                                  const PathEncoding& path, int parent_distance,
                                                  ProofDisproof threshold, std::uint32_t disproof_average,
                                                  std::uint64_t nodes, std::uint64_t node_limit,
                                                  bool first_iteration) {
    DefenseIteration out;
    out.threshold = threshold;
    if (node.status != DefenseNodeStatus::Ready || node.children.size() > 64
        || threshold.is_final() || threshold.proof() >= ProofDisproof::PROOF_LIMIT
        || threshold.disproof() >= ProofDisproof::DISPROOF_LIMIT || disproof_average == 0
        || path.turn() != pos.side_to_move())
        return out;
    ChildSelection selection(node.record.min_pdp);
    SacrificeBlockContributions blocks;
    std::uint64_t dag_max = 0, max_proof = 0;
    bool possible_false_branch = !node.record.false_branch;
    for (std::size_t i = 0; i < node.children.size(); ++i)
    {
        const auto& child = node.children[i];
        if (node.record.solved & (std::uint64_t(1) << i))
            continue;
        if (child.skipped)
            return out;
        if (i && selection.minimum() < ProofDisproof::DISPROOF_LIMIT && !child.move.is_drop())
        {
            const Move previous = node.children[i - 1].move;
            if (!previous.is_drop() && child.move.from_sq() == previous.from_sq()
                && child.move.to_sq() == previous.to_sq())
            {
                if (!previous.is_promote() || child.move.is_promote())
                    return out;
                continue;
            }
        }
        const ProofDisproof value = child.state.record.proof_disproof;
        if (value.is_checkmate_fail())
        {
            out.selected = i;
            out.status = value.is_loop_detection() ? DefenseIterationStatus::Loop
                                                   : DefenseIterationStatus::FinalChild;
            return out;
        }
        std::uint32_t proof = value.proof();
        if (child.state.path)
        {
            if (!value.is_final())
            {
                PathEncoding child_path = path;
                child_path.push(child.move);
                if (child.state.path->is_loop(child_path, false))
                {
                    out.status = DefenseIterationStatus::Loop;
                    return out;
                }
                if (child.state.path->distance <= parent_distance
                    && (!node.record.need_full_width || selection.minimum() < ProofDisproof::DISPROOF_LIMIT)
                    && proof >= threshold.proof() && threshold.proof() > 100)
                {
                    possible_false_branch = false;
                    continue;
                }
                if (node.record.dag_moves & (std::uint64_t(1) << i))
                {
                    dag_max = std::max<std::uint64_t>(dag_max, proof);
                    proof = 0;
                }
                else if (is_sacrifice_block(pos, child.move, value, true))
                    proof = blocks.add(proof);
            }
        }
        selection.add(i, value.disproof(), proof, value.proof());
        if (!value.is_final() && (child.state.record.node_count == 0
            || !child.state.record.best_move.is_ok() || child.move.is_drop()
            || type_of(pos.moved_piece(child.move)) != KING || !pos.empty(child.move.to_sq())))
            possible_false_branch = false;
        max_proof = std::max<std::uint64_t>(max_proof, proof);
    }
    out.minimum = selection.minimum();
    out.second = selection.second();
    out.selected = selection.selected();
    if (!out.selected)
    {
        out.status = DefenseIterationStatus::NoCandidate;
        return out;
    }
    if (possible_false_branch)
        return out;
    auto sum = (node.record.false_branch ? max_proof : selection.sum()) + blocks.adjustment() + dag_max;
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
    else if (nodes >= node_limit || sum >= node_limit - nodes)
        out.status = DefenseIterationStatus::NodeLimit;
    else
    {
        const auto& chosen = node.children[*out.selected].state.record;
        out.child_threshold = defense_child_threshold(out.threshold, out.second, disproof_average,
                                                     sum, chosen.proof_disproof.proof());
        out.status = out.child_threshold ? DefenseIterationStatus::Descend
                                         : DefenseIterationStatus::Unsupported;
    }
    return out;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_DEFENSE_ITERATION_H_INCLUDED
