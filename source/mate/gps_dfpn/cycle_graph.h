// Experimental conservative no-mate graph analysis for GPS df-pn.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CYCLE_GRAPH_H_INCLUDED
#define GPS_DFPN_CYCLE_GRAPH_H_INCLUDED

#include <atomic>
#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "bounded_cycle_solver.h"
#include "check_moves.h"
#include "escape_moves.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct CycleGraphResult {
    CycleGraphStatus status = CycleGraphStatus::Unknown;
    std::size_t states = 0, frontier = 0, edges = 0;
    bool edge_limit_reached = false;
    std::size_t expanded = 0, early_checks = 0;
    bool early_proven = false;
    bool work_limit_reached = false;
};

// 探索中に別スレッドから観測できる、各段階の処理済み局面数。
// indexedとpropagatedは直近のグラフ判定についての値。
// 固定領域版の判定ではindexedとpropagatedを更新しない。
struct CycleGraphProgress {
    std::atomic<std::size_t> expanded{0}, indexed{0}, propagated{0}, witness{0};
    void reset() {
        expanded.store(0, std::memory_order_relaxed);
        indexed.store(0, std::memory_order_relaxed);
        propagated.store(0, std::memory_order_relaxed);
        witness.store(0, std::memory_order_relaxed);
    }
};

// 未展開の手・局面を攻方の勝ちとして、有限グラフ上の詰み到達可能性を求める。
// 攻方は一手でも詰ませられれば勝ち、受方は全応手が詰む場合だけ攻方の勝ち。
// 非詰みの無限循環は勝ちに含まれない。根は攻方の局面であること。
inline CycleGraphStatus solve_cycle_graph(const std::vector<CycleGraphNode>& nodes,
                                           const std::atomic<bool>* stop = nullptr,
                                           CycleGraphProgress* progress = nullptr,
                                           std::vector<bool>* winning_output = nullptr) {
    if (winning_output) winning_output->clear();
    if (progress)
    {
        progress->indexed.store(0, std::memory_order_relaxed);
        progress->propagated.store(0, std::memory_order_relaxed);
    }
    if (nodes.empty() || !nodes[0].attacking)
        return CycleGraphStatus::Invalid;
    const auto stopped = [&] { return stop && stop->load(std::memory_order_relaxed); };
    std::vector<std::vector<std::size_t>> parents(nodes.size());
    std::vector<std::size_t> remaining(nodes.size(), 0), pending;
    std::vector<bool> winning(nodes.size(), false);
    const auto mark = [&](std::size_t i) {
        if (!winning[i]) { winning[i] = true; pending.push_back(i); }
    };
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        if (stopped()) return CycleGraphStatus::Stopped;
        const auto& node = nodes[i];
        if (!node.expanded)
        {
            if (!node.children.empty()) return CycleGraphStatus::Invalid;
            mark(i);
            if (progress) progress->indexed.store(i + 1, std::memory_order_relaxed);
            continue;
        }
        remaining[i] = node.children.size();
        for (auto child : node.children)
        {
            if (child == UnknownGraphEdge)
            {
                if (node.attacking) mark(i); else --remaining[i];
            }
            else
            {
                if (child >= nodes.size() || nodes[child].attacking == node.attacking)
                    return CycleGraphStatus::Invalid;
                parents[child].push_back(i);
            }
        }
        if (!node.attacking && remaining[i] == 0) mark(i);
        if (progress) progress->indexed.store(i + 1, std::memory_order_relaxed);
    }
    for (std::size_t next = 0; next < pending.size(); ++next)
    {
        if (stopped()) return CycleGraphStatus::Stopped;
        for (auto parent : parents[pending[next]])
        {
            if (winning[parent]) continue;
            if (nodes[parent].attacking) mark(parent);
            else if (--remaining[parent] == 0) mark(parent);
        }
        if (progress) progress->propagated.store(next + 1, std::memory_order_relaxed);
    }
    const auto status = winning[0] ? CycleGraphStatus::Unknown : CycleGraphStatus::NoMate;
    if (winning_output) *winning_output = std::move(winning);
    return status;
}

// 未展開の指し手は攻方有利に扱う。受方の連続王手の判定は未対応のため、
// 受方が王手を返す手も未展開とする。外部の局面履歴は使用しない。
// 試験用。rootは合法な初期局面であることを呼び出し側が保証する。
// max_statesは局面数、max_edgesは保存する既知の遷移と未展開の印を合わせた
// 目安の上限。到達後も各局面につき一つの未展開の印を追加する場合がある。
// どちらも総メモリのバイト数上限ではない。max_edgesが0なら遷移数を制限しない。
// work_arenaは判定作業領域のみを制限する。証明集合との併用は未対応。
inline CycleGraphResult analyze_cycle_graph(const Position& root, std::size_t max_states,
                                             const std::atomic<bool>* stop = nullptr,
                                             std::size_t max_edges = 0,
                                             CycleGraphProgress* progress = nullptr,
                                             std::size_t early_check_initial = 0,
                                             std::vector<std::string>* witness = nullptr,
                                             BoundedArena* work_arena = nullptr) {
    if (witness) witness->clear();
    if (progress) progress->reset();
    const auto stopped = [&] { return stop && stop->load(std::memory_order_relaxed); };
    if (stopped()) return {CycleGraphStatus::Stopped};
    // 固定領域版はまだ証明集合の出力に対応しない。
    if (witness && work_arena) return {CycleGraphStatus::Invalid};
    const Color attack = root.side_to_move();
    const Square defender_king = root.square<KING>(~attack);
    if (!max_states || root.square<KING>(attack) == SQ_NB || defender_king == SQ_NB
        || root.effected_to(attack, defender_king))
        return {CycleGraphStatus::Invalid};
    auto pos = std::make_unique<Position>();
    const auto identity = [](const std::string& sfen) {
        const auto last = sfen.rfind(' ');
        return last == std::string::npos ? sfen : sfen.substr(0, last);
    };
    std::vector<std::string> positions{root.sfen()};
    std::vector<CycleGraphNode> nodes(1);
    nodes[0].attacking = true;
    std::unordered_map<std::string, std::size_t> indices;
    indices.emplace(identity(positions[0]), 0);
    CycleGraphResult result;
    // 不詰局面から攻方の全王手と受方の反証一手をたどる。
    // 結果は呼び出し側で独立した指し手生成を使って検証できる。
    std::vector<bool> winning;
    const auto make_witness = [&] {
        if (!witness) return CycleGraphStatus::NoMate;
        std::vector<bool> included(nodes.size(), false);
        std::vector<std::size_t> pending{0};
        included[0] = true;
        for (std::size_t next = 0; next < pending.size(); ++next)
        {
            if (stopped()) return CycleGraphStatus::Stopped;
            const auto& node = nodes[pending[next]];
            if (!node.expanded || winning[pending[next]]) return CycleGraphStatus::Invalid;
            bool has_defense = false;
            for (auto child : node.children)
            {
                if (child == UnknownGraphEdge || winning[child])
                {
                    if (node.attacking) return CycleGraphStatus::Invalid;
                    continue;
                }
                has_defense = true;
                if (!included[child]) { included[child] = true; pending.push_back(child); }
                if (!node.attacking) break;
            }
            if (!node.attacking && !has_defense) return CycleGraphStatus::Invalid;
            if (progress) progress->witness.store(next + 1, std::memory_order_relaxed);
        }
        std::vector<std::string> collected;
        collected.reserve(pending.size());
        for (auto index : pending)
        {
            if (stopped()) return CycleGraphStatus::Stopped;
            collected.push_back(positions[index]);
        }
        if (stopped()) return CycleGraphStatus::Stopped;
        *witness = std::move(collected);
        return CycleGraphStatus::NoMate;
    };
    const auto solve = [&] {
        if (!work_arena) return solve_cycle_graph(nodes, stop, progress, witness ? &winning : nullptr);
        const auto bounded = solve_cycle_graph_bounded(nodes, *work_arena, stop);
        result.work_limit_reached |= bounded.memory_limit;
        return bounded.status;
    };
    std::size_t next_check = early_check_initial;
    const auto interrupted = [&] {
        result.status = CycleGraphStatus::Stopped;
        result.states = positions.size();
        return result;
    };
    for (std::size_t i = 0; i < positions.size(); ++i)
    {
        if (stopped()) return interrupted();
        if (pos->set(positions[i]).has_value()) return {CycleGraphStatus::Invalid};
        const bool attacking = pos->side_to_move() == attack;
        const auto checks = attacking ? generate_check_moves(*pos) : CheckMoves{};
        const auto escapes = attacking ? EscapeMoves{false, {}} : generate_escape_moves(*pos);
        if (!attacking && !escapes.in_check) return {CycleGraphStatus::Invalid};
        const auto& moves = attacking ? checks.moves : escapes.moves;
        std::vector<std::size_t> children;
        bool frontier = false;
        for (Move move : moves)
        {
            if (stopped()) return interrupted();
            if (max_edges && (result.edges >= max_edges || children.size() >= max_edges - result.edges))
            {
                children.push_back(UnknownGraphEdge);
                frontier = true;
                result.edge_limit_reached = true;
                break;
            }
            pos->do_move(move);
            if (!attacking && pos->checkers())
            {
                children.push_back(UnknownGraphEdge);
                frontier = true;
                pos->undo_move(move);
                continue;
            }
            auto next_sfen = pos->sfen();
            auto next_key = identity(next_sfen);
            const auto it = indices.find(next_key);
            std::size_t child;
            if (it != indices.end())
                child = it->second;
            else if (positions.size() >= max_states)
            {
                child = UnknownGraphEdge;
                frontier = true;
            }
            else
            {
                child = positions.size();
                indices.emplace(std::move(next_key), child);
                positions.push_back(std::move(next_sfen));
                nodes.push_back({!attacking, false, {}});
            }
            children.push_back(child);
            pos->undo_move(move);
        }
        result.frontier += frontier;
        result.edges += children.size();
        nodes[i].expanded = true;
        nodes[i].children = std::move(children);
        result.expanded = i + 1;
        if (progress) progress->expanded.store(i + 1, std::memory_order_relaxed);
        // 未展開局面を攻方の勝ちと仮定しても不詰なら、残りの展開は不要。
        if (next_check && result.expanded >= next_check && result.expanded < positions.size())
        {
            ++result.early_checks;
            auto status = solve();
            if (status == CycleGraphStatus::Stopped || stopped()) return interrupted();
            if (status != CycleGraphStatus::Unknown || result.work_limit_reached)
            {
                if (status == CycleGraphStatus::NoMate) status = make_witness();
                if (status == CycleGraphStatus::Stopped) return interrupted();
                result.status = status;
                result.states = positions.size();
                result.frontier += positions.size() - result.expanded;
                result.early_proven = status == CycleGraphStatus::NoMate;
                return result;
            }
            next_check = next_check > std::numeric_limits<std::size_t>::max() / 2
                       ? std::numeric_limits<std::size_t>::max() : next_check * 2;
        }
    }
    result.states = positions.size();
    result.status = solve();
    if (result.status == CycleGraphStatus::NoMate) result.status = make_witness();
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_CYCLE_GRAPH_H_INCLUDED
