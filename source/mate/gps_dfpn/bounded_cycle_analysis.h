// Shared-arena GPS cycle graph construction and solving.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_BOUNDED_CYCLE_ANALYSIS_H_INCLUDED
#define GPS_DFPN_BOUNDED_CYCLE_ANALYSIS_H_INCLUDED

#include <atomic>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "bounded_cycle_graph.h"
#include "bounded_cycle_positions.h"
#include "bounded_cycle_solver.h"
#include "check_moves.h"
#include "escape_moves.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct BoundedCycleAnalysisResult {
    CycleGraphStatus status = CycleGraphStatus::Unknown;
    std::size_t states = 0, edges = 0;
    bool limit_reached = false;
    std::size_t expanded = 0, early_checks = 0;
    bool early_proven = false;
};

// rootの合法性は呼び出し側が保証する。scratchはrootと異なる作業用局面を渡す。
// 局面索引、グラフ、判定用配列はarenaを共有。Position、SFENの一時文字列、
// 指し手生成などの作業領域はarena外。上限到達後は残る手を攻方有利の未展開にする。
// max_expandedが0なら、max_statesとは別の展開数上限を設けない。
inline BoundedCycleAnalysisResult analyze_bounded_cycle_graph(const Position& root, BoundedArena& arena,
                                                               std::size_t max_states, std::size_t max_edges,
                                                               const std::atomic<bool>* stop = nullptr,
                                                               CycleGraphProgress* progress = nullptr,
                                                               std::size_t early_check_initial = 0,
                                                               std::vector<std::string>* witness = nullptr,
                                                               std::size_t max_expanded = 0,
                                                               Position* scratch = nullptr) {
    if (witness) witness->clear();
    if (progress) progress->reset();
    const auto stopped = [&] { return stop && stop->load(std::memory_order_relaxed); };
    if (stopped()) return {CycleGraphStatus::Stopped};
    const auto attack = root.side_to_move();
    const auto defender_king = root.square<KING>(~attack);
    if (!max_states || !max_edges || root.square<KING>(attack) == SQ_NB || defender_king == SQ_NB
        || root.effected_to(attack, defender_king))
        return {CycleGraphStatus::Invalid};
    if (progress)
    {
        progress->arena_capacity.store(arena.capacity(), std::memory_order_relaxed);
        const bool usage = arena.observes_usage(&progress->arena_used);
        const bool peak = arena.observes_peak(&progress->arena_peak);
        if (usage || peak) arena.refresh_usage();
        progress->arena_usage_available.store(usage, std::memory_order_relaxed);
        progress->arena_peak_available.store(peak, std::memory_order_relaxed);
    }
    if (scratch == &root) return {CycleGraphStatus::Invalid};
    std::unique_ptr<Position> owned;
    if (!scratch) owned.reset(new (std::nothrow) Position());
    auto* pos = scratch ? scratch : owned.get();
    if (!pos) return {CycleGraphStatus::Unknown, 0, 0, true};
    BoundedCyclePositions positions(arena, max_states);
    BoundedCycleGraph graph(arena, max_states);
    BoundedCycleAnalysisResult result;
    const auto limit = [&] { result.limit_reached = true; return result; };
    const auto interrupted = [&] { result.status = CycleGraphStatus::Stopped; return result; };
    if (positions.get_or_insert(root.sfen()).status != CyclePositionStatus::Inserted
        || graph.add_node(true) != BoundedGraphStatus::Added) return limit();
    result.states = 1;
    // 証明集合を要求された場合、その抽出用配列も同じ固定領域に置く。
    const auto solve = [&]() -> BoundedCycleResult {
        if (!witness) return solve_cycle_graph_bounded(graph, arena, stop, progress);
        const auto count = graph.size();
        constexpr auto bytes_per_node = sizeof(std::size_t) + 2;
        if (count > std::numeric_limits<std::size_t>::max() / bytes_per_node)
            return {CycleGraphStatus::Unknown, true};
        void* memory = arena.allocate(count * bytes_per_node);
        if (!memory) return {CycleGraphStatus::Unknown, true};
        struct Guard { BoundedArena& arena; void* ptr; ~Guard() { arena.release(ptr); } } guard{arena, memory};
        auto* pending = static_cast<std::size_t*>(memory);
        auto* winning = reinterpret_cast<unsigned char*>(pending + count);
        auto* included = winning + count;
        for (std::size_t i = 0; i < count; ++i)
        {
            ::new (pending + i) std::size_t(0);
            ::new (winning + i) unsigned char(0);
            ::new (included + i) unsigned char(0);
        }
        auto solved = solve_cycle_graph_bounded(graph, arena, stop, progress, winning, count);
        if (solved.status != CycleGraphStatus::NoMate) return solved;
        std::size_t size = 1;
        pending[0] = 0;
        included[0] = 1;
        for (std::size_t next = 0; next < size; ++next)
        {
            if (stopped()) return {CycleGraphStatus::Stopped};
            const auto& node = graph[pending[next]];
            if (!node.expanded || winning[pending[next]]) return {CycleGraphStatus::Invalid};
            bool has_defense = false;
            for (auto child : node.children)
            {
                if (child == UnknownGraphEdge || winning[child])
                {
                    if (node.attacking) return {CycleGraphStatus::Invalid};
                    continue;
                }
                has_defense = true;
                if (!included[child]) { included[child] = 1; pending[size++] = child; }
                if (!node.attacking) break;
            }
            if (!node.attacking && !has_defense) return {CycleGraphStatus::Invalid};
            if (progress) progress->witness.store(next + 1, std::memory_order_relaxed);
        }
        // 出力文字列は呼び出し側が所有し、固定領域の予算には含めない。
        std::vector<std::string> collected;
        collected.reserve(size);
        for (std::size_t i = 0; i < size; ++i)
        {
            if (stopped()) return {CycleGraphStatus::Stopped};
            collected.emplace_back(positions.position(pending[i]));
        }
        if (stopped()) return {CycleGraphStatus::Stopped};
        *witness = std::move(collected);
        return solved;
    };
    bool stop_expansion = false;
    std::size_t next_check = early_check_initial;
    for (std::size_t i = 0; i < graph.size(); ++i)
    {
        if (stopped()) return interrupted();
        if (pos->set(std::string(positions.position(i))).has_value()) return {CycleGraphStatus::Invalid};
        const bool attacking = pos->side_to_move() == attack;
        const auto checks = attacking ? generate_check_moves(*pos) : CheckMoves{};
        const auto escapes = attacking ? EscapeMoves{false, {}} : generate_escape_moves(*pos);
        if (!attacking && !escapes.in_check) return {CycleGraphStatus::Invalid};
        const auto& moves = attacking ? checks.moves : escapes.moves;
        for (Move move : moves)
        {
            if (stopped()) return interrupted();
            if (result.edges >= max_edges)
            {
                result.limit_reached = true;
                graph.mark_frontier(i);
                break;
            }
            pos->do_move(move);
            std::size_t child = UnknownGraphEdge;
            if (attacking || !pos->checkers())
            {
                const auto found = positions.get_or_insert(pos->sfen());
                if (found.status == CyclePositionStatus::Limit)
                {
                    pos->undo_move(move);
                    result.limit_reached = true;
                    graph.mark_frontier(i);
                    break;
                }
                if (found.status == CyclePositionStatus::Invalid) { pos->undo_move(move); return {CycleGraphStatus::Invalid}; }
                child = found.index;
                if (found.status == CyclePositionStatus::Inserted)
                {
                    if (graph.add_node(!attacking) != BoundedGraphStatus::Added)
                    {
                        pos->undo_move(move);
                        result.limit_reached = true;
                        graph.mark_frontier(i);
                        // 局面索引とグラフの数が異なるため、残りは未展開のままとする。
                        stop_expansion = true;
                        break;
                    }
                    ++result.states;
                }
            }
            pos->undo_move(move);
            const auto added = graph.add_edge(i, child);
            if (added == BoundedGraphStatus::Limit) { result.limit_reached = true; break; }
            if (added != BoundedGraphStatus::Added) return {CycleGraphStatus::Invalid};
            ++result.edges;
        }
        if (!graph.finish(i)) return {CycleGraphStatus::Invalid};
        result.expanded = i + 1;
        if (progress) progress->expanded.store(result.expanded, std::memory_order_relaxed);
        if (stop_expansion) break;
        if (max_expanded && result.expanded >= max_expanded && result.expanded < graph.size())
        {
            result.limit_reached = true;
            break; // 発見済みだが未展開の局面は攻方有利に扱う。
        }
        // 未展開局面を攻方有利としても不詰なら、残りを展開する必要はない。
        if (next_check && result.expanded >= next_check && result.expanded < graph.size())
        {
            ++result.early_checks;
            const auto solved = solve();
            if (solved.status == CycleGraphStatus::Stopped || stopped()) return interrupted();
            result.limit_reached |= solved.memory_limit;
            if (solved.status != CycleGraphStatus::Unknown || solved.memory_limit)
            {
                result.status = solved.status;
                result.early_proven = solved.status == CycleGraphStatus::NoMate;
                return result;
            }
            next_check = next_check > std::numeric_limits<std::size_t>::max() / 2
                       ? std::numeric_limits<std::size_t>::max() : next_check * 2;
        }
    }
    const auto solved = solve();
    result.status = solved.status;
    result.limit_reached |= solved.memory_limit;
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_BOUNDED_CYCLE_ANALYSIS_H_INCLUDED
