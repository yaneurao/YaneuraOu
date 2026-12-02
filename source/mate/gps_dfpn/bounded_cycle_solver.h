// Experimental bounded work area for conservative GPS cycle graph solving.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_BOUNDED_CYCLE_SOLVER_H_INCLUDED
#define GPS_DFPN_BOUNDED_CYCLE_SOLVER_H_INCLUDED

#include <atomic>
#include <cstddef>
#include <limits>
#include <new>
#include <vector>

#include "bounded_arena.h"
#include "cycle_graph_types.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct BoundedCycleResult {
    CycleGraphStatus status = CycleGraphStatus::Unknown;
    bool memory_limit = false;
};

// 判定の作業領域だけをarena内に確保する試作。入力グラフの領域は含まない。
// 容量不足なら確定結果を返さず、作業領域を解放してmemory_limitを立てる。
template<typename Graph>
inline BoundedCycleResult solve_cycle_graph_bounded(const Graph& nodes,
                                                     BoundedArena& arena,
                                                     const std::atomic<bool>* stop = nullptr,
                                                     CycleGraphProgress* progress = nullptr,
                                                     unsigned char* winning_output = nullptr,
                                                     std::size_t winning_capacity = 0) {
    if (progress)
    {
        progress->indexed.store(0, std::memory_order_relaxed);
        progress->propagated.store(0, std::memory_order_relaxed);
    }
    const auto stopped = [&] { return stop && stop->load(std::memory_order_relaxed); };
    if (stopped()) return {CycleGraphStatus::Stopped};
    if (nodes.size() == 0 || !nodes[0].attacking || (winning_output && winning_capacity < nodes.size()))
        return {CycleGraphStatus::Invalid};
    struct Work { std::size_t head, remaining; bool winning; };
    struct Parent { std::size_t index, next; };
    std::size_t edge_count = 0;
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        const auto& node = nodes[i];
        if (stopped()) return {CycleGraphStatus::Stopped};
        if (!node.expanded && node.children.size() != 0) return {CycleGraphStatus::Invalid};
        for (auto child : node.children)
        {
            if (child == UnknownGraphEdge) continue;
            if (child >= nodes.size() || nodes[child].attacking == node.attacking)
                return {CycleGraphStatus::Invalid};
            if (edge_count == std::numeric_limits<std::size_t>::max()) return {CycleGraphStatus::Unknown, true};
            ++edge_count;
        }
    }
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    constexpr std::size_t node_bytes = sizeof(Work) + sizeof(std::size_t);
    static_assert(sizeof(Work) % alignof(std::size_t) == 0);
    static_assert(alignof(Parent) <= alignof(std::size_t));
    if (nodes.size() > max / node_bytes) return {CycleGraphStatus::Unknown, true};
    const auto base_bytes = nodes.size() * node_bytes;
    if (edge_count > (max - base_bytes) / sizeof(Parent)) return {CycleGraphStatus::Unknown, true};
    void* memory = arena.allocate(base_bytes + edge_count * sizeof(Parent));
    if (!memory) return {CycleGraphStatus::Unknown, true};
    struct Guard { BoundedArena& arena; void* ptr; ~Guard() { arena.release(ptr); } } guard{arena, memory};
    auto* work = static_cast<Work*>(memory);
    auto* pending = reinterpret_cast<std::size_t*>(work + nodes.size());
    auto* parents = reinterpret_cast<Parent*>(pending + nodes.size());
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        ::new (work + i) Work{UnknownGraphEdge, 0, false};
        ::new (pending + i) std::size_t(0);
    }
    std::size_t pending_size = 0, link = 0;
    const auto mark = [&](std::size_t i) {
        if (!work[i].winning) { work[i].winning = true; pending[pending_size++] = i; }
    };
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        if (stopped()) return {CycleGraphStatus::Stopped};
        const auto& node = nodes[i];
        if (!node.expanded)
        {
            mark(i);
            if (progress) progress->indexed.store(i + 1, std::memory_order_relaxed);
            continue;
        }
        work[i].remaining = node.children.size();
        for (auto child : node.children)
        {
            if (child == UnknownGraphEdge)
            {
                if (node.attacking) mark(i); else --work[i].remaining;
            }
            else
            {
                ::new (parents + link) Parent{i, work[child].head};
                work[child].head = link++;
            }
        }
        if (!node.attacking && work[i].remaining == 0) mark(i);
        if (progress) progress->indexed.store(i + 1, std::memory_order_relaxed);
    }
    for (std::size_t next = 0; next < pending_size; ++next)
    {
        if (stopped()) return {CycleGraphStatus::Stopped};
        for (auto p = work[pending[next]].head; p != UnknownGraphEdge; p = parents[p].next)
        {
            const auto parent = parents[p].index;
            if (work[parent].winning) continue;
            if (nodes[parent].attacking) mark(parent);
            else if (--work[parent].remaining == 0) mark(parent);
        }
        if (progress) progress->propagated.store(next + 1, std::memory_order_relaxed);
    }
    if (stopped()) return {CycleGraphStatus::Stopped};
    if (winning_output)
        for (std::size_t i = 0; i < nodes.size(); ++i) winning_output[i] = work[i].winning;
    return {work[0].winning ? CycleGraphStatus::Unknown : CycleGraphStatus::NoMate};
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_BOUNDED_CYCLE_SOLVER_H_INCLUDED
