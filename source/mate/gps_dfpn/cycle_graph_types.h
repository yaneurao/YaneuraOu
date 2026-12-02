// Graph types shared by experimental GPS cycle solvers.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CYCLE_GRAPH_TYPES_H_INCLUDED
#define GPS_DFPN_CYCLE_GRAPH_TYPES_H_INCLUDED

#include <atomic>
#include <cstddef>
#include <limits>
#include <vector>

namespace YaneuraOu::Mate::GpsDfpn {

inline constexpr std::size_t UnknownGraphEdge = std::numeric_limits<std::size_t>::max();

struct CycleGraphNode {
    bool attacking = false;
    bool expanded = false;
    std::vector<std::size_t> children;
};

enum class CycleGraphStatus { NoMate, Unknown, Invalid, Stopped };

// 進捗は各段階の処理済み局面数。判定を繰り返す場合は直近の判定を示す。
struct CycleGraphProgress {
    std::atomic<std::size_t> expanded{0}, indexed{0}, propagated{0}, witness{0};
    // 共有arenaの使用量と容量。外部arenaの場合は観測先を明示的に接続する。
    std::atomic<std::size_t> arena_used{0}, arena_capacity{0}, arena_peak{0};
    std::atomic<bool> arena_usage_available{false}, arena_peak_available{false};
    void reset() {
        expanded.store(0, std::memory_order_relaxed);
        indexed.store(0, std::memory_order_relaxed);
        propagated.store(0, std::memory_order_relaxed);
        witness.store(0, std::memory_order_relaxed);
        arena_used.store(0, std::memory_order_relaxed);
        arena_capacity.store(0, std::memory_order_relaxed);
        arena_peak.store(0, std::memory_order_relaxed);
        arena_usage_available.store(false, std::memory_order_relaxed);
        arena_peak_available.store(false, std::memory_order_relaxed);
    }
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_CYCLE_GRAPH_TYPES_H_INCLUDED
