// Search boundary for a future GPS df-pn engine integration.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_ENGINE_SEARCH_H_INCLUDED
#define GPS_DFPN_ENGINE_SEARCH_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "engine_result.h"
#include "cycle_graph.h"
#include "bounded_cycle_analysis.h"
#include "cycle_root_check.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct CycleFallbackConfig {
    std::size_t max_states = 0; // 0は無効。
    std::size_t max_edges = 0;  // 有効にする場合は正の上限を指定する。
    bool assume_legal_root = false; // 呼び出し側が初期局面の合法性を保証する。
    std::size_t early_check_initial = 0; // 0は途中判定なし。
    std::size_t shared_arena_bytes = 0; // 正ならグラフと判定に固定領域を使う。
    bool require_structural_root = false; // 必要条件のみを検査。合法性の保証は別途必要。
    bool include_graph_nodes_in_limit = false; // 通常探索とグラフ展開の合計をnodes_limit以下にする。
};

struct EngineSearchConfig {
    // エンジンの設定と同じく、0は上限なし。深さは初期局面からの手数。
    std::uint64_t nodes_limit = 0;
    int depth_limit = 0;
    std::uint64_t proof_tree_node_limit = 0;
    PathCollectionConfig path_collection{};
    RecordCollectionConfig record_collection{};
    TableLimits table_limits{};
    ShortSearchConfig short_search{};
    RootIterationConfig root_iteration{};
    CycleFallbackConfig cycle_fallback{};
};

struct EngineSearchResult {
    ExperimentalResult search;
    EngineResult result;
    bool cycle_attempted = false;
    CycleGraphResult cycle{};
    bool cycle_shared_limit = false; // 共有領域版の局面数・遷移数・領域のいずれかが上限に達した。
    bool cycle_node_limit = false; // 通常探索と循環グラフの合計がnodes_limitに達した。
    CycleRootStatus cycle_root_status = CycleRootStatus::Unchecked;
    std::uint64_t nodes_with_cycle() const {
        const auto remaining = std::numeric_limits<std::uint64_t>::max() - search.nodes;
        return search.nodes + std::min<std::uint64_t>(cycle.expanded, remaining);
    }
};

// 試験用の接続境界。GPSExperimentalアダプターからも利用する。
// posとsolverは呼び出し終了まで他スレッドから操作しない。
// stopと各progressは探索中に別スレッドから操作でき、呼び出し中は有効に保つ。
// cycle_witnessは呼び出し中に操作せず、グラフが不詰を証明した場合にのみ出力する。
template<typename Records>
inline EngineSearchResult run_engine_search(Position& pos, BasicExperimentalSolver<Records>& solver,
                                             EngineSearchConfig config = {},
                                             const std::atomic<bool>* stop = nullptr,
                                             std::atomic<std::uint64_t>* progress_nodes = nullptr,
                                             TableMemoryProgress* memory_progress = nullptr,
                                             PvProgress* pv_progress = nullptr,
                                             CycleGraphProgress* cycle_progress = nullptr,
                                             std::vector<std::string>* cycle_witness = nullptr) {
    if (cycle_witness)
        cycle_witness->clear();
    if (cycle_progress)
        cycle_progress->reset();
    if (pv_progress)
        pv_progress->clear();
    if (memory_progress)
        memory_progress->reset();
    if (progress_nodes)
        progress_nodes->store(0, std::memory_order_relaxed);
    if (stop && stop->load(std::memory_order_relaxed))
        return {{ExperimentalStatus::Stopped, Record(pos.hand_of(BLACK), pos.hand_of(WHITE)), 0},
                {EngineResultStatus::Stopped, {}}};
    if (config.depth_limit < 0)
        return {{ExperimentalStatus::Unsupported, Record(pos.hand_of(BLACK), pos.hand_of(WHITE)), 0}, {}};
    if (config.short_search.proof_tree_require_shortest && pos.rep_window() != 0)
        return {{ExperimentalStatus::Unsupported, Record(pos.hand_of(BLACK), pos.hand_of(WHITE)), 0}, {}};

    int max_depth = MAX_PLY - 1;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    // 試験用探索器は子の下見などのために3手分の余裕を要求する。
    const auto capacity = pos.remaining_state_capacity();
    if (capacity < 3)
        return {{ExperimentalStatus::DepthLimit, Record(pos.hand_of(BLACK), pos.hand_of(WHITE)), 0}, {}};
    max_depth = std::min(max_depth, static_cast<int>(capacity - 3));
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    const int depth = config.depth_limit ? std::min(config.depth_limit, max_depth) : max_depth;
    const auto nodes = config.nodes_limit ? config.nodes_limit : std::numeric_limits<std::uint64_t>::max();
    auto search = solver.search(pos, nodes, depth, config.proof_tree_node_limit, stop,
                                config.path_collection, config.record_collection,
                                config.table_limits, config.short_search, progress_nodes, memory_progress, pv_progress,
                                config.root_iteration);
    auto result = make_engine_result(pos, search, stop);
    EngineSearchResult output{std::move(search), std::move(result)};
    if (config.cycle_fallback.assume_legal_root && config.cycle_fallback.max_states
        && config.cycle_fallback.max_edges && output.result.status == EngineResultStatus::Unknown
        && output.search.status == ExperimentalStatus::Complete
        && output.search.record.proof_disproof.is_loop_detection())
    {
        // 循環判定を行わない場合も、未確定となった探索の古い経路を残さない。
        if (pv_progress) pv_progress->clear();
        if (config.cycle_fallback.require_structural_root)
        {
            output.cycle_root_status = check_cycle_root_structure(pos);
            if (output.cycle_root_status != CycleRootStatus::Plausible) return output;
        }
        std::size_t max_cycle_expanded = 0; // 0は追加の展開数上限なし。
        if (config.cycle_fallback.include_graph_nodes_in_limit && config.nodes_limit)
        {
            if (output.search.nodes >= config.nodes_limit)
            {
                output.cycle_node_limit = true;
                return output;
            }
            const auto remaining = config.nodes_limit - output.search.nodes;
            max_cycle_expanded = static_cast<std::size_t>(
                std::min<std::uint64_t>(config.cycle_fallback.max_states, remaining));
        }
        output.cycle_attempted = true;
        if (config.cycle_fallback.shared_arena_bytes)
        {
            {
                BoundedArena arena(config.cycle_fallback.shared_arena_bytes,
                                   cycle_progress ? &cycle_progress->arena_used : nullptr,
                                   cycle_progress ? &cycle_progress->arena_peak : nullptr);
                const auto graph = analyze_bounded_cycle_graph(pos, arena, config.cycle_fallback.max_states,
                                                                config.cycle_fallback.max_edges, stop, cycle_progress,
                                                                config.cycle_fallback.early_check_initial, cycle_witness, max_cycle_expanded);
                output.cycle.status = graph.status;
                output.cycle.states = graph.states;
                output.cycle.edges = graph.edges;
                output.cycle.expanded = graph.expanded;
                output.cycle.early_checks = graph.early_checks;
                output.cycle.early_proven = graph.early_proven;
                output.cycle_shared_limit = graph.limit_reached;
            }
            if (cycle_progress)
            {
                cycle_progress->arena_capacity.store(0, std::memory_order_relaxed);
                cycle_progress->arena_usage_available.store(false, std::memory_order_relaxed);
            }
        }
        else
            output.cycle = analyze_cycle_graph(pos, config.cycle_fallback.max_states, stop,
                                               config.cycle_fallback.max_edges, cycle_progress,
                                               config.cycle_fallback.early_check_initial, cycle_witness, nullptr,
                                               max_cycle_expanded);
        if (output.cycle.status == CycleGraphStatus::Stopped
            || (stop && stop->load(std::memory_order_relaxed)))
        {
            if (cycle_witness) cycle_witness->clear();
            output.result = {EngineResultStatus::Stopped, {}};
        }
        else if (output.cycle.status == CycleGraphStatus::NoMate)
            output.result = {EngineResultStatus::NoMate, {}};
        if (config.cycle_fallback.include_graph_nodes_in_limit && config.nodes_limit
            && output.nodes_with_cycle() >= config.nodes_limit)
            output.cycle_node_limit = true;
    }
    return output;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_ENGINE_SEARCH_H_INCLUDED
