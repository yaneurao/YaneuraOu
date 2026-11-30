#ifndef GENERIC_NUMA_H_INCLUDED
#define GENERIC_NUMA_H_INCLUDED

#include <string>
#include <utility>
#include <vector>

#include "../numa.h"
#include "generic_thread.h"

namespace YaneuraOu::Generic {

// 汎用エンジンのスレッド配置と、その表示に使う共通処理。
inline void resize_with_numa(ThreadPool& pool, const NumaConfig& config,
                             const std::string& policy, usize count,
                             std::vector<NumaIndex>& boundNodes) {
    const bool bind = policy != "none" && (policy != "auto" || config.suggests_binding_threads(count));
    boundNodes = bind ? config.distribute_threads_among_numa_nodes(count) : std::vector<NumaIndex>{};
    pool.resize(count, [&](std::size_t i) {
        if (!boundNodes.empty())
            (void) config.bind_current_thread_to_numa_node(boundNodes[i]);
    });
}

inline std::vector<std::pair<usize, usize>>
bound_thread_counts(const NumaConfig& config, const std::vector<NumaIndex>& boundNodes) {
    if (boundNodes.empty())
        return {};
    std::vector<std::pair<usize, usize>> counts;
    for (NumaIndex i = 0; i < config.num_numa_nodes(); ++i)
        counts.emplace_back(0, config.num_cpus_in_numa_node(i));
    for (auto i : boundNodes)
        ++counts[i].first;
    return counts;
}

inline std::string thread_allocation_information(usize count, const std::string& binding) {
    auto result = "Using " + std::to_string(count) + (count > 1 ? " threads" : " thread");
    return binding.empty() ? result : result + " with NUMA node thread binding: " + binding;
}

} // namespace YaneuraOu::Generic

#endif // GENERIC_NUMA_H_INCLUDED
