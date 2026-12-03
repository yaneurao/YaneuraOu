// Experimental bounded retries for the history-aware df-pn prototype.
#ifndef GPS_DFPN_HISTORY_DFPN_ITERATIVE_H_INCLUDED
#define GPS_DFPN_HISTORY_DFPN_ITERATIVE_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "history_dfpn_prototype.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 比較用。各回の木は共有せず、全探索でノード上限と停止フラグを共有する。
// 返す詰み手順は途中停止後も保持するが、最善性は別途確認したときだけ返す。
class HistoryDfpnIterative {
   public:
    HistoryDfpnResult run(
    Position& root, const std::vector<ExactHistoryPosition>& trace,
    int max_plies, std::uint64_t node_limit, std::size_t tree_limit, std::size_t history_limit,
    const std::atomic<bool>* stop, std::size_t tree_bytes, std::uint64_t retry_limit = 50000,
    void (*after_witness)(void*) = nullptr, void* observer_context = nullptr,
    std::uint64_t late_retry_limit = 0, int late_depth = 11,
    int late_max_depth = HistoryDfpnPrototype::FrontierTestMaxPlies) {
    begin_stage(0);
    auto result = prototype_.run(root, trace, max_plies, node_limit, tree_limit, history_limit, stop,
                                false, true, tree_bytes, after_witness, observer_context);
    std::uint64_t used = result.nodes;
    // 初回はAnyMate相当とし、木だけから得た最善判定は比較条件に含めない。
    result.optimal = false;
    result.optimal_line.clear();
    if (result.status != HistoryDfpnStatus::Mate || result.witness.empty()) return result;
    auto stopped = [&] { return stop && stop->load(std::memory_order_relaxed); };
    auto search = [&](int depth, std::uint64_t budget, bool refine) {
        begin_stage(used);
        auto child = prototype_.run(root, trace, depth, budget, tree_limit, history_limit, stop,
                                   refine, true, tree_bytes);
        used += child.nodes;  // budget <= node_limit - used
        return child;
    };
    bool attempted_optimal = false;
    if (retry_limit) {
        const int last_depth = std::min(max_plies, static_cast<int>(result.witness.size()));
        for (int depth = 1; depth <= last_depth && used < node_limit && !stopped(); depth += 2) {
            const auto depth_limit = late_retry_limit && depth >= late_depth && depth <= late_max_depth
                                   ? late_retry_limit : retry_limit;
            auto child = search(depth, std::min(depth_limit, node_limit - used), false);
            if (child.status != HistoryDfpnStatus::Mate || child.witness.empty()) continue;
            if (child.witness.size() < result.witness.size()) result.witness = std::move(child.witness);
            if (used < node_limit && !stopped()) {
                auto refined = search(depth, node_limit - used, true);
                attempted_optimal = true;
                if (refined.status == HistoryDfpnStatus::Mate && refined.optimal && !refined.optimal_line.empty()) {
                    result.optimal = true;
                    result.optimal_line = std::move(refined.optimal_line);
                }
            }
            break;
        }
    }
    if (!attempted_optimal && used < node_limit && !stopped()) {
        auto refined = search(static_cast<int>(result.witness.size()), node_limit - used, true);
        if (refined.status == HistoryDfpnStatus::Mate && refined.optimal && !refined.optimal_line.empty()) {
            result.optimal = true;
            result.optimal_line = std::move(refined.optimal_line);
        }
    }
    result.nodes = used;
    return result;
}

    // 同時に複数回runせず、前回の探索が完了した後にリセットする。
    std::uint64_t nodes_searched() const {
        for (;;) {
            const auto before = sequence_.load(std::memory_order_acquire);
            if (before & 1) continue;
            const auto base = completed_.load(std::memory_order_relaxed);
            const auto current = prototype_.nodes_searched();
            if (before == sequence_.load(std::memory_order_acquire)) return base + current;
        }
    }
    void reset_progress() { begin_stage(0); }

   private:
    // 段階切替時のリセットを観測中のスレッドに一体として見せる。
    void begin_stage(std::uint64_t base) {
        sequence_.fetch_add(1, std::memory_order_acq_rel);
        prototype_.reset_progress();
        completed_.store(base, std::memory_order_relaxed);
        sequence_.fetch_add(1, std::memory_order_release);
    }
    HistoryDfpnPrototype prototype_;
    std::atomic<std::uint64_t> completed_{0}, sequence_{0};
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_DFPN_ITERATIVE_H_INCLUDED
