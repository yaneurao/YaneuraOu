// Experimental orchestration of GPS df-pn workers on a caller-provided thread pool.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PARALLEL_POSITION_SEARCH_H_INCLUDED
#define GPS_DFPN_PARALLEL_POSITION_SEARCH_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <vector>

#include "experimental_solver.h"

namespace YaneuraOu::Mate::GpsDfpn {

using PositionParallelTask = std::function<void(std::size_t)>;
// executorは各番号を一度ずつ実行し、全タスクが終わってから戻る。
using PositionParallelExecutor = std::function<void(std::size_t, const PositionParallelTask&)>;

struct PositionParallelResult {
    bool started = false;
    std::vector<ExperimentalResult> workers;
    std::optional<std::size_t> winner;
    std::uint64_t total_nodes = 0;
};

// 試験用。テーブルとワーカー番号はこのグループが実行中、他グループと共有しない。
// 根以前の履歴は探索に使わない。履歴を考慮する探索への接続には使用しない。
// node_limitとpath/twin用table_limitsはワーカーごとの上限であり、全体の上限ではない。
// メモリと総ノード数の割当・制限は呼び出し側が行う。position表はrecordsが所有する。
// 既存のスレッドプールをexecutorとして受け取り、ここではスレッドを作らない。
inline PositionParallelResult run_position_parallel(
  const Position& root, ConcurrentPositionRecordTable& records, std::size_t count,
  const PositionParallelExecutor& executor, std::uint64_t node_limit, int depth_limit,
  std::uint64_t proof_tree_node_limit, const std::atomic<bool>* external_stop,
  PathCollectionConfig path_collection = {}, RecordCollectionConfig record_collection = {},
  TableLimits table_limits = {}, ShortSearchConfig short_search = {}) {
    PositionParallelResult output;
    if (!records.available() || !records.parallel_enabled() || !executor || count == 0 || count > 32)
        return output;
    using Worker = BasicExperimentalSolver<SharedPositionRecordView>;
    std::vector<std::unique_ptr<Position>> positions(count);
    std::vector<std::unique_ptr<Worker>> solvers(count);
    output.workers.resize(count);
    PositionRestartSignals signals;
    std::atomic<bool> group_stop{false};
    for (std::size_t i = 0; i < count; ++i) {
        positions[i].reset(new (std::nothrow) Position);
        solvers[i].reset(new (std::nothrow) Worker(&records));
        if (!positions[i] || !solvers[i] || !solvers[i]->set_worker_id(static_cast<unsigned>(i)))
            return output;
        positions[i]->copy_from(root);
        solvers[i]->set_restart_signals(&signals);
    }
    output.started = true;
    executor(count, [&](std::size_t i) {
        output.workers[i] = solvers[i]->search(*positions[i], node_limit, depth_limit, proof_tree_node_limit,
          external_stop, path_collection, record_collection, table_limits, short_search,
          nullptr, nullptr, nullptr, {}, &group_stop);
    });
    for (std::size_t i = 0; i < count; ++i) {
        const auto& result = output.workers[i];
        output.total_nodes += std::min(result.nodes, std::numeric_limits<std::uint64_t>::max() - output.total_nodes);
        if (result.status == ExperimentalStatus::Complete && result.record.proof_disproof.is_final())
            output.winner = i;
    }
    return output;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PARALLEL_POSITION_SEARCH_H_INCLUDED
