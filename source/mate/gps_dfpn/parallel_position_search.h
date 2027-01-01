// Orchestration of GPS df-pn workers on a caller-provided thread pool.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PARALLEL_POSITION_SEARCH_H_INCLUDED
#define GPS_DFPN_PARALLEL_POSITION_SEARCH_H_INCLUDED

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <vector>

#include "dfpn_solver.h"

namespace YaneuraOu::Mate::GpsDfpn {

using PositionParallelTask = std::function<void(std::size_t)>;
// executorは各番号を一度ずつ実行し、全タスクが終わってから戻る。
using PositionParallelExecutor = std::function<void(std::size_t, const PositionParallelTask&)>;

// 各ワーカーが専有する局面と探索器。前回の盤面や手順には依存せず、
// 使用前に必ず探索開始局面をコピーする。サイズ変更は全ワーカー停止中に限る。
class WorkerPositions {
   public:
    Position* get(std::size_t i) {
        ASSERT_LV3(i < positions_.size());
        auto& pos = positions_[i];
        if (!pos) pos.reset(new (std::nothrow) Position);
        return pos.get();
    }
    Position& operator[](std::size_t i) const { return *positions_[i]; }
    using Worker = BasicDfpnSolver<SharedPositionRecordView>;
    bool prepare(std::size_t count) {
        if (count > positions_.size()) return false;
        for (std::size_t i = 0; i < count; ++i) {
            if (!solvers_[i]) solvers_[i].reset(new (std::nothrow) Worker);
            if (!solvers_[i] || !get(i)) return false;
        }
        return true;
    }
    Worker& solver(std::size_t i) const { return *solvers_[i]; }
    void trim(std::size_t count) {
        for (auto i = count; i < positions_.size(); ++i) {
            positions_[i].reset();
            solvers_[i].reset();
        }
    }

   private:
    std::array<std::unique_ptr<Position>, 32> positions_;
    std::array<std::unique_ptr<Worker>, 32> solvers_;
};

// ワーカーは自分のスロットだけを書き、監視側は読み取り時に合計する。
// resetは探索開始前に呼ぶ。探索中は破棄・他グループとの共有をしない。
class PositionParallelProgress {
   public:
    PositionParallelProgress() { reset(); }
    void reset(std::size_t count = 32) {
        position_bytes_.store(0, std::memory_order_relaxed);
        reset_workers(count);
    }
    void reset_workers(std::size_t count) {
        count = std::min(count, nodes_.size());
        for (std::size_t i = 0; i < count; ++i) {
            auto& slot = nodes_[i];
            slot.value.store(0, std::memory_order_relaxed);
            slot.memory.reset();
        }
        // 途中PVの読み手が、増員時に前の探索の値を拾わないよう初期化後に公開する。
        active_.store(count, std::memory_order_release);
    }
    std::atomic<std::uint64_t>* slot(std::size_t worker) { return &nodes_[worker].value; }
    TableMemoryProgress* worker_memory(std::size_t worker) { return &nodes_[worker].memory; }
    std::atomic<std::size_t>* position_usage() { return &position_bytes_; }
    std::uint64_t nodes() const {
        std::uint64_t total = 0;
        const auto count = active_.load(std::memory_order_acquire);
        for (std::size_t i = 0; i < count; ++i)
            total += std::min(nodes_[i].value.load(std::memory_order_relaxed),
                              std::numeric_limits<std::uint64_t>::max() - total);
        return total;
    }
    // 共有局面表がposition_usage()を監視している場合だけ、その使用量も含む。
    // arena単位の読み取りは同時刻のスナップショットではないため、探索中は概算。
    std::size_t arena_bytes() const {
        std::size_t total = position_bytes_.load(std::memory_order_relaxed);
        const auto add = [&](std::size_t value) {
            total += std::min(value, std::numeric_limits<std::size_t>::max() - total);
        };
        const auto count = active_.load(std::memory_order_acquire);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& slot = nodes_[i];
            add(slot.memory.path.load(std::memory_order_relaxed));
            add(slot.memory.twin.load(std::memory_order_relaxed));
        }
        return total;
    }
   private:
    // 別ワーカーの頻繁な更新で同じキャッシュ行を取り合わない。
    struct alignas(64) Slot { std::atomic<std::uint64_t> value; TableMemoryProgress memory; };
    std::array<Slot, 32> nodes_;
    std::atomic<std::size_t> position_bytes_, active_;
};

struct PositionParallelResult {
    bool started = false;
    std::vector<DfpnResult> workers;
    std::vector<TableLimits> worker_table_limits;
    std::optional<std::size_t> winner;
    std::uint64_t total_nodes = 0;
    bool position_allocation_failed = false;
};

// 局面表:経路表:循環手順表は通常4:3:1。並列時、変更後も各ワーカーの
// 経路表が32MiB以上なら5:2:1とし、共有局面表の容量不足を緩和する。
// 32MiBはミクロコスモス（4GiB・32スレッド）で試した値。端数は循環手順表へ。
// いずれかのarenaを確保できない小さな総枠は拒否する。
inline std::optional<TableLimits> position_parallel_arena_plan(std::size_t total_bytes, std::size_t workers = 1) {
    const auto unit = total_bytes / 8;
    TableLimits limits;
    const bool expand = workers > 1 && unit * 2 / workers >= 32 * 1024 * 1024;
    limits.position_record_bytes = unit * (expand ? 5 : 4);
    limits.path_record_bytes = unit * (expand ? 2 : 3);
    limits.path_twin_bytes = total_bytes - unit * 7;
    if (limits.position_record_bytes < BoundedArena::minimum_capacity()
        || limits.path_record_bytes < BoundedArena::minimum_capacity()
        || limits.path_twin_bytes < BoundedArena::minimum_capacity())
        return std::nullopt;
    return limits;
}

// 試験用。テーブルとワーカー番号はこのグループが実行中、他グループと共有しない。
// 根以前の履歴は探索に使わない。from_root指定時はワーカーへコピーする際に捨てる。
// node_limitは全ワーカー合計の上限で、0は無制限。既定では手順復元を含まず、
// proof_tree_uses_search_budget指定時は復元にも各ワーカーの残り枠を使う。
// path/twinの記録数・領域は全体枠を分割する。position表はrecordsが所有する。
// 0は当該領域の固定上限を設定しない。公開接続時は必要な領域を明示する。
// ノード枠は固定分配であり、他ワーカーの未使用分は再利用しない。
// contiguous_storage は path_storage から path と twin の合計バイト数を専有できる場合だけ指定する。
// 指定した領域は探索作業領域やPosition本体などを含むプロセス全体の上限ではない。
// total_arena_bytesが正なら共有局面表と手順・循環表のarenaの合計を制限する。
// この場合、手順・循環表のarenaには正の上限が必要。
// 既存のスレッドプールをexecutorとして受け取り、ここではスレッドを作らない。
inline PositionParallelResult run_position_parallel(
  const Position& root, ConcurrentPositionRecordTable& records, std::size_t count,
  const PositionParallelExecutor& executor, std::uint64_t node_limit, int depth_limit,
  std::uint64_t proof_tree_node_limit, const std::atomic<bool>* external_stop,
  PathCollectionConfig path_collection = {}, RecordCollectionConfig record_collection = {},
  TableLimits table_limits = {}, ShortSearchConfig short_search = {}, std::size_t total_arena_bytes = 0,
  PositionParallelProgress* progress = nullptr, bool from_root = false,
  unsigned char* path_storage = nullptr, unsigned char* twin_storage = nullptr,
  WorkerPositions* reusable_positions = nullptr, bool contiguous_storage = false,
  PositionParallelResult output = {}, PvProgress* pv = nullptr) {
    // 呼び出し元から前回の結果を受け取り、配列の容量だけを再利用する。
    output.started = output.position_allocation_failed = false;
    output.winner.reset();
    output.total_nodes = 0;
    output.workers.clear();
    output.worker_table_limits.clear();
    // 上限でワーカー数を絞る。失敗時にも前回の進捗を残さない。
    if (progress) {
        progress->reset(0);
        records.refresh_arena_usage(progress->position_usage());
    }
    if (!records.available() || !executor || count == 0 || count > 32)
        return output;
    if (total_arena_bytes) {
        const auto position_bytes = records.arena_capacity();
        if (!table_limits.path_record_bytes || !table_limits.path_twin_bytes || position_bytes > total_arena_bytes
            || table_limits.path_record_bytes > total_arena_bytes - position_bytes
            || table_limits.path_twin_bytes > total_arena_bytes - position_bytes - table_limits.path_record_bytes)
            return output;
    }
    // ゼロは無制限なので、正の上限を分割した結果をゼロにしない。
    if (node_limit && node_limit < count) count = static_cast<std::size_t>(node_limit);
    const auto restrict_count = [&](std::size_t total, std::size_t minimum) {
        if (!total) return true;
        if (total < minimum) return false;
        count = std::min(count, total / minimum);
        return true;
    };
    if (!restrict_count(table_limits.path_records, 1) || !restrict_count(table_limits.path_twins, 1)
        || !restrict_count(table_limits.path_record_bytes, BoundedArena::minimum_capacity())
        || !restrict_count(table_limits.path_twin_bytes, BoundedArena::minimum_capacity()))
        return output;
    // １ワーカーの専有表では担当ビット・mutexは不要。
    if (count > 1 && !records.parallel_enabled()) return output;
    if (progress) progress->reset_workers(count);
    WorkerPositions local_positions;
    auto& positions = reusable_positions ? *reusable_positions : local_positions;
    if (!positions.prepare(count)) return output;
    output.workers.resize(count);
    output.worker_table_limits.resize(count);
    PositionRestartSignals signals;
    std::atomic<bool> group_stop{false};
    // 局面コピーに失敗したときも、束縛済みの探索器にローカル変数の参照を残さない。
    struct Bindings {
        WorkerPositions& positions;
        std::size_t bound = 0;
        ~Bindings() {
            while (bound) positions.solver(--bound).release_parallel_search();
        }
    } bindings{positions};
    for (std::size_t i = 0; i < count; ++i) {
        const auto share = [count, i](std::size_t total) {
            return total ? total / count + (i < total % count ? 1 : 0) : 0;
        };
        auto& limits = output.worker_table_limits[i];
        limits = table_limits;
        limits.path_records = share(table_limits.path_records);
        limits.path_twins = share(table_limits.path_twins);
        limits.path_record_bytes = share(table_limits.path_record_bytes);
        limits.path_twin_bytes = share(table_limits.path_twin_bytes);
        limits.position_record_bytes = 0; // 共有局面表の領域は呼び出し元が確保済み。
        auto& pos = positions[i];
        ++bindings.bound;
        if (!positions.solver(i).bind_parallel_search(records, signals, static_cast<unsigned>(i)))
            return output;
        if (from_root) {
#if defined(USE_MATE_DFPN)
            if (!pos.copy_mate_root_from(root, 0)) return output;
#else
            return output;
#endif
        } else
            pos.copy_from(root);
    }
    // 連続した専用領域がある場合だけ復元をjoin後に回す。32並列で各ワーカーの
    // 手順表だけを使うと、証明グラフが溢れて同じ部分木を何度も検証し得る。
    bool defer_proof = false;
#if defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)
    defer_proof = contiguous_storage && path_storage && count > 1 && short_search.fixed_proof_graph
               && short_search.proof_tree_strict_twofold && !short_search.proof_tree_require_shortest
               && !short_search.skip_proof_reconstruction;
    if (defer_proof) short_search.skip_proof_reconstruction = true;
#endif
    output.started = true;
    auto search_worker = [&](std::size_t i, std::uint64_t worker_limit, std::uint64_t initial_nodes) {
        auto worker_collection = path_collection;
        if (worker_collection.trigger)
            worker_collection.trigger = std::max<std::size_t>(1, worker_collection.trigger / count);
        // 各ワーカーの先頭を整列単位に切り下げる。各arenaも容量を同じ単位に
        // 切り下げるため、端数があっても隣のワーカーの範囲には入らない。
        const auto slice = [count, i](unsigned char* storage, std::size_t total) -> void* {
            if (!storage) return nullptr;
            const auto offset = total / count * i + std::min(i, total % count);
            return storage + (offset - offset % BoundedArena::allocation_alignment());
        };
        output.workers[i] = positions.solver(i).search(positions[i], worker_limit, depth_limit, proof_tree_node_limit,
          external_stop, worker_collection, record_collection, output.worker_table_limits[i], short_search,
          progress ? progress->slot(i) : nullptr, progress ? progress->worker_memory(i) : nullptr,
          i == 0 ? pv : nullptr, {}, &group_stop, slice(path_storage, table_limits.path_record_bytes),
          slice(twin_storage, table_limits.path_twin_bytes), initial_nodes);
    };
    auto run_worker = [&](std::size_t i) {
        const std::uint64_t worker_limit = node_limit
          ? node_limit / count + (i < node_limit % count ? 1 : 0)
          : std::numeric_limits<std::uint64_t>::max();
        search_worker(i, worker_limit, 0);
    };
    // executorは全タスクを待って戻る。大きなラムダ本体をstd::functionへ複製しない。
    executor(count, std::ref(run_worker));
    // 証明数・反証数が残り枠に届くと、各ワーカーは枠を使い切る前に止まる。
    // 全員がこの上限で戻り、初回の配分より大きな枠が残ったら、共有表を
    // 引き継いで一度だけ再開する。進捗と手順復元にも初回の消費分を含める。
    if (defer_proof && node_limit && !group_stop.load(std::memory_order_relaxed)) {
        auto remaining = node_limit;
        for (const auto& worker : output.workers) {
            if (worker.status != DfpnStatus::NodeLimit || worker.nodes >= remaining) {
                remaining = 0;
                break;
            }
            remaining -= worker.nodes;
        }
        if (remaining > node_limit / count && !(external_stop && external_stop->load(std::memory_order_relaxed))) {
            signals.clear();
            const auto used = output.workers[0].nodes;
            search_worker(0, used + remaining, used);
        }
    }
    for (std::size_t i = 0; i < count; ++i) {
        auto& result = output.workers[i];
        if (defer_proof && result.status == DfpnStatus::Complete && result.record.proof_disproof.is_checkmate_success()) {
            BoundedArena proof_arena(table_limits.path_record_bytes + table_limits.path_twin_bytes,
                                     progress ? &progress->worker_memory(i)->path : nullptr, nullptr, path_storage);
            // 全員が終了したため、勝者の探索と復元には他のワーカーが使い残した枠も使える。
            auto winner_limit = node_limit ? node_limit : std::numeric_limits<std::uint64_t>::max();
            if (node_limit)
                for (std::size_t j = 0; j < count; ++j)
                    if (j != i) winner_limit -= std::min(winner_limit, output.workers[j].nodes);
            positions.solver(i).reconstruct_shared(positions[i], result, winner_limit,
                                                   proof_tree_node_limit, proof_arena);
        }
        output.total_nodes += std::min(result.nodes, std::numeric_limits<std::uint64_t>::max() - output.total_nodes);
        if (result.status == DfpnStatus::Complete && result.record.proof_disproof.is_final())
            output.winner = i;
    }
    return output;
}

// storageを指定するときは、整列済みのtotal_arena_bytes分の領域を手順復元を含む関数の終了まで専有する。
// 固定管理領域・Position・探索作業領域などはarena外であり、この枠には含まれない。
inline PositionParallelResult run_position_parallel_with_arena_budget(
  const Position& root, std::size_t total_arena_bytes, std::size_t count,
  const PositionParallelExecutor& executor, std::uint64_t node_limit, int depth_limit,
  std::uint64_t proof_tree_node_limit, const std::atomic<bool>* external_stop,
  ShortSearchConfig short_search = {}, PositionParallelProgress* progress = nullptr, bool from_root = false,
  unsigned char* storage = nullptr, WorkerPositions* reusable_positions = nullptr,
  ConcurrentPositionRecordTable::ShardStorage* reusable_shards = nullptr, PositionParallelResult previous = {},
  PvProgress* pv = nullptr) {
    const auto plan = position_parallel_arena_plan(total_arena_bytes, count);
    if (!executor || count == 0 || count > 32 || !plan) {
        if (progress) progress->reset(0);
        return {};
    }
    BoundedArena arena(plan->position_record_bytes, progress ? progress->position_usage() : nullptr, nullptr, storage);
    auto* path = storage ? storage + arena.capacity() : nullptr;
    auto* twin = path ? path + (plan->path_record_bytes - plan->path_record_bytes % BoundedArena::allocation_alignment())
                      : nullptr;
    // OSL_DFPN_SMPの非TBB版は、１ワーカーでも局面表を256区画にする。
    // 単独探索では区画ロックは不要なのでparallelだけ無効にする。
    // MSVCでは条件演算子で非コピー可能な表を初期化するとC2280になる。
    // どちらのコンストラクタでも同じ領域に直接構築する。
    std::optional<ConcurrentPositionRecordTable> records;
    if (reusable_shards)
        records.emplace(arena, count > 1, *reusable_shards);
    else
        records.emplace(arena, count > 1);
    const PathCollectionConfig paths{std::max<std::size_t>(1, plan->path_record_bytes / 512), 64};
    const RecordCollectionConfig positions{std::max<std::size_t>(1, plan->position_record_bytes / 512), 64, 10};
    auto result = run_position_parallel(root, *records, count, executor, node_limit, depth_limit, proof_tree_node_limit,
                                        external_stop, paths, positions, *plan, short_search, total_arena_bytes,
                                        progress, from_root, path, twin, reusable_positions, storage != nullptr,
                                        std::move(previous), pv);
    result.position_allocation_failed = arena.allocation_failed();
    // 全ワーカーが戻り、この局面表と専用arenaはここで寿命を終える。
    // 再利用する区画からは各表を外し、記録本体はarenaごと解放する。
    arena.retire_position_storage();
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PARALLEL_POSITION_SEARCH_H_INCLUDED
