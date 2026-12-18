// Shared bounded history records for a single parallel mate search.
#ifndef GPS_DFPN_CONCURRENT_HISTORY_RECORD_TABLE_H_INCLUDED
#define GPS_DFPN_CONCURRENT_HISTORY_RECORD_TABLE_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <unordered_map>
#include <vector>

#include "bounded_history_record_table.h"
#include "proof_pieces.h"

namespace YaneuraOu::Mate::GpsDfpn {

// Entry and work-state locks are sharded by the same history key. Arena
// allocation/free has a separate mutex; no entry pointer escapes a shard lock.
class ConcurrentHistoryRecordTable {
    static constexpr std::size_t ShardCount = 8192;
    struct Shard {
        mutable std::mutex mutex;
        std::optional<BoundedHistoryRecordTable> records;
        std::unordered_map<std::uint64_t, std::vector<unsigned>> working;
        std::uint64_t gc_threshold = 10;
    };
    struct ShardStorage {
        Shard shards[ShardCount];
        // 一度でも初期化した区画を記録する。探索中は消さないため、
        // 空になった区画に記録が再投入されてもGCから見落とさない。
        std::atomic<std::uint64_t> initialized[ShardCount / 64]{};
    };
   public:
    using Context = HistoryRecordTable::Context;
    struct RestartSignal {
        std::mutex mutex;
        std::uint64_t key = 0;
        std::size_t depth = 0;
        bool pending = false;
    };
    // 補助ワーカーを起こす前に一度だけ呼ぶ。割り当て失敗時は探索を開始しない。
    bool configure_workers(std::size_t count) {
        signals_.reset(count ? new (std::nothrow) RestartSignal[count] : nullptr);
        worker_count_ = signals_ ? count : 0;
        return !count || signals_ != nullptr;
    }
    bool restart_pending(unsigned id, std::uint64_t& key) {
        if (id >= worker_count_) return false;
        auto& signal = signals_[id];
        std::lock_guard<std::mutex> guard(signal.mutex);
        if (!signal.pending) return false;
        key = signal.key;
        return true;
    }
    void clear_restart(unsigned id, std::uint64_t key) {
        if (id >= worker_count_) return;
        auto& signal = signals_[id];
        std::lock_guard<std::mutex> guard(signal.mutex);
        // 読み出し後に別の浅い通知が届いていれば、それを消さない。
        if (signal.pending && signal.key == key) signal.pending = false;
    }

    ConcurrentHistoryRecordTable(BoundedArena& arena, std::size_t max_records,
                                 std::size_t max_history, std::size_t index_slots, bool parallel_active = true)
        : arena_(arena), max_records_(max_records), max_history_(max_history), pool_(arena) {
        pilot_.records.emplace(arena_, max_records_, max_history_, index_slots, &pool_);
        if (parallel_active && !activate_parallel()) usable_ = false;
    }
    ~ConcurrentHistoryRecordTable() {
        // All workers must already have stopped. Child tables use arena_mutex_.
        shards_.reset();
        arena_.set_shared_mutex(nullptr);
    }
    ConcurrentHistoryRecordTable(const ConcurrentHistoryRecordTable&) = delete;
    ConcurrentHistoryRecordTable& operator=(const ConcurrentHistoryRecordTable&) = delete;

    // 補助ワーカー起動前に呼ぶ。先行探索の記録をコピーせず区画へ移す。
    // この間は他のスレッドが表へアクセスしない。
    bool activate_parallel() {
        if (!usable_) return false;
        if (parallel_active_) return true;
        shards_.reset(new (std::nothrow) ShardStorage);
        if (!shards_) return false;
        auto& source = *pilot_.records;
        std::size_t cursor = 0;
        while (auto* entry = source.pop_any(cursor)) {
            const auto key = scheduling_key(entry->digest, entry->history_size);
            const auto shard_index = index(key);
            auto& shard = shards_->shards[shard_index];
            if (!shard.records) {
                shard.records.emplace(arena_, max_records_, max_history_, 1, &pool_);
                mark_initialized(shard_index);
            }
            auto& dest = *shard.records;
            auto*& first = dest.buckets_ ? dest.buckets_[dest.bucket_for_digest(entry->digest)] : dest.head_;
            entry->next = first;
            first = entry;
            ++dest.size_;
        }
        pilot_.records.reset();
        pool_.set_shared(true);
        arena_.set_shared_mutex(&arena_mutex_);
        parallel_active_ = true;
        return true;
    }
    bool parallel_active() const { return parallel_active_; }
    static std::uint64_t scheduling_key(const HistoryDigest& digest, std::size_t size) {
        return digest.first ^ ((digest.second << 17) | (digest.second >> 47)) ^ std::uint64_t(size);
    }
    bool probe(const Context& context, Record& record, unsigned* working = nullptr) const {
        if (working) *working = 0;
        if (!usable_ || !context.digest || context.history.empty() || (parallel_active_ && !shards_)) return false;
        const auto key = scheduling_key(*context.digest, context.history.size());
        auto& shard = parallel_active_ ? shards_->shards[index(key)] : pilot_;
        std::unique_lock<std::mutex> guard(shard.mutex, std::defer_lock);
        if (parallel_active_) guard.lock();
        if (working) {
            const auto it = shard.working.find(key);
            *working = it == shard.working.end() ? 0 : static_cast<unsigned>(it->second.size());
        }
        return shard.records && shard.records->probe(context, record);
    }
    bool store(const Context& context, const Record& record, unsigned worker = std::numeric_limits<unsigned>::max()) {
        if (!usable_ || !context.digest || context.history.empty() || (parallel_active_ && !shards_)) return false;
        const auto shard_index = index(scheduling_key(*context.digest, context.history.size()));
        auto& shard = parallel_active_ ? shards_->shards[shard_index] : pilot_;
        for (;;) {
            std::unique_lock<std::mutex> guard(shard.mutex, std::defer_lock);
            if (parallel_active_) guard.lock();
            if (!shard.records) {
                shard.records.emplace(arena_, max_records_, max_history_, 1, &pool_);
                if (parallel_active_) mark_initialized(shard_index);
            }
            auto& records = *shard.records;
            if (!records.can_store(context, record)) return false;
            // 並列時は区画ロック中、単独時はワーカー専有のため、検索結果を保存にも使う。
            auto* entry = records.find(context);
            const bool found = entry != nullptr;
            if (found && entry->record.proof_disproof.is_final()) return true;
            Record merged = record;
            if (found && !record.proof_disproof.is_final()) {
                // 未確定記録の統合が必要なときだけ、拡張マスクを含めて復元する。
                Record existing;
                records.restore_found(context, *entry, existing);
                // Preserve completed-child information across concurrent workers.
                merged.min_pdp = std::min(merged.min_pdp, existing.min_pdp);
                merged.pieces_candidate = max_pieces(merged.pieces_candidate, existing.pieces_candidate);
                merged.solved.merge_from(existing.solved);
                merged.dag_moves.merge_from(existing.dag_moves);
                merged.false_branch |= existing.false_branch;
                merged.node_count = std::max(merged.node_count, existing.node_count);
                // A worker holding an older partial-width snapshot must not undo
                // another worker's decision to search all defense moves.
                merged.need_full_width = std::max(merged.need_full_width, existing.need_full_width);
            }
            bool reserved = false;
            if (!found) {
                auto total = size_.load(std::memory_order_relaxed);
                while (total < max_records_)
                    if (size_.compare_exchange_weak(total, total + 1, std::memory_order_relaxed)) {
                        reserved = true;
                        break;
                    }
            }
            if ((found || reserved) && records.can_store(context, merged)
                && records.store_found(context, merged, entry)) {
                // 本家のrestart通知のうち、まず確定結果に対する通知を扱う。
                // 未確定値を返す際の通知は探索継続処理と併せて別途対応する。
                if (merged.proof_disproof.is_final()) {
                    const auto key = scheduling_key(*context.digest, context.history.size());
                    const auto it = shard.working.find(key);
                    if (it != shard.working.end()) for (auto id : it->second) {
                        if (id == worker || id >= worker_count_) continue;
                        auto& signal = signals_[id];
                        std::lock_guard<std::mutex> signal_guard(signal.mutex);
                        // 複数の通知がある場合、より根に近い局面を優先する。
                        if (!signal.pending || signal.depth > context.history.size()) {
                            signal.key = key;
                            signal.depth = context.history.size();
                            signal.pending = true;
                        }
                    }
                }
                return true;
            }
            if (reserved) size_.fetch_sub(1, std::memory_order_relaxed);
            if (collect_locked(shard)) continue;
            if (guard.owns_lock()) guard.unlock();
            if (!parallel_active_ || !collect_other(shard_index)) return false;
        }
    }
    // Scheduling hints only: a collision can delay a worker, never prove a result.
    void enter_work(std::uint64_t key, unsigned id) {
        auto& shard = shards_->shards[index(key)];
        std::lock_guard<std::mutex> guard(shard.mutex);
        shard.working[key].push_back(id);
    }
    void leave_work(std::uint64_t key, unsigned id) {
        auto& shard = shards_->shards[index(key)];
        std::lock_guard<std::mutex> guard(shard.mutex);
        auto it = shard.working.find(key);
        if (it == shard.working.end()) return;
        const auto worker = std::find(it->second.begin(), it->second.end(), id);
        if (worker != it->second.end()) it->second.erase(worker);
        if (it->second.empty()) shard.working.erase(it);
    }
    unsigned working_count(std::uint64_t key) const {
        auto& shard = shards_->shards[index(key)];
        std::lock_guard<std::mutex> guard(shard.mutex);
        const auto it = shard.working.find(key);
        return it == shard.working.end() ? 0 : static_cast<unsigned>(it->second.size());
    }
    class WorkGuard {
       public:
        WorkGuard(ConcurrentHistoryRecordTable* table, std::uint64_t key, unsigned worker = 0)
            : table_(table), key_(key), worker_(worker) {
            if (table_) table_->enter_work(key_, worker_);
        }
        ~WorkGuard() { if (table_) table_->leave_work(key_, worker_); }
        WorkGuard(const WorkGuard&) = delete;
        WorkGuard& operator=(const WorkGuard&) = delete;
       private:
        ConcurrentHistoryRecordTable* table_;
        std::uint64_t key_;
        unsigned worker_;
    };
    std::size_t size() const { return size_.load(std::memory_order_relaxed); }
    // 共有arena全体の最大使用量。他のワーカーの使用分も含む。
    std::size_t peak_bytes() const { return arena_.peak_usage(); }

   private:
    static std::size_t index(std::uint64_t key) { return std::size_t(key & (ShardCount - 1)); }
    void mark_initialized(std::size_t shard_index) {
        shards_->initialized[shard_index / 64].fetch_or(std::uint64_t{1} << (shard_index % 64),
                                                        std::memory_order_relaxed);
    }
    std::size_t collect_locked(Shard& shard) {
        if (!shard.records) return 0;
        const auto working = [&shard](const HistoryDigest& digest, std::size_t size) {
            return shard.working.find(scheduling_key(digest, size)) != shard.working.end();
        };
        auto removed = shard.records->collect_small_trees(shard.gc_threshold, working);
        if (!removed) {
            const auto minimum = shard.records->minimum_unresolved_nodes(working);
            if (minimum == std::numeric_limits<std::uint64_t>::max()) return 0;
            shard.gc_threshold = minimum + 1;
            removed = shard.records->collect_small_trees(shard.gc_threshold, working);
        }
        if (removed) {
            size_.fetch_sub(removed, std::memory_order_relaxed);
            if (shard.gc_threshold <= std::numeric_limits<std::uint64_t>::max() - 15) shard.gc_threshold += 15;
        }
        return removed;
    }
    bool collect_other(std::size_t excluded) {
        // Hold one shard at a time; allocation locks never acquire a shard lock.
        std::size_t cached_word = ShardCount / 64;
        std::uint64_t initialized = 0;
        for (std::size_t offset = 1; offset < ShardCount; ++offset) {
            const auto shard_index = (excluded + offset) & (ShardCount - 1);
            const auto word = shard_index / 64;
            if (word != cached_word) {
                initialized = shards_->initialized[word].load(std::memory_order_relaxed);
                cached_word = word;
            }
            if (!(initialized & (std::uint64_t{1} << (shard_index % 64)))) continue;
            auto& shard = shards_->shards[shard_index];
            std::lock_guard<std::mutex> guard(shard.mutex);
            if (collect_locked(shard)) return true;
        }
        return false;
    }
    BoundedArena& arena_;
    std::size_t max_records_, max_history_;
    std::mutex arena_mutex_;
    BoundedHistoryRecordTable::EntryPool pool_;
    bool parallel_active_ = false;
    bool usable_ = true;
    mutable Shard pilot_;
    std::unique_ptr<ShardStorage> shards_;
    std::atomic<std::size_t> size_{0};
    std::unique_ptr<RestartSignal[]> signals_;
    std::size_t worker_count_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_CONCURRENT_HISTORY_RECORD_TABLE_H_INCLUDED
