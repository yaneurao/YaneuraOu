// Shared GPS position table: board key -> records indexed by hands.
// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, DfpnTable.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CONCURRENT_POSITION_RECORD_TABLE_H_INCLUDED
#define GPS_DFPN_CONCURRENT_POSITION_RECORD_TABLE_H_INCLUDED

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <utility>

#include "proof_pieces.h"
#include "record_table.h"
#include "depth_record_table.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 再開通知は同じ根を探索するワーカー群ごとに所有する。局面表とは寿命を分ける。
class PositionRestartSignals {
   public:
    // boardには手番を含む。駒の総数は表の寿命中固定されるため、持駒は先手分で識別する。
    struct RestartKey {
        HASH_KEY board;
        Hand black;
        Color attacker;
        int remaining = -1; // -1は従来の手数を区別しない通知。
        bool operator==(const RestartKey& other) const {
            return board == other.board && black == other.black && attacker == other.attacker
                && remaining == other.remaining;
        }
    };
    struct RestartSignal {
        RestartKey key;
        int depth;
        std::uint64_t sequence;
        unsigned worker;
    };

    // 同じ根を探索するワーカー群で使い、各ワーカーの最も根に近い通知を保持する。
    // 異なる根の独立探索で通知番号や深さを共有してはならない。
    void notify_restart(const RestartKey& key, int depth, std::uint32_t workers) {
        if (depth < 0 || (key.attacker != BLACK && key.attacker != WHITE)) return;
        for (unsigned i = 0; i < restart_slots_.size(); ++i) {
            if (!(workers & (std::uint32_t(1) << i))) continue;
            auto& slot = restart_slots_[i];
            std::lock_guard<std::mutex> lock(slot.mutex);
            if (!slot.pending || depth < slot.pending->depth) {
                ++slot.sequence;
                slot.pending = RestartSignal{key, depth, slot.sequence, i};
                slot.has_pending.store(true, std::memory_order_release);
            }
        }
    }
    // 通知がある場合だけ探索ループから再開処理に入る。通知内容はロック内で再確認する。
    bool has_restart(unsigned worker) const {
        return worker < restart_slots_.size()
            && restart_slots_[worker].has_pending.load(std::memory_order_acquire);
    }
    std::optional<RestartSignal> restart_pending(unsigned worker) const {
        if (worker >= restart_slots_.size()) return std::nullopt;
        auto& slot = restart_slots_[worker];
        // 通知がない通常時はロックを取らない。通知本体は必ずロック内で
        // 読み直す。フラグ確認後に解除・差し替えが起きても古い値を返さない。
        if (!slot.has_pending.load(std::memory_order_acquire)) return std::nullopt;
        std::lock_guard<std::mutex> lock(slot.mutex);
        return slot.pending;
    }
    // 読出し後により浅い通知が届いた場合、それを誤って消さない。
    bool clear_restart(unsigned worker, const RestartSignal& observed) {
        if (worker >= restart_slots_.size()) return false;
        auto& slot = restart_slots_[worker];
        std::lock_guard<std::mutex> lock(slot.mutex);
        if (observed.worker != worker || !slot.pending || slot.pending->sequence != observed.sequence) return false;
        slot.pending.reset();
        slot.has_pending.store(false, std::memory_order_release);
        return true;
    }
    void clear() {
        for (auto& slot : restart_slots_) {
            std::lock_guard<std::mutex> lock(slot.mutex);
            slot.pending.reset();
            slot.has_pending.store(false, std::memory_order_release);
        }
    }
   private:
    struct RestartSlot {
        mutable std::mutex mutex;
        std::atomic<bool> has_pending{false};
        std::optional<RestartSignal> pending;
        std::uint64_t sequence = 0;
    };
    mutable std::array<RestartSlot, 32> restart_slots_{};
};

// 本家と同じく盤面・手番を索引にし、同じ盤面の持駒別Recordをリストに持つ。
// 明示的な循環結果はPathTable側で管理する。ただし、循環を直接検出していない
// 詰み・不詰の記録も祖先局面に依存し得るため、この表を別経路で照会すると
// 確定結果を誤って再利用する可能性がある。経路非依存を保証する表ではない。
// 同じ駒総数の探索だけで表を共有する。異なる駒総数の局面ではclear()が必要。
// arenaはこの表より長く生存し、この表だけが共有mutexを設定する。
// parallelの切り替え・clear・破棄は、全ワーカーが停止した後に行う。
class ConcurrentPositionRecordTable {
    // 通常はGPS本家の非TBB版と同じ256区画。大きな並列表では照会のロック競合を減らす。
    static constexpr std::size_t ShardCount = 256;
    static constexpr std::size_t LargeShardCount = 2048;
    struct alignas(64) Shard {
        // 表の構築後に公開する。ワーカー終了までGCでも表そのものは破棄しない。
        std::atomic<const RecordTable*> published[COLOR_NB]{nullptr, nullptr};
        std::optional<RecordTable> records[COLOR_NB];
        // 手数制限付き表は必要な区画だけ生成する。
        std::optional<DepthRecordTable> depth_records[COLOR_NB];
        // 空判定・先読みで読む published がロック操作で無効化されないよう、
        // mutex は隣接区画ともキャッシュラインを共有しない位置に置く。
        alignas(64) mutable std::mutex mutex;
    };

   public:
    static constexpr std::size_t planned_shards(std::size_t bytes, bool parallel) {
        // 並列表の索引は128バイトあたり1個。細分化しても各区画に4096個以上残す。
        return parallel && bytes / LargeShardCount >= 4096 * 128 ? LargeShardCount : ShardCount;
    }

    // 問題間で再利用するのは区画の管理領域とmutexだけ。
    // 表より長く生存させ、探索中に別の表から使用しない。
    class ShardStorage {
        friend class ConcurrentPositionRecordTable;
        std::unique_ptr<Shard[]> idle_;
        std::size_t count_ = 0;
       public:
        bool prepare(std::size_t bytes = 0, bool parallel = false) {
            const auto count = planned_shards(bytes, parallel);
            if (!idle_ || count != count_) {
                idle_.reset(new (std::nothrow) Shard[count]);
                count_ = count;
            }
            return bool(idle_);
        }
        void reset() { idle_.reset(); }
    };

    // OSLの非TBB版 DfpnTable::keyToIndex に対応する。
    static std::size_t shard_index(const HASH_KEY& board) {
        return (BoardSignatureHash{}(board) >> 24) & (ShardCount - 1);
    }

    // 区画数は表の生存中固定する。set_parallel()で同期方式を変更しても
    // 既存のレコードが別の区画に移ったように見えてはならない。
    explicit ConcurrentPositionRecordTable(BoundedArena& arena, bool parallel = false, bool single_shard = false)
        : arena_(arena), count_(single_shard ? 1 : planned_shards(arena.capacity(), parallel)),
          shards_(new (std::nothrow) Shard[count_]) {
        set_parallel(parallel);
    }
    ConcurrentPositionRecordTable(BoundedArena& arena, bool parallel, ShardStorage& storage)
        : arena_(arena), count_(planned_shards(arena.capacity(), parallel)), storage_(&storage) {
        if (storage.prepare(arena.capacity(), parallel)) shards_ = std::move(storage.idle_);
        set_parallel(parallel);
    }
    ~ConcurrentPositionRecordTable() {
        // RecordTableの破棄もarenaを使うので、mutexの解除より先に行う。
        if (storage_) {
            clear();
            storage_->idle_ = std::move(shards_);
        } else
            shards_.reset();
        arena_.set_shared_mutex(nullptr);
    }
    ConcurrentPositionRecordTable(const ConcurrentPositionRecordTable&) = delete;
    ConcurrentPositionRecordTable& operator=(const ConcurrentPositionRecordTable&) = delete;

    bool available() const { return bool(shards_) && arena_.capacity(); }
    bool parallel_enabled() const { return parallel_; }
    std::size_t arena_capacity() const { return arena_.capacity(); }
    // 全ワーカーの開始前、同じ進捗先を初期化した場合に現在値を再通知する。
    void refresh_arena_usage(const std::atomic<std::size_t>* observer) const {
        if (arena_.observes_usage(observer)) arena_.refresh_usage();
    }
    void set_parallel(bool enabled) {
        if (parallel_ != enabled) reset_collection();
        parallel_ = enabled;
        arena_.set_shared_mutex(enabled ? &arena_mutex_ : nullptr);
    }
    std::size_t size() const { return size_.load(std::memory_order_relaxed); }

    // 診断用。全ワーカーのjoin後に呼ぶ。通常の探索経路では走査しない。
    bool has_working() const {
        if (!shards_) return false;
        for (std::size_t i = 0; i < shard_count(); ++i) {
            const auto& shard = shards_[i];
            for (const auto& table : shard.records)
                if (table && table->has_working()) return true;
            for (const auto& table : shard.depth_records)
                if (table && table->has_working()) return true;
        }
        return false;
    }

    void prefetch_slot(const HASH_KEY& board, Color attacker) const {
        if (!valid(attacker)) return;
        const auto& shard = shard_for(board, attacker);
        if (const auto* t = shard.published[attacker].load(std::memory_order_acquire))
            t->prefetch_slot(board);
    }

    Record probe(const Position& pos, Color attacker) const {
        // 子局面と同じく、区画のロック中に記録と持駒優越の有無を取得する。
        // 保存手の合法性検査は手元の局面と取得済みの記録だけで行える。
        bool dominance_hit;
        auto record = probe(pos.board_key(), attacker, pos.hand_of(BLACK), pos.hand_of(WHITE), &dominance_hit);
        RecordTable::validate_probe_for(pos, record, dominance_hit, attacker);
        return record;
    }

    // 合流元の追跡など、実局面がない内部処理用。返された手を着手に使う場合は
    // 別途その局面で合法性を検査する。
    Record probe(const HASH_KEY& board, Color attacker, Hand black, Hand white, bool* dominance_hit = nullptr) const {
        if (dominance_hit) *dominance_hit = false;
        if (!valid(attacker)) return Record(black, white);
        auto& shard = shard_for(board, attacker);
        if (!parallel_) {
            const auto& table = shard.records[attacker];
            return table ? table->probe(board, black, white, dominance_hit) : Record(black, white);
        }
        const auto* published = shard.published[attacker].load(std::memory_order_acquire);
        if (!published || published->definitely_empty(board)) return Record(black, white);
        std::lock_guard<std::mutex> lock(shard.mutex);
        const auto& table = shard.records[attacker];
        return table ? table->probe(board, black, white, dominance_hit) : Record(black, white);
    }

    // 同じ持駒の更新・担当状態を取り出すための入口。返した指し手を使う際は
    // probe(Position, attacker)と同様、実局面で合法性を検査する。
    bool probe_exact(const HASH_KEY& board, Color attacker, Hand black, Hand white, Record& record) const {
        if (!valid(attacker)) return false;
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        const auto& table = shard.records[attacker];
        return table && table->probe_exact(board, black, white, record);
    }

    // 手数制限付きの記録。remainingを含めて完全一致する区画だけで持駒優越を調べる。
    Record probe_depth(const HASH_KEY& board, int remaining, Color attacker, Hand black, Hand white,
                       bool* dominance_hit = nullptr) const {
        if (dominance_hit) *dominance_hit = false;
        if (!valid(attacker) || remaining < 0) return Record(black, white);
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        const auto& table = shard.depth_records[attacker];
        return table ? table->probe(board, remaining, black, white, dominance_hit) : Record(black, white);
    }

    bool probe_exact_depth(const HASH_KEY& board, int remaining, Color attacker, Hand black, Hand white,
                           Record& record) const {
        if (!valid(attacker) || remaining < 0) return false;
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        const auto& table = shard.depth_records[attacker];
        return table && table->probe_exact(board, remaining, black, white, record);
    }

    bool contains_depth(const HASH_KEY& board, int remaining, Color attacker, Hand black) const {
        if (!valid(attacker) || remaining < 0) return false;
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        const auto& table = shard.depth_records[attacker];
        return table && table->contains(board, remaining, black);
    }

    Record find_proof_oracle_depth(const HASH_KEY& board, int remaining, Color attacker, Hand black, Hand white,
                                   Move last_move, Piece last_captured = PIECE_NB) const {
        if (!valid(attacker) || remaining < 0) return Record(black, white);
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        const auto& table = shard.depth_records[attacker];
        return table ? table->find_proof_oracle(board, remaining, black, white, last_move, last_captured)
                     : Record(black, white);
    }

    std::size_t estimate_node_count_depth(const HASH_KEY& board, int remaining, Color attacker, Hand black,
                                          bool dominance_max = false) const {
        if (!valid(attacker) || remaining < 0) return 0;
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        const auto& table = shard.depth_records[attacker];
        return table ? table->estimate_node_count(board, remaining, black, dominance_max) : 0;
    }

    bool update_predecessor_depth(const HASH_KEY& board, int remaining, Color attacker, Hand black, Move move,
                                  Piece captured, bool dag_terminal) {
        if (!valid(attacker) || remaining < 0) return false;
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        auto& table = shard.depth_records[attacker];
        return table && table->update_predecessor(board, remaining, black, move, captured, dag_terminal);
    }

    bool store_depth(const HASH_KEY& board, int remaining, Color attacker, const Record& value,
                     int leaving_worker = -1, Record* stored_value = nullptr) {
        if (!valid(attacker) || remaining < 0 || value.proof_disproof.is_loop_detection()
            || leaving_worker < -1 || leaving_worker >= 32) return false;
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        auto* table = get_depth_table(shard, attacker);
        if (!table) return false;
        const std::uint32_t leaving = leaving_worker < 0 ? 0 : std::uint32_t(1) << leaving_worker;
        bool inserted = false;
        if (!table->store_merged(board, remaining, value, parallel_, leaving, stored_value, &inserted)) return false;
        if (inserted) size_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool set_working_depth(const HASH_KEY& board, int remaining, Color attacker, Hand black, Hand white,
                           unsigned worker, bool working, const Record* initial = nullptr) {
        if (!valid(attacker) || remaining < 0 || worker >= 32) return false;
        if (initial && (initial->stands[BLACK] != black || initial->stands[WHITE] != white
                        || initial->proof_disproof.is_loop_detection())) return false;
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        if (!working && !shard.depth_records[attacker]) return false;
        auto* table = get_depth_table(shard, attacker);
        if (!table) return false;
        bool inserted = false;
        if (!table->set_working(board, remaining, black, white, std::uint32_t(1) << worker,
                                working, initial, &inserted)) return false;
        if (inserted) size_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // 本家の局面表を使う探索に必要な、同一盤面の記録・証明候補の照会。
    bool contains(const HASH_KEY& board, Color attacker, Hand black) const {
        if (!valid(attacker)) return false;
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        const auto& table = shard.records[attacker];
        return table && table->contains(board, black);
    }

    Record find_proof_oracle(const HASH_KEY& board, Color attacker, Hand black, Hand white, Move last_move,
                             Piece last_captured = PIECE_NB) const {
        if (!valid(attacker)) return Record(black, white);
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        const auto& table = shard.records[attacker];
        return table ? table->find_proof_oracle(board, black, white, last_move, last_captured) : Record(black, white);
    }

    std::size_t estimate_node_count(const HASH_KEY& board, Color attacker, Hand black,
                                    bool dominance_max = false) const {
        if (!valid(attacker)) return 0;
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        const auto& table = shard.records[attacker];
        return table ? table->estimate_node_count(board, black, dominance_max) : 0;
    }

    bool update_predecessor(const HASH_KEY& board, Color attacker, Hand black, Move move,
                            Piece captured, bool dag_terminal) {
        if (!valid(attacker)) return false;
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        auto& table = shard.records[attacker];
        return table && table->update_predecessor(board, black, move, captured, dag_terminal);
    }

    // 本家のstoreと同様、確定済み記録を古い未確定値で上書きしない。
    // 並列中の未確定記録は解決済み子・必要駒・DAG情報を統合する。
    // leaving_worker >= 0なら、記録の更新と担当解除を同じロック内で行う。
    bool store(const HASH_KEY& board, Color attacker, const Record& value, int leaving_worker = -1,
               Record* stored_value = nullptr) {
        if (!valid(attacker) || value.proof_disproof.is_loop_detection() || leaving_worker < -1
            || leaving_worker >= 32) return false;
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        auto* table = get_table(shard, attacker);
        if (!table) return false;
        const std::uint32_t leaving = leaving_worker < 0 ? 0 : std::uint32_t(1) << leaving_worker;
        bool inserted = false;
        if (!table->store_merged(board, value, parallel_, leaving, stored_value, &inserted)) return false;
        if (inserted) size_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // 本家のworking_threadsと同じbit集合。0～31のワーカーを区別する。
    bool set_working(const HASH_KEY& board, Color attacker, Hand black, Hand white, unsigned worker, bool working,
                     const Record* initial = nullptr, RecordList** pinned = nullptr) {
        if (!valid(attacker) || worker >= 32) return false;
        if (initial && (initial->stands[BLACK] != black || initial->stands[WHITE] != white
                        || initial->proof_disproof.is_loop_detection())) return false;
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        auto* table = get_table(shard, attacker);
        if (!table) return false;
        const std::uint32_t bit = std::uint32_t(1) << worker;
        bool inserted = false;
        if (!table->set_working(board, black, white, bit, working, initial, &inserted, pinned)) return false;
        if (inserted) size_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // setWorking後の全ての復帰経路で担当を解除する。表はguardより長く生存し、
    // guardが残る間はclearやset_parallelを行わず、同じ担当ビットを外部から解除しない。
    class WorkingGuard {
       public:
        WorkingGuard(ConcurrentPositionRecordTable& table, const HASH_KEY& board, Color attacker,
                     Hand black, Hand white, unsigned worker, const Record* initial = nullptr, int depth = -1)
            : table_(table), board_(board), attacker_(attacker), black_(black), white_(white), worker_(worker),
              depth_(depth),
              active_(table_.set_working(board_, attacker_, black_, white_, worker_, true, initial, &list_)) {}
        WorkingGuard(ConcurrentPositionRecordTable& table, const HASH_KEY& board, int remaining, Color attacker,
                     Hand black, Hand white, unsigned worker, const Record* initial = nullptr, int depth = -1)
            : table_(table), board_(board), attacker_(attacker), black_(black), white_(white), worker_(worker),
              depth_(depth), remaining_(remaining),
              active_(table_.set_working_depth(board_, remaining_, attacker_, black_, white_, worker_, true, initial)) {}
        ~WorkingGuard() {
            if (!active_) return;
            if (remaining_ >= 0) table_.set_working_depth(board_, remaining_, attacker_, black_, white_, worker_, false);
            else finish(nullptr);
        }
        WorkingGuard(const WorkingGuard&) = delete;
        WorkingGuard& operator=(const WorkingGuard&) = delete;
        bool active() const { return active_; }
        Color attacker() const { return attacker_; }
        int depth() const { return depth_; }
        int remaining() const { return remaining_; }

        // この担当局面で実際に読んだ合法手。成りと移動後の駒・先後も含めて照合する。
        void remember_played_move(Move move) { played_ = move; }
        bool played_move_matches(Move move) const { return played_.to_u32() == move.to_u32(); }

        // 結果の保存と担当解除は、他のワーカーから同時に見えるよう同じロックで行う。
        // 保存失敗時は担当を保持し、破棄時に解除する。
        bool store_and_leave(Record& value) {
            if (!active_ || value.stands[BLACK] != black_ || value.stands[WHITE] != white_) return false;
            const bool stored = remaining_ >= 0
                ? table_.store_depth(board_, remaining_, attacker_, value, static_cast<int>(worker_), &value)
                : finish(&value);
            if (!stored) return false;
            active_ = false;
            return true;
        }

       private:
        // 担当ビットが立っている間はGCが盤面を削除しない。持駒別の記録は
        // GCでリスト内を移動するので、区画をロックしてから毎回照合する。
        bool finish(Record* value) {
            auto& shard = table_.shard_for(board_, attacker_);
            std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
            if (table_.parallel_) lock.lock();
            const auto bit = std::uint32_t(1) << worker_;
            if (!value)
                return list_->set_working(black_, white_, bit, false, nullptr, &table_.arena_, nullptr);
            return list_->store_merged(*value, table_.parallel_, bit, value, &table_.arena_, nullptr);
        }
        ConcurrentPositionRecordTable& table_;
        RecordList* list_ = nullptr;
        HASH_KEY board_;
        Color attacker_;
        Hand black_, white_;
        unsigned worker_;
        int depth_;
        int remaining_ = -1;
        Move played_ = Move::none();
        bool active_;
    };

    // ワーカーごとに同じ全区画を走査しない。確定済み記録だけで閾値を
    // 超えても、次の通常GCまでは新しい記録が一定数増えるのを待つ。
    // 確保失敗時は進行中のGCを待ち、その結果を使って再試行する。
    std::size_t collect_if_due(std::size_t threshold, std::size_t trigger, bool force, bool full = false) {
        if (!force && size() < next_gc_.load(std::memory_order_relaxed)) return 0;
        std::unique_lock<std::mutex> lock(gc_mutex_, std::try_to_lock);
        if (!lock) {
            if (!force) return 0;
            lock.lock();
            // 先行した部分GCで空きが足りない場合は、次の区画を回収する。
            if (!full && has_retry_space()) return 0;
        }
        if (!force && (size() <= trigger || size() < next_gc_.load(std::memory_order_relaxed)))
            return 0;
        if (!available()) return 0;

        // 局面表は全区画でarenaを共有する。連続領域ではなく、容量比で
        // 約64MiBに相当する区画数を巡回する。小さな表・単独探索は全走査。
        const auto count = shard_count();
        constexpr std::uint64_t BatchBytes = 64ULL << 20;
        const auto batch = parallel_ ? std::clamp<std::size_t>(BatchBytes * count / arena_.capacity(), 1, count)
                                     : count;
        // 大きな並列表では、持駒違いの記録が多いと件数だけが先に閾値に達する。
        // 使用量が半分未満なら通常GCを1区画群分延期する。確保失敗時は必ず回収する。
        if (!force && parallel_ && count_ == LargeShardCount) {
            std::lock_guard<std::mutex> guard(arena_mutex_);
            if (arena_.used() < arena_.capacity() / 2) {
                next_gc_.store(size() + std::max<std::size_t>(1, trigger / 4 / count * batch),
                               std::memory_order_relaxed);
                return 0;
            }
        }
        const auto cutoff = force ? std::max(threshold, pressure_threshold_) : threshold;
        // 通常GCが間に入っても強制GCの一巡判定がずれないようにする。
        auto& cursor = force ? pressure_cursor_ : cursor_;
        std::size_t removed = 0, scanned = 0;
        do {
            const auto step = std::min({batch, count - scanned, count - cursor});
            const auto freed = collect_shards(cutoff, cursor, step);
            cursor = (cursor + step) % count;
            scanned += step;
            removed += freed;

            // 1区画群だけでは偏りが大きい。強制GCで実際に一巡したときの
            // 回収量でのみ次回の閾値を決める。確定・探索中の記録は常に保護する。
            if (force && threshold) {
                pressure_removed_ += freed;
                if (!cursor) {
                    if (pressure_removed_ < std::max<std::size_t>(1, trigger / 8))
                        pressure_threshold_ = cutoff + std::min(cutoff, std::numeric_limits<std::size_t>::max() - cutoff);
                    pressure_removed_ = 0;
                }
            }
            if (!force || scanned == count) break;
            // 削除件数だけでは共有arenaの空きを保証できない。区画ロックを
            // 解放してから、再試行するワーカー群のための空きを確認する。
            if (!full && removed && has_retry_space()) break;
        } while (scanned < count);

        // 一巡あたりの登録件数は全走査時と同じにする。
        const auto growth = trigger / (parallel_ ? 4 : 8);
        const auto interval = growth / count * scanned + growth % count * scanned / count;
        next_gc_.store(size() + std::max<std::size_t>(1, interval), std::memory_order_relaxed);
        return removed;
    }

    std::size_t collect(std::size_t threshold) {
        return available() ? collect_shards(threshold, 0, shard_count()) : 0;
    }

    void clear() {
        if (!shards_) return;
        for (std::size_t i = 0; i < shard_count(); ++i) {
            for (auto& ptr : shards_[i].published) ptr.store(nullptr, std::memory_order_relaxed);
            for (auto& table : shards_[i].records) table.reset();
            for (auto& table : shards_[i].depth_records) table.reset();
        }
        size_.store(0, std::memory_order_relaxed);
        reset_collection();
    }

   private:
    // 最大32ワーカーが同時に再試行する場合の目安。連続領域の確保は
    // 呼び出し側で再試行する。区画ロックを保持したまま呼び出さない。
    bool has_retry_space() {
        std::lock_guard<std::mutex> guard(arena_mutex_);
        return arena_.capacity() - arena_.used() >= 64 * 1024;
    }

    void reset_collection() {
        next_gc_.store(0, std::memory_order_relaxed);
        cursor_ = pressure_cursor_ = pressure_removed_ = pressure_threshold_ = 0;
    }

    std::size_t collect_shards(std::size_t threshold, std::size_t start, std::size_t count) {
        std::size_t removed = 0;
        for (std::size_t i = 0; i < count; ++i) {
            auto& shard = shards_[start + i];
            std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
            if (parallel_) lock.lock();
            for (auto& table : shard.records) if (table) removed += table->collect(threshold);
            for (auto& table : shard.depth_records) if (table) removed += table->collect(threshold);
        }
        size_.fetch_sub(removed, std::memory_order_relaxed);
        return removed;
    }

    std::size_t shard_count() const { return count_; }
    bool valid(Color attacker) const { return available() && (attacker == BLACK || attacker == WHITE); }
    Shard& shard_for(const HASH_KEY& board, Color attacker) const {
        if (count_ == 1) return shards_[0];
        // 攻方別の記録は各区画内で分離する。区画は本家と同様、盤面署名で選ぶ。
        (void) attacker;
        return shards_[count_ == LargeShardCount ? BoardSignatureHash{}(board) >> 21 : shard_index(board)];
    }
    RecordTable* get_table(Shard& shard, Color attacker) {
        auto& table = shard.records[attacker];
        if (!table) {
            table.emplace(attacker, &arena_, search_bucket_limit(arena_.capacity() / shard_count(), parallel_));
            // 索引の確保に失敗した表は公開しない。GC後に同じ区画で再試行できるようにする。
            if (!table->has_index()) {
                table.reset();
                return nullptr;
            }
            shard.published[attacker].store(&*table, std::memory_order_release);
        }
        return &*table;
    }

    DepthRecordTable* get_depth_table(Shard& shard, Color attacker) {
        auto& table = shard.depth_records[attacker];
        if (!table) {
            table.emplace(attacker, arena_, (arena_.capacity() / shard_count() / 128) | 1);
            if (!table->has_index()) {
                table.reset();
                return nullptr;
            }
        }
        return &*table;
    }

    BoundedArena& arena_;
    const std::size_t count_;
    std::unique_ptr<Shard[]> shards_;
    ShardStorage* storage_ = nullptr;
    bool parallel_ = false;
    alignas(64) std::mutex arena_mutex_;
    std::mutex gc_mutex_;
    std::size_t cursor_ = 0, pressure_cursor_ = 0, pressure_removed_ = 0, pressure_threshold_ = 0;
    std::atomic<std::size_t> next_gc_{0};
    // Record insertions update this across shards. Keep those updates off the
    // cache line used by the shared arena lock.
    alignas(64) std::atomic<std::size_t> size_{0};
};

// 探索中は攻方が一定なので、攻方別の表として子局面の照会に渡す。
class SharedPositionRecordView {
   public:
    SharedPositionRecordView(ConcurrentPositionRecordTable& table, Color attacker)
        : table_(table), attacker_(attacker) {}

    // 同期を無効にした表は、呼び出し側が単独使用を保証する。
    bool parallel_enabled() const { return table_.parallel_enabled(); }

    // rootはこのビューの生存中、探索と取り消しを行う同一のPosition。
    // この設定を使うのは、残り手数付きの呼び出しがすべて対応した探索に限る。
    void set_depth_scope(const Position& root, int depth_limit, bool exact_hands = false) {
        root_ = &root;
        root_ply_ = root.game_ply();
        depth_limit_ = depth_limit;
        exact_hands_ = exact_hands;
    }
    void prefetch_slot(const HASH_KEY& board) const { table_.prefetch_slot(board, attacker_); }
    bool depth_scoped() const { return root_ != nullptr; }
    int remaining(const Position& pos) const {
        if (!root_ || &pos != root_ || depth_limit_ < 0 || depth_limit_ >= MAX_PLY) return -1;
        const auto elapsed = std::int64_t(pos.game_ply()) - root_ply_;
        return elapsed >= 0 && elapsed <= depth_limit_ ? depth_limit_ - int(elapsed) : -1;
    }
    // 完全一致の反証は優越を使う表に混ぜない。担当・通知も同じキーを使う。
    int storage_remaining(const Position& pos) const { return storage_depth(remaining(pos)); }

    Record probe(const Position& pos) const {
        if (!depth_scoped()) return table_.probe(pos, attacker_);
        bool dominance = false;
        auto record = scoped_probe(pos.board_key(), remaining(pos), pos.hand_of(BLACK),
                                   pos.hand_of(WHITE), &dominance);
        validate_probe(pos, record, dominance);
        return record;
    }
    Record probe(const HASH_KEY& board, Hand black, Hand white, bool* dominance_hit = nullptr) const {
        if (!depth_scoped()) return table_.probe(board, attacker_, black, white, dominance_hit);
        return scoped_probe(board, current_logical_remaining(board), black, white, dominance_hit);
    }
    Record probe_child(const Position& parent, const HASH_KEY& board, Hand black, Hand white,
                       bool* dominance_hit = nullptr) const {
        if (!depth_scoped()) return table_.probe(board, attacker_, black, white, dominance_hit);
        const int left = remaining(parent);
        return scoped_probe(board, left > 0 ? left - 1 : -1, black, white, dominance_hit);
    }
    void validate_probe(const Position& pos, Record& record, bool dominance_hit) const {
        RecordTable::validate_probe_for(pos, record, dominance_hit, attacker_);
    }
    bool probe_exact(const HASH_KEY& board, Hand black, Hand white, Record& record) const {
        return depth_scoped() ? table_.probe_exact_depth(board, current_remaining(board), attacker_, black, white, record)
                              : table_.probe_exact(board, attacker_, black, white, record);
    }
    bool store(const HASH_KEY& board, const Record& record, int leaving_worker = -1) {
        return depth_scoped() ? table_.store_depth(board, current_remaining(board), attacker_, record, leaving_worker)
                              : table_.store(board, attacker_, record, leaving_worker);
    }
    bool contains(const HASH_KEY& board, Hand black) const {
        // これらの補助APIは先手持駒しか受け取らず、完全一致を確認できない。
        if (depth_scoped() && exact_hands_) return false;
        return depth_scoped() ? table_.contains_depth(board, current_remaining(board), attacker_, black)
                              : table_.contains(board, attacker_, black);
    }
    bool update_predecessor(const HASH_KEY& board, Hand black, Move move, Piece captured, bool dag_terminal) {
        if (depth_scoped() && exact_hands_) return false;
        return depth_scoped() ? table_.update_predecessor_depth(board, current_remaining(board), attacker_, black,
                                                                move, captured, dag_terminal)
                              : table_.update_predecessor(board, attacker_, black, move, captured, dag_terminal);
    }
    Record find_proof_oracle(const HASH_KEY& board, Hand black, Hand white, Move last_move,
                             Piece last_captured = PIECE_NB) const {
        // オラクルは異なる持駒から証明を流用するため、完全一致のみの設定では使えない。
        if (depth_scoped() && exact_hands_) return Record(black, white);
        return depth_scoped() ? table_.find_proof_oracle_depth(board, current_remaining(board), attacker_, black,
                                                               white, last_move, last_captured)
                              : table_.find_proof_oracle(board, attacker_, black, white, last_move, last_captured);
    }
    std::size_t estimate_node_count(const HASH_KEY& board, Hand black, bool dominance_max = false) const {
        if (depth_scoped() && exact_hands_) return 0;
        return depth_scoped() ? table_.estimate_node_count_depth(board, current_remaining(board), attacker_, black,
                                                                 dominance_max)
                              : table_.estimate_node_count(board, attacker_, black, dominance_max);
    }
    // GCは共有表全体に対して行う。探索中の記録と確定済みの記録は回収しない。
    std::size_t size() const { return table_.size(); }
    std::size_t collect(std::size_t threshold) { return table_.collect(threshold); }
    std::size_t collect_if_due(std::size_t threshold, std::size_t trigger, bool force) {
        return table_.collect_if_due(threshold, trigger, force);
    }

   private:
    Record scoped_probe(const HASH_KEY& board, int remaining, Hand black, Hand white, bool* dominance_hit) const {
        if (!exact_hands_) return table_.probe_depth(board, remaining, attacker_, black, white, dominance_hit);
        if (dominance_hit) *dominance_hit = false;
        Record result(black, white);
        table_.probe_exact_depth(board, storage_depth(remaining), attacker_, black, white, result);
        return result;
    }
    int storage_depth(int remaining) const { return remaining < 0 ? -1 : remaining + (exact_hands_ ? MAX_PLY : 0); }
    int current_logical_remaining(const HASH_KEY& board) const {
        return root_ && root_->board_key() == board ? remaining(*root_) : -1;
    }
    // 盤面だけの照会では、現在局面と違うキーの残り手数を推定しない。
    int current_remaining(const HASH_KEY& board) const {
        return storage_depth(current_logical_remaining(board));
    }
    ConcurrentPositionRecordTable& table_;
    Color attacker_;
    const Position* root_ = nullptr;
    std::int64_t root_ply_ = 0;
    int depth_limit_ = 0;
    bool exact_hands_ = false;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_CONCURRENT_POSITION_RECORD_TABLE_H_INCLUDED
