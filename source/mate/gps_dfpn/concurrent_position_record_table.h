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
#include <memory>
#include <mutex>
#include <new>
#include <optional>

#include "proof_pieces.h"
#include "record_table.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 再開通知は同じ根を探索するワーカー群ごとに所有する。局面表とは寿命を分ける。
class PositionRestartSignals {
   public:
    // boardには手番を含む。駒の総数は表の寿命中固定されるため、持駒は先手分で識別する。
    struct RestartKey {
        HASH_KEY board;
        Hand black;
        Color attacker;
        bool operator==(const RestartKey& other) const {
            return board == other.board && black == other.black && attacker == other.attacker;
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
            }
        }
    }
    std::optional<RestartSignal> restart_pending(unsigned worker) const {
        if (worker >= restart_slots_.size()) return std::nullopt;
        auto& slot = restart_slots_[worker];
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
        return true;
    }
    void clear() {
        for (auto& slot : restart_slots_) {
            std::lock_guard<std::mutex> lock(slot.mutex);
            slot.pending.reset();
        }
    }
   private:
    struct RestartSlot {
        mutable std::mutex mutex;
        std::optional<RestartSignal> pending;
        std::uint64_t sequence = 0;
    };
    mutable std::array<RestartSlot, 32> restart_slots_{};
};

// 本家と同じく盤面・手番を索引にし、同じ盤面の持駒別Recordをリストに持つ。
// 循環や経路依存の結果はPathTable側で管理し、この表に保存しない。
// 同じ駒総数の探索だけで表を共有する。異なる駒総数の局面ではclear()が必要。
// arenaはこの表より長く生存し、この表だけが共有mutexを設定する。
// parallelの切り替え・clear・破棄は、全ワーカーが停止した後に行う。
class ConcurrentPositionRecordTable {
    static constexpr std::size_t ShardCount = 8192;
    struct Shard {
        mutable std::mutex mutex;
        std::optional<RecordTable> records[COLOR_NB];
    };

   public:
    explicit ConcurrentPositionRecordTable(BoundedArena& arena, bool parallel = false)
        : arena_(arena), shards_(new (std::nothrow) Shard[ShardCount]) {
        set_parallel(parallel);
    }
    ~ConcurrentPositionRecordTable() {
        // RecordTableの破棄もarenaを使うので、mutexの解除より先に行う。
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
        parallel_ = enabled;
        arena_.set_shared_mutex(enabled ? &arena_mutex_ : nullptr);
    }
    std::size_t size() const { return size_.load(std::memory_order_relaxed); }

    // 診断用。全ワーカーのjoin後に呼ぶ。通常の探索経路では走査しない。
    bool has_working() const {
        if (!shards_) return false;
        for (std::size_t i = 0; i < ShardCount; ++i) {
            const auto& shard = shards_[i];
            for (const auto& table : shard.records)
                if (table && table->has_working()) return true;
        }
        return false;
    }

    Record probe(const Position& pos, Color attacker) const {
        Record empty(pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (!valid(attacker)) return empty;
        auto& shard = shard_for(pos.board_key(), attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        const auto& table = shard.records[attacker];
        return table ? table->probe(pos) : empty;
    }

    // 合流元の追跡など、実局面がない内部処理用。返された手を着手に使う場合は
    // 別途その局面で合法性を検査する。
    Record probe(const HASH_KEY& board, Color attacker, Hand black, Hand white, bool* dominance_hit = nullptr) const {
        if (dominance_hit) *dominance_hit = false;
        if (!valid(attacker)) return Record(black, white);
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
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
        auto& table = get_table(shard, attacker);
        Record previous;
        const bool found = table.probe_exact(board, value.stands[BLACK], value.stands[WHITE], previous);
        const std::uint32_t leaving = leaving_worker < 0 ? 0 : std::uint32_t(1) << leaving_worker;
        if (found && previous.proof_disproof.is_final()) {
            if (leaving) {
                previous.working_threads &= ~leaving;
                if (!table.store(board, previous)) return false;
            }
            if (stored_value) *stored_value = previous;
            return true;
        }
        Record merged = value;
        if (found) {
            merged.working_threads = previous.working_threads & ~leaving;
            if (parallel_ && !value.proof_disproof.is_final()) {
                merged.min_pdp = std::min(merged.min_pdp, previous.min_pdp);
                merged.pieces_candidate = max_pieces(merged.pieces_candidate, previous.pieces_candidate);
                merged.solved.merge_from(previous.solved);
                merged.dag_moves.merge_from(previous.dag_moves);
                merged.false_branch |= previous.false_branch;
                // 他ワーカーが全幅へ移行した状態を、古い部分幅の記録で戻さない。
                merged.need_full_width = std::max(merged.need_full_width, previous.need_full_width);
            }
        } else merged.working_threads &= ~leaving;
        if (!table.store(board, merged)) return false;
        if (!found) size_.fetch_add(1, std::memory_order_relaxed);
        if (stored_value) *stored_value = merged;
        return true;
    }

    // 本家のworking_threadsと同じbit集合。0～31のワーカーを区別する。
    bool set_working(const HASH_KEY& board, Color attacker, Hand black, Hand white, unsigned worker, bool working,
                     const Record* initial = nullptr) {
        if (!valid(attacker) || worker >= 32) return false;
        if (initial && (initial->stands[BLACK] != black || initial->stands[WHITE] != white
                        || initial->proof_disproof.is_loop_detection())) return false;
        auto& shard = shard_for(board, attacker);
        std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
        if (parallel_) lock.lock();
        auto& table = get_table(shard, attacker);
        Record record(black, white);
        const bool found = table.probe_exact(board, black, white, record);
        if (!found && !working) return false;
        // 本家のsetWorkingは、未登録の場合に呼び出し元の局面記録を登録する。
        if (!found && initial) record = *initial;
        const std::uint32_t bit = std::uint32_t(1) << worker;
        if (working ? bool(record.working_threads & bit) : !(record.working_threads & bit)) return false;
        if (working) record.working_threads |= bit;
        else record.working_threads &= ~bit;
        if (!table.store(board, record)) return false;
        if (!found) size_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // setWorking後の全ての復帰経路で担当を解除する。表はguardより長く生存し、
    // guardが残る間はclearやset_parallelを行わない。
    class WorkingGuard {
       public:
        WorkingGuard(ConcurrentPositionRecordTable& table, const HASH_KEY& board, Color attacker,
                     Hand black, Hand white, unsigned worker, const Record* initial = nullptr, int depth = -1)
            : table_(table), board_(board), attacker_(attacker), black_(black), white_(white), worker_(worker),
              depth_(depth),
              active_(table_.set_working(board_, attacker_, black_, white_, worker_, true, initial)) {}
        ~WorkingGuard() { if (active_) table_.set_working(board_, attacker_, black_, white_, worker_, false); }
        WorkingGuard(const WorkingGuard&) = delete;
        WorkingGuard& operator=(const WorkingGuard&) = delete;
        bool active() const { return active_; }
        Color attacker() const { return attacker_; }
        int depth() const { return depth_; }

        // 結果の保存と担当解除は、他のワーカーから同時に見えるよう同じロックで行う。
        // 保存失敗時は担当を保持し、破棄時に解除する。
        bool store_and_leave(Record& value) {
            if (!active_ || value.stands[BLACK] != black_ || value.stands[WHITE] != white_
                || !table_.store(board_, attacker_, value, static_cast<int>(worker_), &value)) return false;
            active_ = false;
            return true;
        }

       private:
        ConcurrentPositionRecordTable& table_;
        HASH_KEY board_;
        Color attacker_;
        Hand black_, white_;
        unsigned worker_;
        int depth_;
        bool active_;
    };

    std::size_t collect(std::size_t threshold) {
        if (!available()) return 0;
        std::size_t removed = 0;
        for (std::size_t i = 0; i < ShardCount; ++i) {
            auto& shard = shards_[i];
            std::unique_lock<std::mutex> lock(shard.mutex, std::defer_lock);
            if (parallel_) lock.lock();
            for (auto& table : shard.records) if (table) removed += table->collect(threshold);
        }
        size_.fetch_sub(removed, std::memory_order_relaxed);
        return removed;
    }

    void clear() {
        if (!shards_) return;
        for (std::size_t i = 0; i < ShardCount; ++i)
            for (auto& table : shards_[i].records) table.reset();
        size_.store(0, std::memory_order_relaxed);
    }

   private:
    bool valid(Color attacker) const { return available() && (attacker == BLACK || attacker == WHITE); }
    Shard& shard_for(const HASH_KEY& board, Color attacker) const {
        const u64 key = static_cast<u64>(board) ^ (attacker == WHITE ? 0x9e3779b97f4a7c15ULL : 0);
        return shards_[std::hash<u64>{}(key ^ (key >> 32)) & (ShardCount - 1)];
    }
    RecordTable& get_table(Shard& shard, Color attacker) {
        auto& table = shard.records[attacker];
        if (!table) table.emplace(attacker, &arena_, 1);
        return *table;
    }

    BoundedArena& arena_;
    std::unique_ptr<Shard[]> shards_;
    std::mutex arena_mutex_;
    std::atomic<std::size_t> size_{0};
    bool parallel_ = false;
};

// 探索中は攻方が一定なので、攻方別の表として子局面の照会に渡す。
class SharedPositionRecordView {
   public:
    SharedPositionRecordView(ConcurrentPositionRecordTable& table, Color attacker)
        : table_(table), attacker_(attacker) {}

    Record probe(const Position& pos) const { return table_.probe(pos, attacker_); }
    Record probe(const HASH_KEY& board, Hand black, Hand white, bool* dominance_hit = nullptr) const {
        return table_.probe(board, attacker_, black, white, dominance_hit);
    }
    Record validate_probe(const Position& pos, Record record, bool dominance_hit) const {
        return RecordTable::validate_probe_for(pos, std::move(record), dominance_hit, attacker_);
    }
    bool probe_exact(const HASH_KEY& board, Hand black, Hand white, Record& record) const {
        return table_.probe_exact(board, attacker_, black, white, record);
    }
    bool store(const HASH_KEY& board, const Record& record, int leaving_worker = -1) {
        return table_.store(board, attacker_, record, leaving_worker);
    }
    bool contains(const HASH_KEY& board, Hand black) const { return table_.contains(board, attacker_, black); }
    bool update_predecessor(const HASH_KEY& board, Hand black, Move move, Piece captured, bool dag_terminal) {
        return table_.update_predecessor(board, attacker_, black, move, captured, dag_terminal);
    }
    Record find_proof_oracle(const HASH_KEY& board, Hand black, Hand white, Move last_move,
                             Piece last_captured = PIECE_NB) const {
        return table_.find_proof_oracle(board, attacker_, black, white, last_move, last_captured);
    }
    std::size_t estimate_node_count(const HASH_KEY& board, Hand black, bool dominance_max = false) const {
        return table_.estimate_node_count(board, attacker_, black, dominance_max);
    }
    // GCは共有表全体に対して行う。探索中の記録と確定済みの記録は回収しない。
    std::size_t size() const { return table_.size(); }
    std::size_t collect(std::size_t threshold) { return table_.collect(threshold); }

   private:
    ConcurrentPositionRecordTable& table_;
    Color attacker_;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_CONCURRENT_POSITION_RECORD_TABLE_H_INCLUDED
