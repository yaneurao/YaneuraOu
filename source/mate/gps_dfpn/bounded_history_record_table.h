// Exact-history record storage in a caller-owned bounded arena.
#ifndef GPS_DFPN_BOUNDED_HISTORY_RECORD_TABLE_H_INCLUDED
#define GPS_DFPN_BOUNDED_HISTORY_RECORD_TABLE_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <limits>
#include <new>
#include <mutex>
#include <type_traits>
#include <utility>

#include "bounded_arena.h"
#include "history_record_table.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 記録、完全照合時の履歴と拡張マスクの所有領域はarena内。取得先Recordと照合元履歴はarena外。
// digest指定時は履歴コピーを保存せず、128-bit経路識別値を照合する（hash衝突はあり得る）。
// arenaは表より長く生存し、単一スレッドで使用する。別経路・持駒優越では共有しない。
class BoundedHistoryRecordTable {
    friend class ConcurrentHistoryRecordTable;
    // 通常の記録は値だけを保存する。拡張マスクは別領域、持駒は照合済み局面から復元する。
    struct StoredRecord {
        ProofDisproof proof_disproof;
        std::uint64_t solved = 0, dag_moves = 0;
        Move best_move = Move::none();
        Hand pieces = HAND_ZERO;
        std::uint32_t node_count = 0;
        Hand pieces_candidate = HAND_ZERO;
        std::uint32_t min_pdp = ProofDisproof::PROOF_MAX;
        RecordBase::PiecesType pieces_type = RecordBase::PiecesType::Unset;
        std::uint8_t need_full_width = 0;
        bool false_branch = false, dag_terminal = false;
        void assign(const Record& r) {
            proof_disproof = r.proof_disproof; solved = r.solved.low_bits(); dag_moves = r.dag_moves.low_bits();
            best_move = r.best_move; pieces = r.pieces; node_count = r.node_count;
            pieces_candidate = r.pieces_candidate; min_pdp = r.min_pdp;
            pieces_type = r.pieces_type; need_full_width = r.need_full_width;
            false_branch = r.false_branch; dag_terminal = r.dag_terminal;
        }
        void restore(Record& r, Hand black, Hand white) const {
            r = Record(black, white);
            r.proof_disproof = proof_disproof; r.solved = solved; r.dag_moves = dag_moves;
            r.best_move = best_move; r.pieces = pieces; r.node_count = node_count;
            r.pieces_candidate = pieces_candidate; r.min_pdp = min_pdp;
            r.pieces_type = pieces_type; r.need_full_width = need_full_width;
            r.false_branch = false_branch; r.dag_terminal = dag_terminal;
        }
    };
    // 完全履歴、64手超のマスク、または初期値以外の補助項目がある場合だけ確保する。
    struct ExtraData {
        ExactHistoryPosition* history = nullptr;
        ChildMask::Extra* solved = nullptr;
        ChildMask::Extra* dag = nullptr;
        std::uint32_t tried_oracle = 0;
        Move last_move = Move::none();
        Square last_to = SQ_NB;
        Piece last_captured = PIECE_NB;
        static bool needed(const Record& r) {
            return r.tried_oracle != 0 || r.last_move != Move::none()
                || r.last_to != SQ_NB || r.last_captured != PIECE_NB;
        }
        void assign_record(const Record& r) {
            tried_oracle = r.tried_oracle; last_move = r.last_move;
            last_to = r.last_to; last_captured = r.last_captured;
        }
        void restore_record(Record& r) const {
            r.tried_oracle = tried_oracle; r.last_move = last_move;
            r.last_to = last_to; r.last_captured = last_captured;
        }
    };
    struct Entry {
        Entry* next = nullptr;
        ExtraData* extra = nullptr;
        std::size_t history_size = 0;
        HistoryDigest digest{};
        Color turn = BLACK; // 履歴識別値が衝突しても、先後の手を取り違えない。
        Color attacker = BLACK;
        int remaining = 0, game_ply = 0;
        Move last_move = Move::none();
        Piece captured = PIECE_NB;
        StoredRecord record;
        bool uses_digest() const { return !extra || !extra->history; }
    };
    static_assert(alignof(Entry) <= BoundedArena::allocation_alignment());
    static_assert(alignof(ExactHistoryPosition) <= BoundedArena::allocation_alignment());
    static_assert(alignof(ChildMask::Extra) <= BoundedArena::allocation_alignment());
    static_assert(std::is_trivially_destructible_v<ExactHistoryPosition>);

   public:
    class EntryPool {
        struct Block { Block* next; unsigned used, capacity; };
        struct Slot { Block* owner; alignas(Entry) unsigned char data[sizeof(Entry)]; };
        struct FreeSlot { FreeSlot* next; };
        static constexpr std::size_t offset = (sizeof(Block) + alignof(Slot) - 1) / alignof(Slot) * alignof(Slot);
        static Slot* slot_of(void* p) { return reinterpret_cast<Slot*>(static_cast<unsigned char*>(p) - offsetof(Slot, data)); }
       public:
        explicit EntryPool(BoundedArena& arena) : arena_(arena) {}
        ~EntryPool() { while (blocks_) { Block* b = blocks_; blocks_ = b->next; arena_.release(b); } }
        // ワーカーがアクセスしていないときに切り替える。
        void set_shared(bool enabled) { shared_ = enabled; }
        void* allocate() {
            std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
            if (shared_) lock.lock();
            if (!free_) {
                unsigned count = next_count_;
                void* mem = arena_.allocate(offset + count * sizeof(Slot));
                if (!mem && count > 1) { count = 1; mem = arena_.allocate(offset + sizeof(Slot)); }
                if (!mem) return nullptr;
                auto* block = ::new (mem) Block{blocks_, 0, count};
                blocks_ = block;
                auto* first = reinterpret_cast<unsigned char*>(mem) + offset;
                for (unsigned i = 0; i < count; ++i) {
                    auto* slot = ::new (first + i * sizeof(Slot)) Slot;
                    slot->owner = block;
                    free_ = ::new (slot->data) FreeSlot{free_};
                }
                if (count == next_count_ && next_count_ < 64) next_count_ *= 2;
            }
            FreeSlot* result = free_; free_ = result->next;
            ++slot_of(result)->owner->used;
            return result;
        }
        void release(void* ptr) {
            std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
            if (shared_) lock.lock();
            --slot_of(ptr)->owner->used;
            free_ = ::new (ptr) FreeSlot{free_};
        }
        // 確保失敗時に呼ぶ。使用中の枠があるブロックは返却しない。
        void trim() {
            std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
            if (shared_) lock.lock();
            FreeSlot** link = &free_;
            while (*link) {
                FreeSlot* slot = *link;
                if (!slot_of(slot)->owner->used) *link = slot->next;
                else link = &slot->next;
            }
            Block** block_link = &blocks_;
            while (*block_link) {
                Block* block = *block_link;
                if (!block->used) { *block_link = block->next; arena_.release(block); }
                else block_link = &block->next;
            }
        }
       private:
        BoundedArena& arena_;
        std::mutex mutex_;
        Block* blocks_ = nullptr;
        FreeSlot* free_ = nullptr;
        unsigned next_count_ = 1;
        bool shared_ = false;
    };
    using Context = HistoryRecordTable::Context;
    // 索引の領域もarena内。領域の1/8を超える場合や確保できない場合は線形走査に戻す。
    BoundedHistoryRecordTable(BoundedArena& arena, std::size_t max_entries, std::size_t max_history,
                              std::size_t index_slots = 0, EntryPool* pool = nullptr)
        : arena_(arena), max_entries_(max_entries), max_history_(max_history), pool_(pool) {
        if (max_entries && index_slots && index_slots <= std::numeric_limits<std::size_t>::max() / sizeof(Entry*)
            && index_slots * sizeof(Entry*) <= arena_.capacity() / 8)
        {
            buckets_ = static_cast<Entry**>(arena_.allocate(index_slots * sizeof(Entry*)));
            if (buckets_)
            {
                bucket_count_ = index_slots;
                for (std::size_t i = 0; i < bucket_count_; ++i) ::new (static_cast<void*>(buckets_ + i)) Entry*(nullptr);
            }
        }
    }
    ~BoundedHistoryRecordTable() { clear(); arena_.release(buckets_); }
    BoundedHistoryRecordTable(const BoundedHistoryRecordTable&) = delete;
    BoundedHistoryRecordTable& operator=(const BoundedHistoryRecordTable&) = delete;

    bool can_store(const Context& context, const Record& record) const {
        return valid(context) && !record.proof_disproof.is_loop_detection() && !record.working_threads
            && record.stands[BLACK] == context.history.back().black
            && record.stands[WHITE] == context.history.back().white;
    }
    bool store(const Context& context, const Record& record) {
        if (!can_store(context, record)) return false;
        return store_found(context, record, find(context));
    }

   private:
    // existingは同じ表・contextで検索済みの値。呼び出し中に表を変更しない。
    bool store_found(const Context& context, const Record& record, Entry* existing) {
        if (!existing && size_ >= max_entries_) return false;
        // 更新に失敗しても元の記録を保持するため、新しい拡張マスクを先に確保する。
        ChildMask::Extra* solved = copy_extra(record.solved.extended_words());
        if (record.solved.extended_words() && !solved) return false;
        ChildMask::Extra* dag = copy_extra(record.dag_moves.extended_words());
        if (record.dag_moves.extended_words() && !dag) { arena_.release(solved); return false; }
        if (existing)
        {
            ExtraData* extra = existing->extra;
            if (!extra && (solved || dag || ExtraData::needed(record))) {
                void* memory = allocate_aux(sizeof(ExtraData));
                if (!memory) { arena_.release(solved); arena_.release(dag); return false; }
                extra = ::new (memory) ExtraData;
            }
            if (extra) {
                arena_.release(extra->solved);
                arena_.release(extra->dag);
                extra->solved = solved;
                extra->dag = dag;
                extra->assign_record(record);
                if (!extra->history && !solved && !dag && !ExtraData::needed(record)) {
                    arena_.release(extra); extra = nullptr;
                }
            }
            existing->extra = extra;
            existing->record.assign(record);
            return true;
        }
        void* entryMemory = pool_ ? pool_->allocate() : arena_.allocate(sizeof(Entry));
        if (!entryMemory) { arena_.release(solved); arena_.release(dag); return false; }
        if (context.history.size() > std::numeric_limits<std::size_t>::max() / sizeof(ExactHistoryPosition))
        {
            release_entry_memory(entryMemory); arena_.release(solved); arena_.release(dag); return false;
        }
        ExactHistoryPosition* history = nullptr;
        if (!context.digest) {
            history = static_cast<ExactHistoryPosition*>(allocate_aux(context.history.size() * sizeof(ExactHistoryPosition)));
            if (!history) { release_entry_memory(entryMemory); arena_.release(solved); arena_.release(dag); return false; }
            for (std::size_t i = 0; i < context.history.size(); ++i)
                ::new (static_cast<void*>(history + i)) ExactHistoryPosition(context.history[i]);
        }
        ExtraData* extra = nullptr;
        if (history || solved || dag || ExtraData::needed(record)) {
            void* memory = allocate_aux(sizeof(ExtraData));
            if (!memory) {
                arena_.release(history); release_entry_memory(entryMemory);
                arena_.release(solved); arena_.release(dag); return false;
            }
            extra = ::new (memory) ExtraData;
            extra->history = history; extra->solved = solved; extra->dag = dag;
            extra->assign_record(record);
        }
        auto* entry = ::new (entryMemory) Entry;
        Entry*& bucket = buckets_ ? buckets_[bucket_for(context)] : head_;
        entry->next = bucket;
        bucket = entry;
        entry->extra = extra;
        entry->history_size = context.history.size();
        entry->turn = context.history.back().turn;
        if (context.digest) entry->digest = *context.digest;
        entry->attacker = context.attacker;
        entry->remaining = context.remaining;
        entry->game_ply = context.game_ply;
        entry->last_move = context.last_move;
        entry->captured = context.captured;
        entry->record.assign(record);
        ++size_;
        maybe_expand_index();
        return true;
    }

   public:
    // 不在や不正入力ではoutputを変更しない。拡張マスクの取得先メモリはarena外。
    bool probe(const Context& context, Record& output) const {
        if (!valid(context)) return false;
        const Entry* entry = find(context);
        if (!entry) return false;
        restore_found(context, *entry, output);
        return true;
    }

   private:
    static void restore_found(const Context& context, const Entry& entry, Record& output) {
        entry.record.restore(output, context.history.back().black, context.history.back().white);
        if (entry.extra) entry.extra->restore_record(output);
        if (entry.extra && entry.extra->solved) output.solved.set_extended_words(*entry.extra->solved);
        if (entry.extra && entry.extra->dag) output.dag_moves.set_extended_words(*entry.extra->dag);
    }

   public:
    // GPSのsmallTreeGCと同じく、確定済みと探索量の多い記録は残す。
    // 呼び出し元は記録への参照を保持しない。各索引リストから削除する。
    std::size_t collect_small_trees(std::uint64_t threshold) {
        return collect_small_trees(threshold, [](const HistoryDigest&, std::size_t) { return false; });
    }
    template<typename IsWorking>
    std::size_t collect_small_trees(std::uint64_t threshold, IsWorking is_working) {
        const auto removable = [threshold, &is_working](const Entry* entry) {
            return !entry->record.proof_disproof.is_final()
                && !(entry->uses_digest() && is_working(entry->digest, entry->history_size))
                && entry->record.node_count < threshold;
        };
        std::size_t removed = 0;
        const auto collect = [&](Entry*& first) {
            Entry** link = &first;
            while (*link) {
                Entry* entry = *link;
                if (!removable(entry)) { link = &entry->next; continue; }
                *link = entry->next;
                release_payload(entry);
                entry->~Entry();
                release_entry_memory(entry);
                ++removed;
            }
        };
        if (buckets_) for (std::size_t i = 0; i < bucket_count_; ++i) collect(buckets_[i]);
        else collect(head_);
        size_ -= removed;
        return removed;
    }
    std::uint64_t minimum_unresolved_nodes() const {
        return minimum_unresolved_nodes([](const HistoryDigest&, std::size_t) { return false; });
    }
    template<typename IsWorking>
    std::uint64_t minimum_unresolved_nodes(IsWorking is_working) const {
        // node_countは32bitで飽和するため、対象なしの印はその範囲外に置く。
        auto minimum = std::numeric_limits<std::uint64_t>::max();
        const auto scan = [&](const Entry* entry) {
            for (; entry; entry = entry->next)
                if (!entry->record.proof_disproof.is_final()
                    && !(entry->uses_digest() && is_working(entry->digest, entry->history_size)))
                    minimum = std::min(minimum, std::uint64_t(entry->record.node_count));
        };
        if (buckets_) for (std::size_t i = 0; i < bucket_count_; ++i) scan(buckets_[i]);
        else scan(head_);
        return minimum;
    }
    std::size_t size() const { return size_; }
    std::size_t index_slots() const { return bucket_count_; }
    void clear() {
        const auto clear_list = [&](Entry*& first) {
            while (first) {
                Entry* entry = first;
                first = entry->next;
                release_payload(entry);
                entry->~Entry();
                release_entry_memory(entry);
            }
        };
        if (buckets_) for (std::size_t i = 0; i < bucket_count_; ++i) clear_list(buckets_[i]);
        else clear_list(head_);
        size_ = 0;
    }

   private:
    void release_payload(Entry* entry) {
        if (!entry->extra) return;
        arena_.release(entry->extra->history);
        arena_.release(entry->extra->solved);
        arena_.release(entry->extra->dag);
        arena_.release(entry->extra);
    }
    Entry* pop_any(std::size_t& cursor) {
        Entry** first = &head_;
        if (buckets_) {
            while (cursor < bucket_count_ && !buckets_[cursor]) ++cursor;
            if (cursor == bucket_count_) return nullptr;
            first = &buckets_[cursor];
        }
        if (!*first) return nullptr;
        Entry* entry = *first;
        *first = entry->next;
        --size_;
        return entry;
    }
    void* allocate_aux(std::size_t bytes) {
        void* ptr = arena_.allocate(bytes);
        if (!ptr && pool_) { pool_->trim(); ptr = arena_.allocate(bytes); }
        return ptr;
    }
    void release_entry_memory(void* ptr) { if (pool_) pool_->release(ptr); else arena_.release(ptr); }
    bool valid(const Context& context) const {
        return !context.history.empty() && context.history.size() <= max_history_
            && (context.attacker == BLACK || context.attacker == WHITE)
            && context.remaining >= 0 && context.game_ply >= 0;
    }
    Entry* find(const Context& context) const {
        for (Entry* entry = buckets_ ? buckets_[bucket_for(context)] : head_; entry;
             entry = entry->next)
        {
            if (entry->turn != context.history.back().turn || entry->attacker != context.attacker
                || entry->remaining != context.remaining
                || entry->game_ply != context.game_ply || entry->last_move != context.last_move
                || entry->captured != context.captured || entry->history_size != context.history.size()) continue;
            if (entry->uses_digest() != bool(context.digest)) continue;
            if (context.digest) {
                if (entry->digest == *context.digest) return entry;
                continue;
            }
            std::size_t i = 0;
            while (i < entry->history_size && entry->extra->history[i] == context.history[i]
                   && entry->extra->history[i].checked == context.history[i].checked) ++i;
            if (i == entry->history_size) return entry;
        }
        return nullptr;
    }
    static std::size_t bucket_index(u64 hash, std::size_t count) {
        assert(count);
        return (count & (count - 1)) == 0 ? static_cast<std::size_t>(hash & (count - 1))
                                         : static_cast<std::size_t>(hash % count);
    }
    static std::size_t digest_bucket(const HistoryDigest& digest, std::size_t count) {
        const auto mix = digest.first ^ ((digest.second << 31) | (digest.second >> 33));
        return bucket_index(mix, count);
    }
    std::size_t bucket_for_digest(const HistoryDigest& digest) const { return digest_bucket(digest, bucket_count_); }
    void maybe_expand_index() {
        if (index_exhausted_) return;
        const auto old_count = buckets_ ? bucket_count_ : 1;
        if (old_count > std::numeric_limits<std::size_t>::max() / 4) { index_exhausted_ = true; return; }
        // 連鎖の走査を抑えるため、通常の索引は平均１件／バケットで拡張する。
        // 小さい表や索引を確保できない場合は、従来どおりの領域上限と走査へ戻る。
        const auto threshold = old_count == 1 ? std::size_t(16) : old_count;
        if (size_ < threshold) return;
        const auto next_count = old_count == 1 ? std::size_t(64) : old_count * 4;
        if (next_count < old_count || next_count > std::numeric_limits<std::size_t>::max() / sizeof(Entry*)
            || next_count * sizeof(Entry*) > arena_.capacity() / 8) { index_exhausted_ = true; return; }
        auto** next = static_cast<Entry**>(allocate_aux(next_count * sizeof(Entry*)));
        if (!next) { index_exhausted_ = true; return; }
        std::fill_n(next, next_count, nullptr);
        for (std::size_t i = 0; i < old_count; ++i) {
            Entry* entry = buckets_ ? buckets_[i] : head_;
            while (entry) {
                auto* following = entry->next;
                std::size_t slot;
                if (entry->uses_digest()) slot = digest_bucket(entry->digest, next_count);
                else {
                    const auto key = static_cast<u64>(entry->extra->history[entry->history_size - 1].key);
                    slot = bucket_index(key ^ (key >> 32), next_count);
                }
                entry->next = next[slot]; next[slot] = entry; entry = following;
            }
        }
        arena_.release(buckets_);
        buckets_ = next; bucket_count_ = next_count; head_ = nullptr;
    }
    std::size_t bucket_for(const Context& context) const {
        if (context.digest) return bucket_for_digest(*context.digest);
        const auto key = static_cast<u64>(context.history.back().key);
        return bucket_index(key ^ (key >> 32), bucket_count_);
    }
    ChildMask::Extra* copy_extra(const ChildMask::Extra* source) {
        if (!source) return nullptr;
        void* memory = allocate_aux(sizeof(ChildMask::Extra));
        return memory ? ::new (memory) ChildMask::Extra(*source) : nullptr;
    }
    BoundedArena& arena_;
    std::size_t max_entries_, max_history_, size_ = 0;
    Entry* head_ = nullptr;
    Entry** buckets_ = nullptr;
    std::size_t bucket_count_ = 0;
    bool index_exhausted_ = false;
    EntryPool* pool_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_BOUNDED_HISTORY_RECORD_TABLE_H_INCLUDED
