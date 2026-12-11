// Exact-history record storage in a caller-owned bounded arena.
#ifndef GPS_DFPN_BOUNDED_HISTORY_RECORD_TABLE_H_INCLUDED
#define GPS_DFPN_BOUNDED_HISTORY_RECORD_TABLE_H_INCLUDED

#include <cstddef>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>

#include "bounded_arena.h"
#include "history_record_table.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 記録、完全照合時の履歴と拡張マスクの所有領域はarena内。取得先Recordと照合元履歴はarena外。
// digest指定時は履歴コピーを保存せず、128-bit経路識別値を照合する（hash衝突はあり得る）。
// arenaは表より長く生存し、単一スレッドで使用する。別経路・持駒優越では共有しない。
class BoundedHistoryRecordTable {
    struct Entry {
        Entry* next = nullptr;
        Entry* bucket_next = nullptr;
        ExactHistoryPosition* history = nullptr;
        std::size_t history_size = 0;
        HistoryDigest digest{};
        bool uses_digest = false;
        ChildMask::Extra* solved_extra = nullptr;
        ChildMask::Extra* dag_extra = nullptr;
        Color attacker = BLACK;
        int remaining = 0, game_ply = 0;
        Move last_move = Move::none();
        Piece captured = PIECE_NB;
        Record record;
    };
    static_assert(alignof(Entry) <= BoundedArena::allocation_alignment());
    static_assert(alignof(ExactHistoryPosition) <= BoundedArena::allocation_alignment());
    static_assert(alignof(ChildMask::Extra) <= BoundedArena::allocation_alignment());
    static_assert(std::is_trivially_destructible_v<ExactHistoryPosition>);

   public:
    using Context = HistoryRecordTable::Context;
    // 索引の領域もarena内。領域の1/8を超える場合や確保できない場合は線形走査に戻す。
    BoundedHistoryRecordTable(BoundedArena& arena, std::size_t max_entries, std::size_t max_history,
                              std::size_t index_slots = 0)
        : arena_(arena), max_entries_(max_entries), max_history_(max_history) {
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
        Entry* existing = find(context);
        if (!existing && size_ >= max_entries_) return false;
        // 更新に失敗しても元の記録を保持するため、新しい拡張マスクを先に確保する。
        ChildMask::Extra* solved = copy_extra(record.solved.extended_words());
        if (record.solved.extended_words() && !solved) return false;
        ChildMask::Extra* dag = copy_extra(record.dag_moves.extended_words());
        if (record.dag_moves.extended_words() && !dag) { arena_.release(solved); return false; }
        if (existing)
        {
            arena_.release(existing->solved_extra);
            arena_.release(existing->dag_extra);
            existing->solved_extra = solved;
            existing->dag_extra = dag;
            existing->record.set_without_extended_masks(record);
            return true;
        }
        void* entryMemory = arena_.allocate(sizeof(Entry));
        if (!entryMemory) { arena_.release(solved); arena_.release(dag); return false; }
        if (context.history.size() > std::numeric_limits<std::size_t>::max() / sizeof(ExactHistoryPosition))
        {
            arena_.release(entryMemory); arena_.release(solved); arena_.release(dag); return false;
        }
        ExactHistoryPosition* history = nullptr;
        if (!context.digest) {
            history = static_cast<ExactHistoryPosition*>(arena_.allocate(context.history.size() * sizeof(ExactHistoryPosition)));
            if (!history) { arena_.release(entryMemory); arena_.release(solved); arena_.release(dag); return false; }
            for (std::size_t i = 0; i < context.history.size(); ++i)
                ::new (static_cast<void*>(history + i)) ExactHistoryPosition(context.history[i]);
        }
        auto* entry = ::new (entryMemory) Entry;
        entry->next = head_;
        if (buckets_)
        {
            const auto bucket = bucket_for(context);
            entry->bucket_next = buckets_[bucket];
            buckets_[bucket] = entry;
        }
        entry->history = history;
        entry->history_size = context.history.size();
        entry->uses_digest = context.digest != nullptr;
        if (context.digest) entry->digest = *context.digest;
        entry->solved_extra = solved;
        entry->dag_extra = dag;
        entry->attacker = context.attacker;
        entry->remaining = context.remaining;
        entry->game_ply = context.game_ply;
        entry->last_move = context.last_move;
        entry->captured = context.captured;
        entry->record.set_without_extended_masks(record);
        head_ = entry;
        ++size_;
        return true;
    }

    // 不在や不正入力ではoutputを変更しない。拡張マスクの取得先メモリはarena外。
    bool probe(const Context& context, Record& output) const {
        if (!valid(context)) return false;
        const Entry* entry = find(context);
        if (!entry) return false;
        Record copy = entry->record;
        if (entry->solved_extra) copy.solved.set_extended_words(*entry->solved_extra);
        if (entry->dag_extra) copy.dag_moves.set_extended_words(*entry->dag_extra);
        output = std::move(copy);
        return true;
    }
    // GPSのsmallTreeGCと同じく、確定済みと探索量の多い記録は残す。
    // 呼び出し元は記録への参照を保持しない。各バケットと全件リストの両方から外す。
    std::size_t collect_small_trees(std::uint32_t threshold) {
        const auto removable = [threshold](const Entry* entry) {
            return !entry->record.proof_disproof.is_final() && !entry->record.working_threads
                && entry->record.node_count < threshold;
        };
        for (std::size_t i = 0; i < bucket_count_; ++i) {
            Entry** link = &buckets_[i];
            while (*link) {
                Entry* entry = *link;
                if (removable(entry)) *link = entry->bucket_next;
                else link = &entry->bucket_next;
            }
        }
        std::size_t removed = 0;
        Entry** link = &head_;
        while (*link) {
            Entry* entry = *link;
            if (!removable(entry)) { link = &entry->next; continue; }
            *link = entry->next;
            arena_.release(entry->history);
            arena_.release(entry->solved_extra);
            arena_.release(entry->dag_extra);
            entry->~Entry();
            arena_.release(entry);
            ++removed;
        }
        size_ -= removed;
        return removed;
    }
    std::uint32_t minimum_unresolved_nodes() const {
        auto minimum = std::numeric_limits<std::uint32_t>::max();
        for (const Entry* entry = head_; entry; entry = entry->next)
            if (!entry->record.proof_disproof.is_final() && !entry->record.working_threads)
                minimum = std::min(minimum, entry->record.node_count);
        return minimum;
    }
    std::size_t size() const { return size_; }
    std::size_t index_slots() const { return bucket_count_; }
    void clear() {
        while (head_)
        {
            Entry* entry = head_;
            head_ = entry->next;
            arena_.release(entry->history);
            arena_.release(entry->solved_extra);
            arena_.release(entry->dag_extra);
            entry->~Entry();
            arena_.release(entry);
        }
        size_ = 0;
        for (std::size_t i = 0; i < bucket_count_; ++i) buckets_[i] = nullptr;
    }

   private:
    bool valid(const Context& context) const {
        return !context.history.empty() && context.history.size() <= max_history_
            && (context.attacker == BLACK || context.attacker == WHITE)
            && context.remaining >= 0 && context.game_ply >= 0;
    }
    Entry* find(const Context& context) const {
        for (Entry* entry = buckets_ ? buckets_[bucket_for(context)] : head_; entry;
             entry = buckets_ ? entry->bucket_next : entry->next)
        {
            if (entry->attacker != context.attacker || entry->remaining != context.remaining
                || entry->game_ply != context.game_ply || entry->last_move != context.last_move
                || entry->captured != context.captured || entry->history_size != context.history.size()) continue;
            if (entry->uses_digest != bool(context.digest)) continue;
            if (context.digest) {
                if (entry->digest == *context.digest) return entry;
                continue;
            }
            std::size_t i = 0;
            while (i < entry->history_size && entry->history[i] == context.history[i]
                   && entry->history[i].checked == context.history[i].checked) ++i;
            if (i == entry->history_size) return entry;
        }
        return nullptr;
    }
    std::size_t bucket_for(const Context& context) const {
        const auto key = static_cast<u64>(context.history.back().key);
        return static_cast<std::size_t>((key ^ (key >> 32)) % bucket_count_);
    }
    ChildMask::Extra* copy_extra(const ChildMask::Extra* source) {
        if (!source) return nullptr;
        void* memory = arena_.allocate(sizeof(ChildMask::Extra));
        return memory ? ::new (memory) ChildMask::Extra(*source) : nullptr;
    }
    BoundedArena& arena_;
    std::size_t max_entries_, max_history_, size_ = 0;
    Entry* head_ = nullptr;
    Entry** buckets_ = nullptr;
    std::size_t bucket_count_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_BOUNDED_HISTORY_RECORD_TABLE_H_INCLUDED
