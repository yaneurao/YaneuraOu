// GPS-style unordered board index with a bounded allocator.
// This translation unit must be built with C++ exceptions enabled.

#include "../../config.h"

#if defined(USE_MATE_DFPN) || defined(YANEURAOU_MATE_ENGINE)

#include "osl_arena_map.h"

#include <limits>
#include <new>
#include <cstdlib>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "bounded_arena.h"
#include "path_record.h"
#include "record_list.h"

namespace YaneuraOu::Mate::GpsDfpn {
namespace detail {

// emplace_front中だけ区画の先取り領域を使う。allocator自体にポインタを
// 追加すると全盤面のリストが肥大化するため、確保の呼び出し中に限定する。
static thread_local RecordBatch* current_batch = nullptr;
struct BatchScope {
    RecordBatch* previous;
    explicit BatchScope(RecordBatch* batch) : previous(std::exchange(current_batch, batch)) {}
    ~BatchScope() { current_batch = previous; }
};

// 上限付き探索ではリストのノードも予約領域から確保する。満杯ならGCを呼ぶ側に戻す。
void* allocate_list_node(BoundedArena* arena, std::size_t count, std::size_t size, ListAllocate allocate) {
    if (!arena) return allocate(count);
    if (current_batch && count == 1) {
        if (void* ptr = current_batch->take(arena, size)) return ptr;
    }
    if (count <= std::numeric_limits<std::size_t>::max() / size)
        if (void* ptr = arena->allocate(count * size)) return ptr;
    throw std::bad_alloc();
}

void release_list_node(BoundedArena* arena, void* node) noexcept {
    arena->release(node);
}

} // namespace detail

bool TwinList::push_front(const PathEncoding& path, BoundedArena* arena) {
    if (paths_.empty() && paths_.get_allocator().arena != arena)
        paths_ = List(detail::ListAllocator<Chunk>(arena));
    else if (paths_.get_allocator().arena != arena)
        return false;
    if (paths_.empty() || paths_.front().count == paths_.front().values.size()) {
        try { paths_.emplace_front(); }
        catch (const std::bad_alloc&) { return false; }
    }
    auto& chunk = paths_.front();
    chunk.values[chunk.count++] = path.value();
    return true;
}

PathRecord* PathList::try_allocate(Color attack, Hand black, int depth, LoopToDominance& loop,
                                   BoundedArena* arena, bool* inserted) {
    assert((attack == BLACK || attack == WHITE) && depth >= 0);
    if (inserted) *inserted = false;
    if (empty() && records_.get_allocator().arena != arena)
        records_ = List(detail::ListAllocator<Entry>(arena));
    else if (records_.get_allocator().arena != arena)
        return nullptr;
    if (arena && empty()) {
        loop = LoopToDominance::None;
        auto& entry = first_.emplace();
        entry.first = black;
        entry.second.distance = depth;
        if (inserted) *inserted = true;
        return &entry.second;
    }
    Entry* found = attack == BLACK ? find<BLACK>(black, loop) : find<WHITE>(black, loop);
    if (found) {
        found->second.distance = std::min(depth, found->second.distance);
        return &found->second;
    }
    try {
        records_.emplace_front(std::piecewise_construct, std::forward_as_tuple(black), std::forward_as_tuple());
    } catch (const std::bad_alloc&) { return nullptr; }
    if (inserted) *inserted = true;
    records_.front().second.distance = depth;
    return &records_.front().second;
}

bool RecordList::assign(StoredRecord& target, const Record& value, BoundedArena* arena) {
    const auto* solved = value.solved.extended_words();
    const auto* dag = value.dag_moves.extended_words();
    if (solved || dag) {
        ExtraMasks* masks = nullptr;
        if (target.extended)
            for (auto& entry : extras_)
                if (entry.owner == &target) { masks = &entry.masks; break; }
        if (!masks && target.extended) { assert(false && "missing extended child masks"); return false; }
        if (!masks) {
            if (extras_.get_allocator().arena != arena) return false;
            try { extras_.emplace_front(); }
            catch (const std::bad_alloc&) { return false; }
            extras_.front().owner = &target;
            masks = &extras_.front().masks;
        }
        masks->has_solved = bool(solved);
        masks->has_dag = bool(dag);
        if (solved) masks->solved = *solved;
        if (dag) masks->dag = *dag;
        target.assign(value);
        target.extended = true;
    } else {
        if (target.extended) erase_extra(target);
        target.assign(value);
        target.extended = false;
    }
    return true;
}

bool RecordList::store(const Record& value, BoundedArena* arena, bool* inserted) {
    if (inserted) *inserted = false;
    if (value.proof_disproof.is_loop_detection()) return false;
    if (!empty() && records_.get_allocator().arena != arena) return false;
    for (auto& record : *this) {
        if (record.stands[BLACK] != value.stands[BLACK]) continue;
        if (record.stands[WHITE] != value.stands[WHITE]) return false;
        return assign(record, value, arena);
    }
    return insert_new(value, arena, inserted);
}

// 本家 List::store / setWorking と同じく、未登録なら再走査せず先頭に追加する。
bool RecordList::insert_new(const Record& value, BoundedArena* arena, bool* inserted, detail::RecordBatch* batch) {
    if (empty() && records_.get_allocator().arena != arena) {
        assert(extras_.empty());
        records_ = Records(detail::ListAllocator<StoredRecord>(arena));
        extras_ = Extras(detail::ListAllocator<ExtraEntry>(arena));
    }
    // 固定表では最古の記録を盤面索引に置き、追加記録は先頭に挿入する。
    if (arena && empty()) {
        if (!assign(first_.emplace(), value, arena)) { first_.reset(); return false; }
        if (inserted) *inserted = true;
        return true;
    }
    try {
        detail::BatchScope scope(batch);
        records_.emplace_front();
    }
    catch (const std::bad_alloc&) { return false; }
    if (!assign(records_.front(), value, arena)) { records_.pop_front(); return false; }
    if (inserted) *inserted = true;
    return true;
}

bool RecordList::store_merged(const Record& value, bool parallel, std::uint32_t leaving,
                              Record* stored, BoundedArena* arena, bool* inserted, detail::RecordBatch* batch) {
    if (inserted) *inserted = false;
    if (value.proof_disproof.is_loop_detection()) return false;
    if (!empty() && records_.get_allocator().arena != arena) return false;
    try {
        for (auto& previous : *this) {
            if (previous.stands[BLACK] != value.stands[BLACK]) continue;
            if (previous.stands[WHITE] != value.stands[WHITE]) return false;
            if (previous.proof_disproof.is_final()) {
                if (leaving) previous.working_threads &= ~leaving;
                if (stored) materialize_into(previous, *stored);
                return true;
            }
            // 子の情報を統合しない場合、WorkingGuardの入出力は担当ビットだけ
            // 変わる。拡張マスクの複製を避け、保存成功後にだけ担当を解除する。
            const bool combine = parallel && !value.proof_disproof.is_final();
            if (!combine && (!stored || stored == &value)) {
                const auto workers = previous.working_threads & ~leaving;
                if (!assign(previous, value, arena)) return false;
                previous.working_threads = workers;
                if (stored) stored->working_threads = workers;
                return true;
            }
            auto merge = [&](Record& merged) {
                merged.working_threads = previous.working_threads & ~leaving;
                if (combine) {
                    merged.min_pdp = std::min(merged.min_pdp, previous.min_pdp);
                    merged.pieces_candidate = max_pieces(merged.pieces_candidate, previous.pieces_candidate);
                    const auto* extra = extra_for(previous);
                    merged.solved.merge_bits(previous.solved, extra && extra->has_solved ? &extra->solved : nullptr);
                    merged.dag_moves.merge_bits(previous.dag_moves, extra && extra->has_dag ? &extra->dag : nullptr);
                    merged.false_branch |= previous.false_branch;
                    merged.need_full_width = std::max(merged.need_full_width, previous.need_full_width);
                }
            };
            // WorkingGuardは入力と戻り先に同じ記録を渡す。追加確保がない場合は
            // 直接統合できる。第64子以降は確保失敗時の再試行に元の値を残す。
            if (stored == &value && !previous.extended && !((previous.solved | previous.dag_moves) >> 63)
                && !value.solved.has_extended_words() && !value.dag_moves.has_extended_words()) {
                merge(*stored);
                previous.assign(*stored);
                return true;
            }
            Record merged(value);
            merge(merged);
            if (!assign(previous, merged, arena)) return false;
            if (stored) *stored = std::move(merged);
            return true;
        }
        if (!stored && !leaving) return insert_new(value, arena, inserted, batch);
        Record merged(value);
        merged.working_threads &= ~leaving;
        if (!insert_new(merged, arena, inserted, batch)) return false;
        if (stored) *stored = std::move(merged);
        return true;
    } catch (const std::bad_alloc&) { return false; }
}

bool RecordList::set_working(Hand black, Hand white, std::uint32_t bit, bool working,
                             const Record* initial, BoundedArena* arena, bool* inserted, detail::RecordBatch* batch) {
    if (inserted) *inserted = false;
    if (!empty() && records_.get_allocator().arena != arena) return false;
    for (auto& record : *this) {
        if (record.stands[BLACK] != black) continue;
        if (record.stands[WHITE] != white || bool(record.working_threads & bit) == working) return false;
        if (working) record.working_threads |= bit;
        else record.working_threads &= ~bit;
        return true;
    }
    if (!working) return false;
    if (!initial) {
        Record record(black, white);
        record.working_threads = bit;
        return insert_new(record, arena, inserted, batch);
    }
    if (initial->stands[BLACK] != black || initial->stands[WHITE] != white
        || initial->proof_disproof.is_loop_detection() || (initial->working_threads & bit))
        return false;
    // 拡張マスクを一時 Record に複製せず、表に直接格納してから担当ビットを立てる。
    if (!insert_new(*initial, arena, inserted, batch)) return false;
    (*begin()).working_threads |= bit;
    return true;
}

template<typename Value>
OslArenaMap<Value>::OslArenaMap(BoundedArena* arena, std::size_t bucket_limit)
    : active_(true) {
    if (arena) fixed_.emplace(arena, bucket_limit, true);
    else map_.emplace();
}

template<typename Value>
OslArenaMap<Value>::~OslArenaMap() { abandon_for_arena_discard(); }

template<typename Value>
Value* OslArenaMap<Value>::get_or_create(const HASH_KEY& key) {
    if (!active_) return nullptr;
    if (fixed_) return fixed_->get_or_create(key);
    try { return &map_->try_emplace(key).first->second; }
    catch (const std::bad_alloc&) { return nullptr; }
}

template<typename Value>
bool OslArenaMap<Value>::erase(const HASH_KEY& key) { return active_ && (fixed_ ? fixed_->erase(key) : map_->erase(key)); }

template<typename Value>
bool OslArenaMap<Value>::reserve(std::size_t count) {
    if (!active_ || fixed_) return false;
    try { map_->reserve(count); return true; }
    catch (const std::bad_alloc&) { return false; }
}

template<typename Value>
void OslArenaMap<Value>::clear() { if (fixed_) fixed_->clear(); else if (map_) map_->clear(); }

template<typename Value>
void OslArenaMap<Value>::abandon_for_arena_discard() {
    if (!active_) return;
    fixed_.reset();
    map_.reset();
    active_ = false;
}

template<typename Value>
void OslArenaMap<Value>::erase_if_impl(void* context, Predicate predicate) {
    if (!active_) return;
    if (fixed_) {
        fixed_->erase_if([&](Value& value) { return predicate(context, value); });
        return;
    }
    for (auto it = map_->begin(); it != map_->end();)
        if (predicate(context, it->second)) it = map_->erase(it);
        else ++it;
}

template<typename Value>
bool OslArenaMap<Value>::any_of_impl(void* context, ConstPredicate predicate) const {
    if (!active_) return false;
    if (fixed_) return fixed_->any_of([&](const Value& value) { return predicate(context, value); });
    for (const auto& entry : *map_)
        if (predicate(context, entry.second)) return true;
    return false;
}

template class OslArenaMap<PathList>;
template class OslArenaMap<RecordList>;

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
