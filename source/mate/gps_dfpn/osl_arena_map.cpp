// GPS-style unordered board index with a bounded allocator.
// This translation unit must be built with C++ exceptions enabled.

#include "../../config.h"

#if defined(USE_MATE_DFPN) || defined(YANEURAOU_MATE_ENGINE)

#include "osl_arena_map.h"

#include <limits>
#include <new>
#include <cstdlib>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "bounded_arena.h"
#include "path_record.h"
#include "record_list.h"

namespace YaneuraOu::Mate::GpsDfpn {
namespace detail {

// ノードは本家と同じstd::allocatorで確保し、要求バイト数だけHash予算に計上する。
void* allocate_list_node(BoundedArena* arena, std::size_t count, std::size_t size, ListAllocate allocate) {
    if (count > std::numeric_limits<std::size_t>::max() / size)
        throw std::bad_alloc();
    const std::size_t bytes = count * size;
    if (arena && bytes && !arena->reserve_external(bytes)) throw std::bad_alloc();
    try { return allocate(count); }
    catch (...) {
        if (arena && bytes) arena->release_external(bytes);
        throw;
    }
}

void release_list_budget(BoundedArena* arena, std::size_t bytes) noexcept {
    arena->release_external(bytes);
}

} // namespace detail

bool TwinList::push_front(const PathEncoding& path, BoundedArena* arena) {
    static_assert(std::is_nothrow_copy_constructible_v<PathEncoding>);
    if (paths_.empty() && paths_.get_allocator().arena != arena)
        paths_ = List(detail::ListAllocator<PathEncoding>(arena));
    else if (paths_.get_allocator().arena != arena)
        return false;
    try { paths_.push_front(path); return true; }
    catch (const std::bad_alloc&) { return false; }
}

PathRecord* PathList::try_allocate(Color attack, Hand black, int depth, LoopToDominance& loop,
                                   BoundedArena* arena, bool* inserted) {
    assert((attack == BLACK || attack == WHITE) && depth >= 0);
    if (inserted) *inserted = false;
    if (records_.empty() && records_.get_allocator().arena != arena)
        records_ = List(detail::ListAllocator<Entry>(arena));
    else if (records_.get_allocator().arena != arena)
        return nullptr;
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
    if (records_.empty() && records_.get_allocator().arena != arena) {
        assert(extras_.empty());
        records_ = Records(detail::ListAllocator<StoredRecord>(arena));
        extras_ = Extras(detail::ListAllocator<ExtraEntry>(arena));
    } else if (records_.get_allocator().arena != arena)
        return false;
    for (auto& record : records_) {
        if (record.stands[BLACK] != value.stands[BLACK]) continue;
        if (record.stands[WHITE] != value.stands[WHITE]) return false;
        return assign(record, value, arena);
    }
    try { records_.emplace_front(); }
    catch (const std::bad_alloc&) { return false; }
    if (!assign(records_.front(), value, arena)) { records_.pop_front(); return false; }
    if (inserted) *inserted = true;
    return true;
}

bool RecordList::store_merged(const Record& value, bool parallel, std::uint32_t leaving,
                              Record* stored, BoundedArena* arena, bool* inserted) {
    if (inserted) *inserted = false;
    if (value.proof_disproof.is_loop_detection()) return false;
    if (!records_.empty() && records_.get_allocator().arena != arena) return false;
    try {
        for (auto& previous : records_) {
            if (previous.stands[BLACK] != value.stands[BLACK]) continue;
            if (previous.stands[WHITE] != value.stands[WHITE]) return false;
            if (previous.proof_disproof.is_final()) {
                if (leaving) previous.working_threads &= ~leaving;
                if (stored) materialize_into(previous, *stored);
                return true;
            }
            Record merged(value);
            merged.working_threads = previous.working_threads & ~leaving;
            if (parallel && !value.proof_disproof.is_final()) {
                merged.min_pdp = std::min(merged.min_pdp, previous.min_pdp);
                merged.pieces_candidate = max_pieces(merged.pieces_candidate, previous.pieces_candidate);
                const auto* extra = extra_for(previous);
                merged.solved.merge_bits(previous.solved, extra && extra->has_solved ? &extra->solved : nullptr);
                merged.dag_moves.merge_bits(previous.dag_moves, extra && extra->has_dag ? &extra->dag : nullptr);
                merged.false_branch |= previous.false_branch;
                merged.need_full_width = std::max(merged.need_full_width, previous.need_full_width);
            }
            if (!assign(previous, merged, arena)) return false;
            if (stored) *stored = std::move(merged);
            return true;
        }
        Record merged(value);
        merged.working_threads &= ~leaving;
        if (!store(merged, arena, inserted)) return false;
        if (stored) *stored = std::move(merged);
        return true;
    } catch (const std::bad_alloc&) { return false; }
}

bool RecordList::set_working(Hand black, Hand white, std::uint32_t bit, bool working,
                             const Record* initial, BoundedArena* arena, bool* inserted) {
    if (inserted) *inserted = false;
    if (!records_.empty() && records_.get_allocator().arena != arena) return false;
    for (auto& record : records_) {
        if (record.stands[BLACK] != black) continue;
        if (record.stands[WHITE] != white || bool(record.working_threads & bit) == working) return false;
        if (working) record.working_threads |= bit;
        else record.working_threads &= ~bit;
        return true;
    }
    if (!working) return false;
    try {
        Record record = initial ? *initial : Record(black, white);
        if (record.working_threads & bit) return false;
        record.working_threads |= bit;
        return store(record, arena, inserted);
    } catch (const std::bad_alloc&) { return false; }
}

namespace {

template<typename T>
struct ArenaAllocator {
    using value_type = T;
    BoundedArena* arena;

    explicit ArenaAllocator(BoundedArena* a) noexcept : arena(a) {}
    template<typename U>
    ArenaAllocator(const ArenaAllocator<U>& other) noexcept : arena(other.arena) {}

    T* allocate(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::bad_alloc();
        const std::size_t bytes = count * sizeof(T);
        if (bytes && !arena->reserve_external(bytes)) throw std::bad_alloc();
        try { return std::allocator<T>{}.allocate(count); }
        catch (...) {
            if (bytes) arena->release_external(bytes);
            throw;
        }
    }
    void deallocate(T* memory, std::size_t count) noexcept {
        std::allocator<T>{}.deallocate(memory, count);
        if (count) arena->release_external(count * sizeof(T));
    }
    template<typename U> bool operator==(const ArenaAllocator<U>& other) const noexcept { return arena == other.arena; }
    template<typename U> bool operator!=(const ArenaAllocator<U>& other) const noexcept { return !(*this == other); }
};

} // namespace

template<typename Value>
struct OslArenaMap<Value>::Impl {
    using Pair = std::pair<const HASH_KEY, Value>;
    using Map = std::unordered_map<HASH_KEY, Value, BoardSignatureHash, std::equal_to<HASH_KEY>, ArenaAllocator<Pair>>;
    explicit Impl(BoundedArena* arena) : map(0, BoardSignatureHash{}, std::equal_to<HASH_KEY>{}, ArenaAllocator<Pair>(arena)) {}
    Map map;
};

template<typename Value>
OslArenaMap<Value>::OslArenaMap(BoundedArena* arena, std::size_t) : arena_(arena), impl_(nullptr) {
    if (!arena_) return;
    void* memory = arena_->allocate(sizeof(Impl));
    if (!memory) return;
    try { impl_ = ::new (memory) Impl(arena_); }
    catch (...) { arena_->release(memory); }
}

template<typename Value>
OslArenaMap<Value>::~OslArenaMap() { abandon_for_arena_discard(); }

template<typename Value>
Value* OslArenaMap<Value>::find(const HASH_KEY& key) {
    if (!impl_) return nullptr;
    const auto it = impl_->map.find(key);
    return it == impl_->map.end() ? nullptr : &it->second;
}

template<typename Value>
const Value* OslArenaMap<Value>::find(const HASH_KEY& key) const {
    return const_cast<OslArenaMap*>(this)->find(key);
}

template<typename Value>
Value* OslArenaMap<Value>::get_or_create(const HASH_KEY& key) {
    if (!impl_) return nullptr;
    try { return &impl_->map.try_emplace(key).first->second; }
    catch (const std::bad_alloc&) { return nullptr; }
}

template<typename Value>
bool OslArenaMap<Value>::erase(const HASH_KEY& key) { return impl_ && impl_->map.erase(key); }

template<typename Value>
void OslArenaMap<Value>::clear() { if (impl_) impl_->map.clear(); }

template<typename Value>
void OslArenaMap<Value>::abandon_for_arena_discard() {
    if (!impl_) return;
    impl_->~Impl();
    arena_->release(impl_);
    impl_ = nullptr;
}

template<typename Value>
void OslArenaMap<Value>::erase_if_impl(void* context, Predicate predicate) {
    if (!impl_) return;
    for (auto it = impl_->map.begin(); it != impl_->map.end();)
        if (predicate(context, it->second)) it = impl_->map.erase(it);
        else ++it;
}

template<typename Value>
bool OslArenaMap<Value>::any_of_impl(void* context, ConstPredicate predicate) const {
    if (!impl_) return false;
    for (const auto& entry : impl_->map)
        if (predicate(context, entry.second)) return true;
    return false;
}

template class OslArenaMap<PathList>;
template class OslArenaMap<RecordList>;

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
