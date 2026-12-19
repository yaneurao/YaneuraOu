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

// forward_listのallocatorはノードの解放時に確保元を受け取らない。
// 各ノードの直前に確保元を置き、同一リスト内の異なるarenaにも対応する。
struct alignas(8) ListAllocationHeader { BoundedArena* arena; };
static_assert(sizeof(ListAllocationHeader) == 8);
thread_local BoundedArena* list_allocation_arena = nullptr;

struct ScopedListArena {
    BoundedArena* previous;
    explicit ScopedListArena(BoundedArena* arena) : previous(list_allocation_arena) { list_allocation_arena = arena; }
    ~ScopedListArena() { list_allocation_arena = previous; }
};

void* allocate_list_node(std::size_t count, std::size_t size) {
    if (count > (std::numeric_limits<std::size_t>::max() - sizeof(ListAllocationHeader)) / size)
        throw std::bad_alloc();
    const std::size_t bytes = sizeof(ListAllocationHeader) + count * size;
    void* memory = list_allocation_arena ? list_allocation_arena->allocate(bytes) : std::malloc(bytes);
    if (!memory) throw std::bad_alloc();
    auto* header = ::new (memory) ListAllocationHeader{list_allocation_arena};
    return header + 1;
}

void release_list_node(void* node) noexcept {
    auto* header = static_cast<ListAllocationHeader*>(node) - 1;
    if (header->arena) header->arena->release(header);
    else std::free(header);
}

} // namespace detail

bool TwinList::push_front(const PathEncoding& path, BoundedArena* arena) {
    static_assert(std::is_nothrow_copy_constructible_v<PathEncoding>);
    detail::ScopedListArena restore(arena);
    try { paths_.push_front(path); return true; }
    catch (const std::bad_alloc&) { return false; }
}

PathRecord* PathList::try_allocate(Color attack, Hand black, int depth, LoopToDominance& loop,
                                   BoundedArena* arena, bool* inserted) {
    assert((attack == BLACK || attack == WHITE) && depth >= 0);
    if (inserted) *inserted = false;
    Entry* found = attack == BLACK ? find<BLACK>(black, loop) : find<WHITE>(black, loop);
    if (found) {
        found->second.distance = std::min(depth, found->second.distance);
        return &found->second;
    }
    detail::ScopedListArena restore(arena);
    try {
        records_.emplace_front(std::piecewise_construct, std::forward_as_tuple(black), std::forward_as_tuple());
    } catch (const std::bad_alloc&) { return nullptr; }
    if (inserted) *inserted = true;
    records_.front().second.distance = depth;
    return &records_.front().second;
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
        static_assert(alignof(T) <= BoundedArena::allocation_alignment());
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::bad_alloc();
        void* memory = arena->allocate(count * sizeof(T));
        if (!memory) throw std::bad_alloc();
        return static_cast<T*>(memory);
    }
    void deallocate(T* memory, std::size_t) noexcept { arena->release(memory); }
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
