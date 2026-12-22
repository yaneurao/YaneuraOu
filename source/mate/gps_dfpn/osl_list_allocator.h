// Allocator for GPS-style forward lists backed by a bounded arena or the heap.
#ifndef GPS_DFPN_OSL_LIST_ALLOCATOR_H_INCLUDED
#define GPS_DFPN_OSL_LIST_ALLOCATOR_H_INCLUDED
#include <cstddef>
#include <memory>
#include <type_traits>

#include "bounded_arena.h"
namespace YaneuraOu::Mate::GpsDfpn::detail {
using ListAllocate = void* (*)(std::size_t);
void* allocate_list_node(BoundedArena* arena, std::size_t count, std::size_t size, ListAllocate allocate);
void release_list_node(BoundedArena* arena, void* node) noexcept;

// 同じ局面表の区画内で持駒リストの未構築ノードを共有する。
// 各ノードの所有者はarenaのまま。区画ロックの外では操作しない。
class RecordBatch {
    BoundedArena* arena_;
    void* slots_[BoundedArena::PositionBatchSize];
    std::size_t count_ = 0;
    std::size_t bytes_ = 0;
   public:
    explicit RecordBatch(BoundedArena* arena) : arena_(arena) {}
    RecordBatch(const RecordBatch&) = delete;
    RecordBatch& operator=(const RecordBatch&) = delete;
    ~RecordBatch() { clear(); }
    RecordBatch* enabled() { return arena_ ? this : nullptr; }
    void clear() {
        if (!count_) return;
        arena_->release_batch(slots_, count_);
        count_ = 0;
    }
    void* take(BoundedArena* arena, std::size_t bytes) {
        // リスト内部のノード型とサイズは標準ライブラリごとに異なる。
        if (arena != arena_ || (count_ && bytes_ != bytes)) return nullptr;
        if (!count_) {
            bytes_ = bytes;
            count_ = arena_->allocate_batch(slots_, bytes);
        }
        return count_ ? slots_[--count_] : nullptr;
    }
};

template<typename T> struct ListAllocator {
    using value_type = T;
    using propagate_on_container_move_assignment = std::true_type;
    using is_always_equal = std::false_type;
    BoundedArena* arena = nullptr;
    explicit ListAllocator(BoundedArena* a = nullptr) noexcept : arena(a) {}
    template<typename U> ListAllocator(const ListAllocator<U>& other) noexcept : arena(other.arena) {}
    T* allocate(std::size_t count) {
        static_assert(alignof(T) <= BoundedArena::allocation_alignment());
        return static_cast<T*>(allocate_list_node(arena, count, sizeof(T), [](std::size_t n) -> void* {
            return std::allocator<T>{}.allocate(n);
        }));
    }
    void deallocate(T* node, std::size_t count) noexcept {
        if (arena) release_list_node(arena, node);
        else std::allocator<T>{}.deallocate(node, count);
    }
    template<typename U> bool operator==(const ListAllocator<U>& other) const noexcept { return arena == other.arena; }
    template<typename U> bool operator!=(const ListAllocator<U>& other) const noexcept { return !(*this == other); }
};
} // namespace YaneuraOu::Mate::GpsDfpn::detail
#endif
