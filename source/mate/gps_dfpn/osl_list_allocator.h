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
