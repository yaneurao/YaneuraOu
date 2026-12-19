// Allocator for GPS-style forward lists backed by a bounded arena or the heap.
#ifndef GPS_DFPN_OSL_LIST_ALLOCATOR_H_INCLUDED
#define GPS_DFPN_OSL_LIST_ALLOCATOR_H_INCLUDED
#include <cstddef>
#include <type_traits>

namespace YaneuraOu::Mate::GpsDfpn::detail {
void* allocate_list_node(std::size_t count, std::size_t size);
void release_list_node(void* node) noexcept;

template<typename T> struct ListAllocator {
    using value_type = T;
    using is_always_equal = std::true_type;
    ListAllocator() noexcept = default;
    template<typename U> ListAllocator(const ListAllocator<U>&) noexcept {}
    T* allocate(std::size_t count) {
        static_assert(alignof(T) <= 8, "list node alignment exceeds its allocation header");
        return static_cast<T*>(allocate_list_node(count, sizeof(T)));
    }
    void deallocate(T* node, std::size_t) noexcept { release_list_node(node); }
    template<typename U> bool operator==(const ListAllocator<U>&) const noexcept { return true; }
    template<typename U> bool operator!=(const ListAllocator<U>&) const noexcept { return false; }
};
} // namespace YaneuraOu::Mate::GpsDfpn::detail
#endif
