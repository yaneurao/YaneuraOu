#include "mate/gps_dfpn/bounded_arena.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

using YaneuraOu::Mate::GpsDfpn::BoundedArena;

int main() {
    BoundedArena empty(0), tiny(1);
    assert(empty.capacity() == 0 && !empty.allocate(1));
    assert(tiny.capacity() == 0 && !tiny.allocate(1));
    BoundedArena arena(32768);
    assert(arena.capacity() <= 32768 && arena.capacity() > 0);
    assert(!arena.allocate(0) && !arena.allocate(std::numeric_limits<std::size_t>::max()));
    void* first = arena.allocate(100);
    void* second = arena.allocate(200);
    void* third = arena.allocate(300);
    assert(first && second && third);
    assert(reinterpret_cast<std::uintptr_t>(first) % alignof(std::max_align_t) == 0);
    arena.release(second);
    void* reused = arena.allocate(200);
    assert(reused == second);
    arena.release(first);
    arena.release(reused);
    arena.release(third);
    void* large = arena.allocate(32000);
    assert(large);
    assert(!arena.allocate(32768));
    arena.release(large);
    arena.release(nullptr);

    // 中央を最後に解放して前後を同時に結合し、残りの確保済み領域も保つ。
    auto* left = static_cast<unsigned char*>(arena.allocate(4096));
    auto* middle = static_cast<unsigned char*>(arena.allocate(4096));
    auto* right = static_cast<unsigned char*>(arena.allocate(4096));
    auto* keeper = static_cast<unsigned char*>(arena.allocate(4096));
    assert(left && middle && right && keeper);
    keeper[0] = 0x5a;
    arena.release(left);
    arena.release(right);
    arena.release(middle);
    void* joined = arena.allocate(12000);
    assert(joined == left && keeper[0] == 0x5a);
    arena.release(joined);
    arena.release(keeper);

    struct Entry { unsigned char* ptr; std::size_t size; unsigned char value; };
    std::vector<Entry> entries;
    std::mt19937 rng(42);
    for (int round = 0; round < 10000; ++round)
    {
        for (const auto& entry : entries)
            for (std::size_t i = 0; i < entry.size; ++i)
                assert(entry.ptr[i] == entry.value);
        if (!entries.empty() && rng() % 3 == 0)
        {
            const auto index = rng() % entries.size();
            arena.release(entries[index].ptr);
            entries.erase(entries.begin() + index);
        }
        else
        {
            const auto size = std::size_t(rng() % 512 + 1);
            auto* ptr = static_cast<unsigned char*>(arena.allocate(size));
            if (!ptr)
                continue;
            const auto value = static_cast<unsigned char>(rng());
            for (std::size_t i = 0; i < size; ++i)
                ptr[i] = value;
            entries.push_back({ptr, size, value});
        }
    }
    for (const auto& entry : entries)
        arena.release(entry.ptr);
    large = arena.allocate(32000);
    assert(large);
    arena.release(large);
}
