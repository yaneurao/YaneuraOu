// Bounded storage for future GPS df-pn tables.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_BOUNDED_ARENA_H_INCLUDED
#define GPS_DFPN_BOUNDED_ARENA_H_INCLUDED

#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <new>

namespace YaneuraOu::Mate::GpsDfpn {

// 単一スレッド用。確保した領域と管理情報は指定バイト数に収まる。
// プロセス全体のメモリ上限ではない。確保失敗はnullptrで返す。
// 返すポインタは少なくとも32バイトに整列し、releaseにはこの領域の有効なポインタだけを渡す。
// 個々のオブジェクトの構築・破棄は呼び出し側が行う。
class BoundedArena {
    static constexpr std::size_t Alignment = alignof(std::max_align_t) > 32 ? alignof(std::max_align_t) : 32;
    struct alignas(Alignment) Block {
        std::size_t size; // ヘッダを除く領域のサイズ。
        Block* prev;
        Block* next;
        bool free;
    };
    static_assert(sizeof(Block) % Alignment == 0);

   public:
    explicit BoundedArena(std::size_t bytes) {
        bytes -= bytes % Alignment;
        if (bytes < sizeof(Block) + Alignment)
            return;
        storage_ = std::malloc(bytes);
        if (!storage_)
            return;
        const auto address = reinterpret_cast<std::uintptr_t>(storage_);
        const auto padding = (Alignment - address % Alignment) % Alignment;
        const auto usable = (bytes - padding) / Alignment * Alignment;
        if (usable < sizeof(Block) + Alignment)
        {
            std::free(storage_);
            storage_ = nullptr;
            return;
        }
        capacity_ = usable;
        auto* aligned = static_cast<unsigned char*>(storage_) + padding;
        first_ = ::new (aligned) Block{usable - sizeof(Block), nullptr, nullptr, true};
    }
    ~BoundedArena() { std::free(storage_); }
    BoundedArena(const BoundedArena&) = delete;
    BoundedArena& operator=(const BoundedArena&) = delete;
    BoundedArena(BoundedArena&&) = delete;
    BoundedArena& operator=(BoundedArena&&) = delete;

    // 0バイト、上限超過、または分割できる連続領域がない場合は失敗する。
    void* allocate(std::size_t bytes) {
        if (!bytes || bytes > std::numeric_limits<std::size_t>::max() - (Alignment - 1))
            return nullptr;
        bytes = (bytes + Alignment - 1) / Alignment * Alignment;
        for (Block* block = first_; block; block = block->next)
        {
            if (!block->free || block->size < bytes)
                continue;
            const auto remainder = block->size - bytes;
            if (remainder >= sizeof(Block) + Alignment)
            {
                auto* location = reinterpret_cast<unsigned char*>(block + 1) + bytes;
                auto* split = ::new (location) Block{remainder - sizeof(Block), block, block->next, true};
                if (split->next)
                    split->next->prev = split;
                block->next = split;
                block->size = bytes;
            }
            block->free = false;
            return block + 1;
        }
        return nullptr;
    }

    // 前後の空き領域だけを結合し、後続の探索で再利用できるようにする。
    void release(void* ptr) {
        if (!ptr)
            return;
        auto* block = static_cast<Block*>(ptr) - 1;
        assert(!block->free);
        block->free = true;
        if (block->next && block->next->free)
        {
            Block* next = block->next;
            block->size += sizeof(Block) + next->size;
            block->next = next->next;
            if (block->next)
                block->next->prev = block;
        }
        if (block->prev && block->prev->free)
        {
            Block* prev = block->prev;
            prev->size += sizeof(Block) + block->size;
            prev->next = block->next;
            if (prev->next)
                prev->next->prev = prev;
        }
    }

    std::size_t capacity() const { return capacity_; }

   private:
    void* storage_ = nullptr;
    Block* first_ = nullptr;
    std::size_t capacity_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_BOUNDED_ARENA_H_INCLUDED
