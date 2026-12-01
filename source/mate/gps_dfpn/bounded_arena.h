// Bounded storage for future GPS df-pn tables.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_BOUNDED_ARENA_H_INCLUDED
#define GPS_DFPN_BOUNDED_ARENA_H_INCLUDED

#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>

namespace YaneuraOu::Mate::GpsDfpn {

// 単一スレッド用。確保した領域と管理情報は指定バイト数に収まる。
// プロセス全体のメモリ上限ではない。確保失敗はnullptrで返す。
// 返すポインタはmax_align_tまで整列し、releaseにはこの領域の有効なポインタだけを渡す。
// 個々のオブジェクトの構築・破棄は呼び出し側が行う。
class BoundedArena {
    struct alignas(std::max_align_t) Block {
        std::size_t size; // ヘッダを除く領域のサイズ。
        Block* next;
        bool free;
    };
    static constexpr std::size_t Alignment = alignof(std::max_align_t);
    static_assert(sizeof(Block) % Alignment == 0);

   public:
    explicit BoundedArena(std::size_t bytes) {
        bytes -= bytes % Alignment;
        if (bytes < sizeof(Block) + Alignment)
            return;
        storage_ = std::malloc(bytes);
        if (!storage_)
            return;
        capacity_ = bytes;
        first_ = ::new (storage_) Block{bytes - sizeof(Block), nullptr, true};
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
                block->next = ::new (location) Block{remainder - sizeof(Block), block->next, true};
                block->size = bytes;
            }
            block->free = false;
            return block + 1;
        }
        return nullptr;
    }

    // 隣接する空き領域を結合し、後続の探索で再利用できるようにする。
    void release(void* ptr) {
        if (!ptr)
            return;
        auto* block = static_cast<Block*>(ptr) - 1;
        assert(!block->free);
        block->free = true;
        for (Block* current = first_; current && current->next;)
            if (current->free && current->next->free)
            {
                current->size += sizeof(Block) + current->next->size;
                current->next = current->next->next;
            }
            else
                current = current->next;
    }

    std::size_t capacity() const { return capacity_; }

   private:
    void* storage_ = nullptr;
    Block* first_ = nullptr;
    std::size_t capacity_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_BOUNDED_ARENA_H_INCLUDED
