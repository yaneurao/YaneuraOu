// Bounded storage for future GPS df-pn tables.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_BOUNDED_ARENA_H_INCLUDED
#define GPS_DFPN_BOUNDED_ARENA_H_INCLUDED

#include <atomic>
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
        Block* free_prev;
        Block* free_next;
        bool free;
    };
    static_assert(sizeof(Block) % Alignment == 0);

   public:
    explicit BoundedArena(std::size_t bytes, std::atomic<std::size_t>* usage = nullptr) : usage_(usage) {
        publish_usage();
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
        free_head_ = ::new (aligned) Block{usable - sizeof(Block), nullptr, nullptr, nullptr, nullptr, true};
    }
    ~BoundedArena() {
        std::free(storage_);
        used_ = 0;
        publish_usage();
    }
    BoundedArena(const BoundedArena&) = delete;
    BoundedArena& operator=(const BoundedArena&) = delete;
    BoundedArena(BoundedArena&&) = delete;
    BoundedArena& operator=(BoundedArena&&) = delete;

    // 0バイト、上限超過、または分割できる連続領域がない場合は失敗する。
    void* allocate(std::size_t bytes) {
        if (!bytes || bytes > std::numeric_limits<std::size_t>::max() - (Alignment - 1))
            return nullptr;
        bytes = (bytes + Alignment - 1) / Alignment * Alignment;
        for (Block* block = free_head_; block; block = block->free_next)
        {
            if (block->size < bytes)
                continue;
            remove_free(block);
            const auto remainder = block->size - bytes;
            if (remainder >= sizeof(Block) + Alignment)
            {
                auto* location = reinterpret_cast<unsigned char*>(block + 1) + bytes;
                auto* split = ::new (location) Block{remainder - sizeof(Block), block, block->next,
                                                       nullptr, nullptr, true};
                if (split->next)
                    split->next->prev = split;
                block->next = split;
                block->size = bytes;
                add_free(split);
            }
            block->free = false;
            used_ += sizeof(Block) + block->size;
            publish_usage();
            return block + 1;
        }
        return nullptr;
    }

    // 前後の空き領域だけを結合し、後続の探索で再利用できるようにする。
    void release(void* ptr) {
        if (!ptr)
            return;
        auto* block = static_cast<Block*>(ptr) - 1;
        assert(!block->free && used_ >= sizeof(Block) + block->size);
        used_ -= sizeof(Block) + block->size;
        block->free = true;
        if (block->next && block->next->free)
        {
            Block* next = block->next;
            remove_free(next);
            block->size += sizeof(Block) + next->size;
            block->next = next->next;
            if (block->next)
                block->next->prev = block;
        }
        if (block->prev && block->prev->free)
        {
            Block* prev = block->prev;
            remove_free(prev);
            prev->size += sizeof(Block) + block->size;
            prev->next = block->next;
            if (prev->next)
                prev->next->prev = prev;
            block = prev;
        }
        add_free(block);
        publish_usage();
    }

    std::size_t capacity() const { return capacity_; }

   private:
    void publish_usage() {
        if (usage_)
            usage_->store(used_, std::memory_order_relaxed);
    }
    void add_free(Block* block) {
        assert(block->free);
        block->free_prev = nullptr;
        block->free_next = free_head_;
        if (free_head_)
            free_head_->free_prev = block;
        free_head_ = block;
    }
    void remove_free(Block* block) {
        assert(block->free);
        if (block->free_prev)
            block->free_prev->free_next = block->free_next;
        else
            free_head_ = block->free_next;
        if (block->free_next)
            block->free_next->free_prev = block->free_prev;
        block->free_prev = block->free_next = nullptr;
    }
    void* storage_ = nullptr;
    Block* free_head_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t used_ = 0;
    std::atomic<std::size_t>* usage_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_BOUNDED_ARENA_H_INCLUDED
