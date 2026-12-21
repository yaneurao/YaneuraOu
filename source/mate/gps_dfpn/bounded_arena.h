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
#include <mutex>

#include "../../memory.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 単一スレッド用。確保した領域と管理情報は指定バイト数に収まる。
// プロセス全体のメモリ上限ではない。確保失敗はnullptrで返す。
// 返すポインタは少なくとも32バイトに整列し、releaseにはこの領域の有効なポインタだけを渡す。
// 個々のオブジェクトの構築・破棄は呼び出し側が行う。
class BoundedArena {
    static constexpr std::size_t Alignment = alignof(std::max_align_t) > 32 ? alignof(std::max_align_t) : 32;
    static constexpr std::size_t FreeFlag = 1;
    struct alignas(Alignment) Block {
        // サイズはAlignmentの倍数なので、最下位bitを空き状態に使う。
        std::size_t size_and_flags;
        Block* prev;
        Block* next;
        std::size_t size() const { return size_and_flags & ~FreeFlag; }
        bool is_free() const { return bool(size_and_flags & FreeFlag); }
        void set_size(std::size_t bytes) { size_and_flags = bytes | (size_and_flags & FreeFlag); }
    };
    // 空きブロックのpayload内にのみ存在する。確保中には使用しない。
    struct FreeLinks {
        Block* free_prev;
        Block* free_next;
    };
    static_assert(sizeof(Block) % Alignment == 0);
    static_assert(sizeof(FreeLinks) <= Alignment);

   public:
    // 各割り当てで必要となる管理領域と整列の最大追加バイト数。
    static constexpr std::size_t max_allocation_overhead() { return sizeof(Block) + Alignment - 1; }
    static constexpr std::size_t minimum_capacity() { return sizeof(Block) + Alignment; }
    static constexpr std::size_t allocation_alignment() { return Alignment; }

    // usageとpeakは別々のatomicを渡す。同一ならusageのみ更新する。
    explicit BoundedArena(std::size_t bytes, std::atomic<std::size_t>* usage = nullptr,
                          std::atomic<std::size_t>* peak = nullptr) : usage_(usage), peak_(peak == usage ? nullptr : peak) {
        if (peak_) peak_->store(0, std::memory_order_relaxed);
        publish_usage();
        bytes -= bytes % Alignment;
        if (bytes < sizeof(Block) + Alignment)
            return;
        storage_ = std_aligned_alloc(Alignment, bytes);
        if (!storage_)
            return;
        capacity_ = bytes;
        free_head_ = ::new (storage_) Block{(bytes - sizeof(Block)) | FreeFlag, nullptr, nullptr};
        ::new (static_cast<void*>(free_head_ + 1)) FreeLinks{nullptr, nullptr};
    }
    ~BoundedArena() {
        std_aligned_free(storage_);
        used_ = 0;
        publish_usage();
    }
    BoundedArena(const BoundedArena&) = delete;
    BoundedArena& operator=(const BoundedArena&) = delete;
    BoundedArena(BoundedArena&&) = delete;
    BoundedArena& operator=(BoundedArena&&) = delete;

    // 0バイト、上限超過、または分割できる連続領域がない場合は失敗する。
    void* allocate(std::size_t bytes) {
        std::unique_lock<std::mutex> guard;
        if (shared_mutex_) guard = std::unique_lock<std::mutex>(*shared_mutex_);
        if (!bytes || bytes > std::numeric_limits<std::size_t>::max() - (Alignment - 1))
            return nullptr;
        bytes = (bytes + Alignment - 1) / Alignment * Alignment;
        for (Block* block = free_head_; block; block = links(block).free_next)
        {
            if (block->size() < bytes)
                continue;
            const auto remainder = block->size() - bytes;
            const auto consumed = sizeof(Block)
                + (remainder >= sizeof(Block) + Alignment ? bytes : block->size());
            // 同じ予算から標準アロケーターで確保した領域も数える。
            if (used_ > capacity_ || consumed > capacity_ - used_)
                continue;
            remove_free(block);
            if (remainder >= sizeof(Block) + Alignment)
            {
                auto* location = reinterpret_cast<unsigned char*>(block + 1) + bytes;
                auto* split = ::new (location) Block{(remainder - sizeof(Block)) | FreeFlag, block, block->next};
                if (split->next)
                    split->next->prev = split;
                block->next = split;
                block->set_size(bytes);
                add_free(split);
            }
            block->size_and_flags &= ~FreeFlag;
            used_ += sizeof(Block) + block->size();
            publish_usage();
            return block + 1;
        }
        return nullptr;
    }

    // 標準アロケーターのヒープ確保を同じHash予算に計上する。
    // 戻り値がtrueの場合、確保失敗時・解放時に必ずrelease_externalを呼ぶ。
    bool reserve_external(std::size_t bytes) {
        std::unique_lock<std::mutex> guard;
        if (shared_mutex_) guard = std::unique_lock<std::mutex>(*shared_mutex_);
        if (!bytes || used_ > capacity_ || bytes > capacity_ - used_) return false;
        used_ += bytes;
        external_used_ += bytes;
        publish_usage();
        return true;
    }
    void release_external(std::size_t bytes) {
        std::unique_lock<std::mutex> guard;
        if (shared_mutex_) guard = std::unique_lock<std::mutex>(*shared_mutex_);
        assert(bytes <= external_used_ && bytes <= used_);
        external_used_ -= bytes;
        used_ -= bytes;
        publish_usage();
    }

    // 前後の空き領域だけを結合し、後続の探索で再利用できるようにする。
    void release(void* ptr) {
        if (!ptr) return;
        std::unique_lock<std::mutex> guard;
        if (shared_mutex_) guard = std::unique_lock<std::mutex>(*shared_mutex_);
        auto* block = static_cast<Block*>(ptr) - 1;
        assert(!block->is_free() && used_ >= sizeof(Block) + block->size());
        used_ -= sizeof(Block) + block->size();
        block->size_and_flags |= FreeFlag;
        if (block->next && block->next->is_free())
        {
            Block* next = block->next;
            remove_free(next);
            block->set_size(block->size() + sizeof(Block) + next->size());
            block->next = next->next;
            if (block->next)
                block->next->prev = block;
        }
        if (block->prev && block->prev->is_free())
        {
            Block* prev = block->prev;
            remove_free(prev);
            prev->set_size(prev->size() + sizeof(Block) + block->size());
            prev->next = block->next;
            if (prev->next)
                prev->next->prev = prev;
            block = prev;
        }
        add_free(block);
        publish_usage();
    }

#if defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)
   private:
    friend class PathTable;
    // 領域を専有し、残るオブジェクトの外部資源と参照がない場合に限る。
    bool can_discard_all() const { return storage_ && !shared_mutex_; }
    void discard_all() {
        assert(can_discard_all());
        assert(external_used_ == 0);
        free_head_ = ::new (storage_) Block{(capacity_ - sizeof(Block)) | FreeFlag, nullptr, nullptr};
        ::new (static_cast<void*>(free_head_ + 1)) FreeLinks{nullptr, nullptr};
        used_ = 0;
        publish_usage();
    }
   public:
#endif

    // 所有者が、利用中のスレッドがないときに設定・解除する。
    void set_shared_mutex(std::mutex* mutex) { shared_mutex_ = mutex; }
    std::size_t capacity() const { return capacity_; }
    // 最大使用量の監視が未設定なら0。共有時もatomic経由で参照する。
    std::size_t peak_usage() const { return peak_ ? peak_->load(std::memory_order_relaxed) : 0; }
    // 所有スレッドからのみ参照する。
    std::size_t used() const { return used_; }
    // arenaの所有スレッドから呼ぶ。進捗の初期化後に現在値を再通知できる。
    void refresh_usage() const { publish_usage(); }
    bool observes_usage(const std::atomic<std::size_t>* observer) const { return observer && usage_ == observer; }
    bool observes_peak(const std::atomic<std::size_t>* observer) const { return observer && peak_ == observer; }

   private:
    void publish_usage() const {
        if (usage_)
            usage_->store(used_, std::memory_order_relaxed);
        // arenaの所有スレッドだけが値を更新し、他のスレッドは読むだけ。
        if (peak_ && peak_->load(std::memory_order_relaxed) < used_)
            peak_->store(used_, std::memory_order_relaxed);
    }
    static FreeLinks& links(Block* block) { return *reinterpret_cast<FreeLinks*>(block + 1); }
    void add_free(Block* block) {
        assert(block->is_free() && block->size() >= sizeof(FreeLinks));
        ::new (static_cast<void*>(block + 1)) FreeLinks{nullptr, free_head_};
        if (free_head_)
            links(free_head_).free_prev = block;
        free_head_ = block;
    }
    void remove_free(Block* block) {
        assert(block->is_free());
        const auto previous = links(block).free_prev;
        const auto next = links(block).free_next;
        if (previous)
            links(previous).free_next = next;
        else
            free_head_ = next;
        if (next)
            links(next).free_prev = previous;
    }
    void* storage_ = nullptr;
    Block* free_head_ = nullptr;
    std::mutex* shared_mutex_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t used_ = 0;
    std::size_t external_used_ = 0;
    std::atomic<std::size_t>* usage_ = nullptr;
    std::atomic<std::size_t>* peak_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_BOUNDED_ARENA_H_INCLUDED
