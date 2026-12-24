// Bounded storage for GPS df-pn tables.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_BOUNDED_ARENA_H_INCLUDED
#define GPS_DFPN_BOUNDED_ARENA_H_INCLUDED

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <new>
#include <mutex>

#if defined(__linux__) && !defined(__ANDROID__)
#include <sys/mman.h>
#endif

#include "../../extra/key128.h"
#include "../../memory.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 共有時は所有者がmutexを設定する。確保した領域と管理情報は指定バイト数に収まる。
// プロセス全体のメモリ上限ではない。確保失敗はnullptrで返す。
// 返すポインタはallocation_alignment() バイトに整列し、releaseにはこの領域の有効なポインタだけを渡す。
// 個々のオブジェクトの構築・破棄は呼び出し側が行う。
class BoundedArena {
    // 256bit局面キーの32バイト整列も維持する。通常の64bit版は16バイト。
    static constexpr std::size_t Alignment = std::max({alignof(std::max_align_t), alignof(HASH_KEY), 2 * sizeof(void*)});
    static constexpr std::size_t FreeFlag = 1;
    struct alignas(Alignment) Block {
        // サイズはAlignmentの倍数なので、最下位bitを空き状態に使う。
        std::size_t size_and_flags;
        Block* prev;
        // 後続ブロックの位置はサイズから復元できるため、格納しない。
        std::size_t size() const { return size_and_flags & ~FreeFlag; }
        bool is_free() const { return bool(size_and_flags & FreeFlag); }
        void set_size(std::size_t bytes) { size_and_flags = bytes | (size_and_flags & FreeFlag); }
    };
    // 空きブロックのpayload内にのみ存在する。確保中には使用しない。
    struct FreeLinks {
        Block* free_prev;
        Block* free_next;
    };
    static_assert(sizeof(Block) == Alignment);
    static_assert(sizeof(FreeLinks) <= Alignment);

   public:
    // 各割り当てで必要となる管理領域と整列の最大追加バイト数。
    static constexpr std::size_t max_allocation_overhead() { return sizeof(Block) + Alignment - 1; }
    static constexpr std::size_t minimum_capacity() { return sizeof(Block) + Alignment; }
    static constexpr std::size_t allocation_alignment() { return Alignment; }

    // storageを渡す場合は所有者が寿命を管理する。各探索で管理情報を作り直し、
    // 前回の記録や空きリストは引き継がない。領域は他のarenaと重ねない。
    // usageとpeakは別々のatomicを渡す。同一ならusageのみ更新する。
    explicit BoundedArena(std::size_t bytes, std::atomic<std::size_t>* usage = nullptr,
                          std::atomic<std::size_t>* peak = nullptr, void* storage = nullptr) :
        owns_storage_(!storage), usage_(usage), peak_(peak == usage ? nullptr : peak) {
        assert(reinterpret_cast<std::uintptr_t>(storage) % Alignment == 0);
        if (peak_) peak_->store(0, std::memory_order_relaxed);
        publish_usage();
        bytes -= bytes % Alignment;
        if (bytes < sizeof(Block) + Alignment)
            return;
        storage_ = storage ? storage : std_aligned_alloc(Alignment, bytes);
        if (!storage_)
            return;
        capacity_ = bytes;
#if defined(__linux__) && !defined(__ANDROID__) && defined(MADV_POPULATE_WRITE)
        if (bytes >= 512ULL * 1024 * 1024 && reinterpret_cast<std::uintptr_t>(storage_) % PageSize == 0)
            next_page_ = PageSize;
#endif
        free_.fill(nullptr);
        add_free(::new (storage_) Block{(bytes - sizeof(Block)) | FreeFlag, nullptr});
    }
    ~BoundedArena() {
        if (owns_storage_) std_aligned_free(storage_);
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
        auto* result = allocate_locked(bytes);
        if (result) publish_usage();
        return result;
    }

    // 盤面索引と持駒リストで共有する予約数。256区画への先取りが
    // 小さい表を圧迫しないよう、512MiB未満の領域では従来の8件までとする。
    static constexpr std::size_t PositionBatchSize = 32;

    // 局面表の区画ロックの下で呼ぶ。各ブロックは通常どおり個別に解放できる。
    // 共有領域に十分な空きがある間だけ先取りし、残り少なければ1件だけ確保する。
    template<std::size_t Bytes, std::size_t N>
    std::size_t allocate_batch(void* (&blocks)[N]) {
        return allocate_batch(blocks, Bytes);
    }
    template<std::size_t N>
    std::size_t allocate_batch(void* (&blocks)[N], std::size_t bytes) {
        std::unique_lock<std::mutex> guard;
        if (shared_mutex_) guard = std::unique_lock<std::mutex>(*shared_mutex_);
        const auto limit = capacity_ < 512ULL * 1024 * 1024 ? std::min<std::size_t>(N, 8) : N;
        const auto count = shared_mutex_ && capacity_ - used_ > capacity_ / 8 ? limit : 1;
        // 連続領域があれば空きリストの検索と分割を1回にまとめる。
        // 各ブロックは従来どおり個別に解放できる。断片化時は小さい空きも使う。
        if (count > 1 && bytes && bytes <= std::numeric_limits<std::size_t>::max() / N - sizeof(Block) - (Alignment - 1)) {
            const auto payload = (bytes + Alignment - 1) / Alignment * Alignment;
            const auto stride = sizeof(Block) + payload;
            const auto total = stride * count - sizeof(Block);
            if (free_[LargeBin] && free_[LargeBin]->size() >= total) {
                auto* first = static_cast<Block*>(allocate_locked(total, false)) - 1;
                const auto tail = first->size() - (count - 1) * stride;
                auto* following = next_block(first);
                first->set_size(payload);
                blocks[0] = first + 1;
                auto* prev = first;
                for (std::size_t i = 1; i < count; ++i) {
                    auto* location = reinterpret_cast<unsigned char*>(first) + i * stride;
                    prev = ::new (location) Block{i + 1 == count ? tail : payload, prev};
                    blocks[i] = prev + 1;
                }
                if (following) following->prev = prev;
                publish_usage();
#if defined(__linux__) && !defined(__ANDROID__) && defined(MADV_POPULATE_WRITE)
                // 共有表の次の大ページを準備する。分割時に初めて書き込むと、
                // ページの割り当て中に他の全区画のメモリ確保まで止まってしまう。
                // 予約位置だけをロック内で進め、OSへの依頼中は共有ロックを離す。
                if (used_ >= next_page_ - PageSize && next_page_ <= capacity_ - PageSize) {
                    auto* page = static_cast<unsigned char*>(storage_) + next_page_;
                    next_page_ += PageSize;
                    guard.unlock();
                    if (madvise(page, PageSize, MADV_POPULATE_WRITE) != 0) {
                        // 未対応のカーネル等では従来の初回書き込みに任せる。
                        guard.lock();
                        next_page_ = std::numeric_limits<std::size_t>::max();
                    }
                }
#endif
                return count;
            }
        }
        std::size_t i = 0;
        for (; i < count; ++i) {
            blocks[i] = allocate_locked(bytes, i == 0);
            if (!blocks[i]) break;
        }
        if (i) publish_usage();
        return i;
    }

   private:
    void* allocate_locked(std::size_t bytes, bool required = true) {
        if (!bytes || bytes > std::numeric_limits<std::size_t>::max() - (Alignment - 1))
            return nullptr;
        bytes = (bytes + Alignment - 1) / Alignment * Alignment;
        Block* block = nullptr;
        for (auto i = bin(bytes); i < free_.size() && !block; ++i) {
            block = free_[i];
            while (block && block->size() < bytes) block = links(block).free_next;
        }
        if (block)
        {
            const auto remainder = block->size() - bytes;
            remove_free(block);
            if (remainder >= sizeof(Block) + Alignment)
            {
                auto* location = reinterpret_cast<unsigned char*>(block + 1) + bytes;
                auto* split = ::new (location) Block{(remainder - sizeof(Block)) | FreeFlag, block};
                if (auto* following = next_block(split))
                    following->prev = split;
                block->set_size(bytes);
                add_free(split);
            }
            block->size_and_flags &= ~FreeFlag;
            used_ += sizeof(Block) + block->size();
            return block + 1;
        }
        if (required) allocation_failed_ = true;
        return nullptr;
    }

   public:
    // 有効なサイズの要求に応じられなかった履歴。GC後の再試行で成功しても残す。
    // 共有時は全ワーカーの終了後にのみ読む。
    bool allocation_failed() const { return allocation_failed_; }

    // 前後の空き領域だけを結合し、後続の探索で再利用できるようにする。
    void release(void* ptr) {
        if (!ptr) return;
        std::unique_lock<std::mutex> guard;
        if (shared_mutex_) guard = std::unique_lock<std::mutex>(*shared_mutex_);
        release_locked(ptr);
        publish_usage();
    }

    // GCで複数の盤面を返すとき、共有ロックと使用量の通知を一度にまとめる。
    // 各ブロックは通常のreleaseと同じ順序で結合する。
    void release_batch(void* const* blocks, std::size_t count) {
        if (!count) return;
        std::unique_lock<std::mutex> guard;
        if (shared_mutex_) guard = std::unique_lock<std::mutex>(*shared_mutex_);
        for (std::size_t i = 0; i < count; ++i) release_locked(blocks[i]);
        publish_usage();
    }

   private:
    void release_locked(void* ptr) {
        auto* block = static_cast<Block*>(ptr) - 1;
        assert(!block->is_free() && used_ >= sizeof(Block) + block->size());
        used_ -= sizeof(Block) + block->size();
        block->size_and_flags |= FreeFlag;
        if (auto* next = next_block(block); next && next->is_free())
        {
            remove_free(next);
            block->set_size(block->size() + sizeof(Block) + next->size());
            if (auto* following = next_block(block))
                following->prev = block;
        }
        if (block->prev && block->prev->is_free())
        {
            Block* prev = block->prev;
            remove_free(prev);
            prev->set_size(prev->size() + sizeof(Block) + block->size());
            if (auto* following = next_block(prev))
                following->prev = prev;
            block = prev;
        }
        add_free(block);
    }

   public:
#if defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)
   private:
    friend class PathTable;
    template<typename, bool> friend class FixedProofDagStudy;
    // 領域を専有し、残るオブジェクトの外部資源と参照がない場合に限る。
    bool can_discard_all() const { return storage_ && !shared_mutex_; }
    void discard_all() {
        assert(can_discard_all());
        free_.fill(nullptr);
        add_free(::new (storage_) Block{(capacity_ - sizeof(Block)) | FreeFlag, nullptr});
        used_ = 0;
        publish_usage();
    }
   public:
#endif

    // 全ワーカー終了後、局面表専用の領域をそのまま破棄する場合にだけ指定する。
    // 以後は表の参照・追加・領域の再利用を行わず、表に続いてarenaを破棄する。
    void retire_position_storage() { retiring_positions_ = true; }
    bool retiring_positions() const { return retiring_positions_; }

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
    Block* next_block(Block* block) const {
        auto* next = reinterpret_cast<unsigned char*>(block + 1) + block->size();
        if (next == static_cast<unsigned char*>(storage_) + capacity_) return nullptr;
        return std::launder(reinterpret_cast<Block*>(next));
    }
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
        auto& head = free_[bin(block->size())];
        ::new (static_cast<void*>(block + 1)) FreeLinks{nullptr, head};
        if (head)
            links(head).free_prev = block;
        head = block;
    }
    void remove_free(Block* block) {
        assert(block->is_free());
        const auto previous = links(block).free_prev;
        const auto next = links(block).free_next;
        if (previous)
            links(previous).free_next = next;
        else
            free_[bin(block->size())] = next;
        if (next)
            links(next).free_prev = previous;
    }
#if defined(__linux__) && !defined(__ANDROID__) && defined(MADV_POPULATE_WRITE)
    static constexpr std::size_t PageSize = 2 * 1024 * 1024;
    std::size_t next_page_ = std::numeric_limits<std::size_t>::max();
#endif
    void* storage_ = nullptr;
    // 通常の表ノードはサイズ別に再利用する。大きな連続領域だけを同じリストで扱う。
    static constexpr std::size_t LargeBin = 8;
    static std::size_t bin(std::size_t bytes) {
        const auto index = bytes / Alignment - 1;
        return index < LargeBin ? index : LargeBin;
    }
    std::array<Block*, LargeBin + 1> free_{};
    std::mutex* shared_mutex_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t used_ = 0;
    bool allocation_failed_ = false;
    const bool owns_storage_;
    bool retiring_positions_ = false;
    std::atomic<std::size_t>* usage_ = nullptr;
    std::atomic<std::size_t>* peak_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_BOUNDED_ARENA_H_INCLUDED
