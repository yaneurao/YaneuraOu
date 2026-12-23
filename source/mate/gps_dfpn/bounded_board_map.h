// Bounded board-key index for GPS df-pn tables.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_BOUNDED_BOARD_MAP_H_INCLUDED
#define GPS_DFPN_BOUNDED_BOARD_MAP_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <functional>
#include <limits>
#include <new>
#include <type_traits>

#include "../../extra/bitop.h"
#include "../../extra/key128.h"
#include "../../misc.h"
#include "board_signature_hash.h"
#include "bounded_arena.h"

namespace YaneuraOu::Mate::GpsDfpn {

class RecordList;

// キー、バケットとリスト本体を指定領域に置く単一スレッド用の表。
// 値が確保する追加領域は値自身が管理する。領域はこの表より長く生存すること。
template<typename Value, typename Key = HASH_KEY, typename Hash = std::hash<Key>>
class BoundedBoardMap {
    using Bits = std::atomic<u64>;
    static_assert(sizeof(Bits) == sizeof(u64) && alignof(Bits) <= BoundedArena::allocation_alignment());
    // 書き手は区画ロックで直列化されているため、atomicな読み書きだけでよい。
    static void mark(Bits& word, u64 mask, bool set) {
        const auto old = word.load(std::memory_order_relaxed);
        word.store(set ? old | mask : old & ~mask, std::memory_order_release);
    }
    struct Node {
        Node(const Key& board, Node* following) : key(board), next(following) {}
        Key key;
        Value value;
        Node* next;
    };
    static_assert(alignof(Node) <= BoundedArena::allocation_alignment());
   public:
    explicit BoundedBoardMap(BoundedArena* arena, std::size_t initial_bucket_limit = 4096, bool fixed = false) :
        arena_(arena), fixed_(fixed) {
        if (!arena_)
            return;
        const auto limit = fixed ? (arena_->capacity() / 128) | 1 : arena_->capacity() / 512;
        bucket_count_ = std::max<std::size_t>(1, std::min(initial_bucket_limit, limit));
        // 32bit署名の固定表では、除数 d の逆数 ceil(2^64 / d) を一度だけ求める。
        if constexpr (std::is_same_v<Hash, BoardSignatureHash> && sizeof(std::size_t) == 8)
            if (fixed && bucket_count_ > 1 && bucket_count_ <= UINT32_MAX)
                reciprocal_ = UINT64_MAX / bucket_count_ + 1;
        // 大きな固定表は使用中のバケットだけを初期化・走査する。空きバケットの
        // ポインタは未初期化なので、必ずビットを確認してから参照する。
        // ビット列も同じarenaから確保し、64bit版で表の予算の約1/1024を使う。
        const auto words = fixed && bucket_count_ >= 4096 ? (bucket_count_ + 63) / 64 : 0;
        // 使用ビット列自体も64ワード単位で初回書き込み時に初期化する。
        // 末尾も1区画分確保し、未使用の末尾ビットは常に0に保つ。
        const auto groups = (words + 63) / 64;
        const auto flags = (groups + 63) / 64;
        const auto bytes = (flags + groups * 64) * sizeof(u64);
        auto* storage = static_cast<unsigned char*>(arena_->allocate(bytes + bucket_count_ * sizeof(Node*)));
        if (!storage) {
            bucket_count_ = 0;
            return;
        }
        buckets_ = reinterpret_cast<Node**>(storage + bytes);
        if (words) {
            initialized_ = reinterpret_cast<Bits*>(storage);
            occupied_ = initialized_ + flags;
            for (std::size_t i = 0; i < flags; ++i)
                ::new (static_cast<void*>(&initialized_[i])) Bits(0);
            return;
        }
        for (std::size_t i = 0; i < bucket_count_; ++i)
            ::new (static_cast<void*>(&buckets_[i])) Node*(nullptr);
    }
    ~BoundedBoardMap() {
#if defined(__GLIBCXX__) && !defined(_GLIBCXX_DEBUG)
        // 固定局面表の持駒リストと拡張マスクも同じ専用arena内にある。
        // 通常版libstdc++のforward_listには別途解放する外部資源がない。
        // 通常のclear、GC、別用途の値型では従来どおり全要素を破棄する。
        if constexpr (std::is_same_v<Value, RecordList>)
            if (fixed_ && arena_ && arena_->retiring_positions()) return;
#endif
        clear();
        if (buckets_)
            arena_->release(initialized_ ? static_cast<void*>(initialized_) : static_cast<void*>(buckets_));
    }
    BoundedBoardMap(const BoundedBoardMap&) = delete;
    BoundedBoardMap& operator=(const BoundedBoardMap&) = delete;

    // 固定表はGC中もバケット数とビット列のアドレスが不変。
    // ロック外では空判定だけを行い、ノードの参照はロック取得後にやり直す。
    bool definitely_empty(const Key& key) const {
        if (!fixed_ || !occupied_) return false;
        const auto i = bucket(key);
        if (!initialized(i / 4096)
            || !(occupied_[i / 64].load(std::memory_order_acquire) & (u64(1) << (i % 64))))
            return true;
        // 区画ロックを取る間に固定配列の該当スロットを先読みする。
        // GCで先頭ノードは変わり得るため、ここではポインタ値を読み出さない。
        prefetch(&buckets_[i]);
        return false;
    }

    Value* find(const Key& key) {
        if (!buckets_)
            return nullptr;
        for (Node* node = head(bucket(key)); node; node = node->next)
            if (node->key == key)
                return &node->value;
        return nullptr;
    }
    const Value* find(const Key& key) const {
        return const_cast<BoundedBoardMap*>(this)->find(key);
    }

    // 表の更新を挟まない照会専用。空のバケットも再照会しない。
    using BucketHead = const Node*;
    BucketHead prefetch_bucket_head(const Key& key) const {
        const auto* node = buckets_ ? head(bucket(key)) : nullptr;
#if !defined(NO_PREFETCH)
        if (node) prefetch(node);
#endif
        return node;
    }
    static const Value* find_from(BucketHead node, const Key& key) {
        for (; node; node = node->next)
            if (node->key == key)
                return &node->value;
        return nullptr;
    }

    Value* get_or_create(const Key& key) {
        if (!buckets_)
            return nullptr;
        const auto index = bucket(key);
        auto* first = head(index);
        for (Node* node = first; node; node = node->next)
            if (node->key == key)
                return &node->value;
        void* memory = nullptr;
        if constexpr (std::is_same_v<Value, RecordList>) {
            // 大きな固定表のみ。区画ごとに少数の未構築ノードを保持し、
            // 共有arenaのmutexを盤面追加のたびに取るのを避ける。
            if (occupied_) {
                if (!reserved_count_)
                    reserved_count_ = arena_->allocate_batch<sizeof(Node)>(reserved_);
                if (reserved_count_) memory = reserved_[--reserved_count_];
            } else
                memory = arena_->allocate(sizeof(Node));
        } else
            memory = arena_->allocate(sizeof(Node));
        if (!memory)
            return nullptr;
        Node* node = ::new (memory) Node(key, first);
        ::new (static_cast<void*>(&buckets_[index])) Node*(node);
        if (occupied_ && !first) {
            const auto group = index / 4096;
            if (!initialized(group)) {
                for (std::size_t j = 0; j < 64; ++j)
                    ::new (static_cast<void*>(&occupied_[group * 64 + j])) Bits(0);
                mark(initialized_[group / 64], u64(1) << (group % 64), true);
            }
            mark(occupied_[index / 64], u64(1) << (index % 64), true);
        }
        ++size_;
        if (!fixed_) maybe_expand();
        return &node->value;
    }

    bool erase(const Key& key) {
        if (!buckets_)
            return false;
        const auto index = bucket(key);
        if (!head(index)) return false;
        Node** link = &buckets_[index];
        while (*link)
        {
            Node* node = *link;
            if (node->key == key)
            {
                *link = node->next;
                destroy(node);
                if (occupied_ && !buckets_[index]) mark(occupied_[index / 64], u64(1) << (index % 64), false);
                return true;
            }
            link = &node->next;
        }
        return false;
    }

    template<typename Predicate>
    void erase_if(Predicate predicate) {
        // GCとclearでは未使用の先取り分も他の区画へ返す。
        if constexpr (std::is_same_v<Value, RecordList>)
            flush_reserved();
        for_each_bucket<std::is_same_v<Value, RecordList>>([&](std::size_t i) {
            Node** link = &buckets_[i];
            while (*link)
            {
                Node* node = *link;
                if (predicate(node->value))
                {
                    *link = node->next;
                    if constexpr (std::is_same_v<Value, RecordList>) {
                        // 値の破棄はarenaのロック外で行う。空いた先取り配列を
                        // 区画ロック中だけ返却待ちブロックの保管に使う。
                        node->~Node();
                        --size_;
                        reserved_[reserved_count_++] = node;
                        if (reserved_count_ == BoundedArena::PositionBatchSize) flush_reserved();
                    } else
                        destroy(node);
                }
                else
                    link = &node->next;
            }
            if (occupied_ && !buckets_[i]) mark(occupied_[i / 64], u64(1) << (i % 64), false);
            return false;
        });
        if constexpr (std::is_same_v<Value, RecordList>)
            flush_reserved();
    }
    template<typename Predicate>
    bool any_of(Predicate predicate) const {
        return for_each_bucket([&](std::size_t i) {
            for (const Node* node = buckets_[i]; node; node = node->next)
                if (predicate(node->value)) return true;
            return false;
        });
    }
#if defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)
   private:
    friend class PathTable;
    template<typename, bool> friend class FixedProofDagStudy;
    // 専用領域の一括破棄直前のみ使用。値のデストラクタは呼ばない。
    void abandon_for_arena_discard() {
        buckets_ = nullptr;
        initialized_ = nullptr;
        occupied_ = nullptr;
        bucket_count_ = 0;
        size_ = 0;
        index_exhausted_ = false;
    }
   public:
#endif
    void clear() {
        erase_if([](Value&) { return true; });
        // 一時的な容量不足で拡張できなかった場合も、表の再利用時には再試行する。
        index_exhausted_ = false;
    }

   private:
    bool initialized(std::size_t group) const {
        return initialized_[group / 64].load(std::memory_order_acquire) & (u64(1) << (group % 64));
    }
    Node* head(std::size_t i) const {
        if (occupied_ && (!initialized(i / 4096) || !(occupied_[i / 64].load(std::memory_order_relaxed) & (u64(1) << (i % 64)))))
            return nullptr;
        return buckets_[i];
    }
    template<bool PrefetchHeads = false, typename F>
    bool for_each_bucket(F visit) const {
        if (!size_) return false;
        if (occupied_) {
            for (std::size_t base = 0; base < bucket_count_; base += 4096) {
                if (!initialized(base / 4096)) continue;
                for (std::size_t j = 0; j < 64; ++j) {
                    auto bits = occupied_[base / 64 + j].load(std::memory_order_relaxed);
                    // 局面表のGCでは区画ロック中に使用中の全バケットを走査する。
                    // 64個分の使用ビットを使い、各先頭ノードの記録と末尾のnextを
                    // 先読みする。未使用のスロットは未初期化なので参照しない。
                    if constexpr (PrefetchHeads) {
                        auto ahead = bits;
                        while (ahead) {
                            const auto* node = buckets_[base + j * 64 + pop_lsb(ahead)];
                            prefetch(node);
                            prefetch(&node->next);
                        }
                    }
                    while (bits)
                        if (visit(base + j * 64 + pop_lsb(bits))) return true;
                }
            }
        } else {
            for (std::size_t i = 0; i < bucket_count_; ++i)
                if (visit(i)) return true;
        }
        return false;
    }
    std::size_t bucket(const Key& key) const {
        const auto hash = Hash{}(key);
        // hash と d がともに32bitなら、逆数との積の下位64bitに d を掛けた
        // 上位64bitは hash % d に一致する。可変長の表は従来の除算を使う。
        if constexpr (std::is_same_v<Hash, BoardSignatureHash> && sizeof(std::size_t) == 8)
            if (reciprocal_) return mul_hi64(hash * reciprocal_, bucket_count_);
        return hash % bucket_count_;
    }
    // Node自体は移動せず、探索中に保持しているValueへのポインターを維持する。
    void maybe_expand() {
        // 小さい領域では索引の追加確保が記録やGCに使う容量を圧迫する。
        if (arena_->capacity() < 1024 * 1024 || index_exhausted_ || size_ < bucket_count_) return;
        if (bucket_count_ > std::numeric_limits<std::size_t>::max() / 4) { index_exhausted_ = true; return; }
        const std::size_t count = bucket_count_ * 4;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(Node*)
            || count * sizeof(Node*) > arena_->capacity() / 8) { index_exhausted_ = true; return; }
        auto** next = static_cast<Node**>(arena_->allocate(count * sizeof(Node*)));
        if (!next) { index_exhausted_ = true; return; }
        std::fill_n(next, count, nullptr);
        for (std::size_t i = 0; i < bucket_count_; ++i) {
            Node* node = buckets_[i];
            while (node) {
                Node* following = node->next;
                const auto index = Hash{}(node->key) % count;
                node->next = next[index];
                next[index] = node;
                node = following;
            }
        }
        arena_->release(buckets_);
        buckets_ = next;
        bucket_count_ = count;
    }
    void flush_reserved() {
        if (!reserved_count_) return;
        arena_->release_batch(reserved_, reserved_count_);
        reserved_count_ = 0;
    }
    void destroy(Node* node) {
        node->~Node();
        arena_->release(node);
        --size_;
    }
    void* reserved_[std::is_same_v<Value, RecordList> ? BoundedArena::PositionBatchSize : 8];
    std::size_t reserved_count_ = 0;
    BoundedArena* arena_ = nullptr;
    Node** buckets_ = nullptr;
    Bits* initialized_ = nullptr;
    Bits* occupied_ = nullptr;
    std::size_t bucket_count_ = 0;
    u64 reciprocal_ = 0;
    std::size_t size_ = 0;
    const bool fixed_;
    bool index_exhausted_ = false;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_BOUNDED_BOARD_MAP_H_INCLUDED
