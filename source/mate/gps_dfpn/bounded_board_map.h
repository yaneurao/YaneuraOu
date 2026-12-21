// Bounded board-key index for experimental GPS df-pn tables.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_BOUNDED_BOARD_MAP_H_INCLUDED
#define GPS_DFPN_BOUNDED_BOARD_MAP_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <new>

#include "../../extra/key128.h"
#include "../../misc.h"
#include "bounded_arena.h"

namespace YaneuraOu::Mate::GpsDfpn {

// キー、バケットとリスト本体を指定領域に置く単一スレッド用の表。
// 値が確保する追加領域は値自身が管理する。領域はこの表より長く生存すること。
template<typename Value, typename Key = HASH_KEY, typename Hash = std::hash<Key>>
class BoundedBoardMap {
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
        buckets_ = static_cast<Node**>(arena_->allocate(bucket_count_ * sizeof(Node*)));
        if (!buckets_)
        {
            bucket_count_ = 0;
            return;
        }
        for (std::size_t i = 0; i < bucket_count_; ++i)
            ::new (static_cast<void*>(&buckets_[i])) Node*(nullptr);
    }
    ~BoundedBoardMap() {
        clear();
        if (buckets_)
            arena_->release(buckets_);
    }
    BoundedBoardMap(const BoundedBoardMap&) = delete;
    BoundedBoardMap& operator=(const BoundedBoardMap&) = delete;

    Value* find(const Key& key) {
        if (!buckets_)
            return nullptr;
        for (Node* node = buckets_[bucket(key)]; node; node = node->next)
            if (node->key == key)
                return &node->value;
        return nullptr;
    }
    const Value* find(const Key& key) const {
        return const_cast<BoundedBoardMap*>(this)->find(key);
    }

    void prefetch_bucket_head(const Key& key) const {
#if !defined(NO_PREFETCH)
        if (buckets_)
            if (const auto* node = buckets_[bucket(key)]) prefetch(node);
#else
        (void) key;
#endif
    }

    Value* get_or_create(const Key& key) {
        if (!buckets_)
            return nullptr;
        const auto index = bucket(key);
        for (Node* node = buckets_[index]; node; node = node->next)
            if (node->key == key)
                return &node->value;
        void* memory = arena_->allocate(sizeof(Node));
        if (!memory)
            return nullptr;
        Node* node = ::new (memory) Node(key, buckets_[index]);
        buckets_[index] = node;
        ++size_;
        if (!fixed_) maybe_expand();
        return &node->value;
    }

    bool erase(const Key& key) {
        if (!buckets_)
            return false;
        Node** link = &buckets_[bucket(key)];
        while (*link)
        {
            Node* node = *link;
            if (node->key == key)
            {
                *link = node->next;
                destroy(node);
                return true;
            }
            link = &node->next;
        }
        return false;
    }

    template<typename Predicate>
    void erase_if(Predicate predicate) {
        for (std::size_t i = 0; i < bucket_count_; ++i)
        {
            Node** link = &buckets_[i];
            while (*link)
            {
                Node* node = *link;
                if (predicate(node->value))
                {
                    *link = node->next;
                    destroy(node);
                }
                else
                    link = &node->next;
            }
        }
    }
    template<typename Predicate>
    bool any_of(Predicate predicate) const {
        for (std::size_t i = 0; i < bucket_count_; ++i)
            for (const Node* node = buckets_[i]; node; node = node->next)
                if (predicate(node->value)) return true;
        return false;
    }
#if defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)
   private:
    friend class PathTable;
    // 専用領域の一括破棄直前のみ使用。値のデストラクタは呼ばない。
    void abandon_for_arena_discard() {
        buckets_ = nullptr;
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
    std::size_t bucket(const Key& key) const { return Hash{}(key) % bucket_count_; }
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
    void destroy(Node* node) {
        node->~Node();
        arena_->release(node);
        --size_;
    }
    BoundedArena* arena_ = nullptr;
    Node** buckets_ = nullptr;
    std::size_t bucket_count_ = 0;
    std::size_t size_ = 0;
    const bool fixed_;
    bool index_exhausted_ = false;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_BOUNDED_BOARD_MAP_H_INCLUDED
