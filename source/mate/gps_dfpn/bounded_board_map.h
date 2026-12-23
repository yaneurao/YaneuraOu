// Bounded board-key index for GPS df-pn tables.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_BOUNDED_BOARD_MAP_H_INCLUDED
#define GPS_DFPN_BOUNDED_BOARD_MAP_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <new>
#include <utility>

#include "../../extra/key128.h"
#include "../../misc.h"
#include "bounded_arena.h"

namespace YaneuraOu::Mate::GpsDfpn {

// ExternalLoadEighths が 0 なら指定領域内、正ならヒープ上に確保する。
// 後者の拡張閾値はバケット数の ExternalLoadEighths / 8。
// 値が確保する追加領域は値自身が管理する。領域はこの表より長く生存すること。
template<typename Value, typename Key = HASH_KEY, typename Hash = std::hash<Key>,
         unsigned ExternalLoadEighths = 0>
class BoundedBoardMap {
    struct Node {
        template<typename... Args>
        Node(const Key& board, Node* following, Args&&... args)
            : key(board), value(std::forward<Args>(args)...), next(following) {}
        Key key;
        Value value;
        Node* next;
    };
    static_assert(ExternalLoadEighths <= 8);
    static_assert(alignof(Node) <= BoundedArena::allocation_alignment());
   public:
    BoundedBoardMap() : BoundedBoardMap(nullptr) { static_assert(ExternalLoadEighths > 0); }
    explicit BoundedBoardMap(BoundedArena* arena, std::size_t initial_bucket_limit = 4096) : arena_(arena) {
        if constexpr (ExternalLoadEighths) return;  // 初回挿入まで確保しない。
        if (!arena_)
            return;
        bucket_count_ = std::max<std::size_t>(1, std::min(initial_bucket_limit, arena_->capacity() / 512));
        buckets_ = static_cast<Node**>(arena_->allocate(bucket_count_ * sizeof(Node*)));
        if (!buckets_)
        {
            bucket_count_ = 0;
            return;
        }
        for (std::size_t i = 0; i < bucket_count_; ++i)
            ::new (static_cast<void*>(&buckets_[i])) Node*(nullptr);
    }
    ~BoundedBoardMap() { abandon_for_arena_discard(); }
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

    std::size_t size() const { return size_; }
    template<typename... Args>
    Value* get_or_create(const Key& key, Args&&... args) {
        if (!buckets_) {
            if constexpr (!ExternalLoadEighths) return nullptr;
            else if (!reserve(1)) return nullptr;
        }
        const auto index = bucket(key);
        for (Node* node = buckets_[index]; node; node = node->next)
            if (node->key == key)
                return &node->value;
        void* memory = allocate(sizeof(Node));
        if (!memory)
            return nullptr;
        Node* node = ::new (memory) Node(key, buckets_[index], std::forward<Args>(args)...);
        buckets_[index] = node;
        ++size_;
        maybe_expand();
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
    void prefetch_bucket_head(const Key& key) const {
#if !defined(NO_PREFETCH)
        if (size_) prefetch(buckets_[bucket(key)]);
#else
        (void) key;
#endif
    }
    bool reserve(std::size_t count) {
        static_assert(ExternalLoadEighths > 0);
        if (retired_ || count > std::numeric_limits<std::size_t>::max() / 8) return false;
        if (count <= threshold()) return true;
        // 奇数にして、手番で最下位ビットが固定されたキーも分散させる。
        const auto needed = (count * 8 + ExternalLoadEighths - 1) / ExternalLoadEighths;
        return rehash(std::max<std::size_t>(17, needed | 1));
    }
    void abandon_for_arena_discard() {
        clear();
        if (buckets_) release(buckets_, bucket_count_ * sizeof(Node*));
        buckets_ = nullptr;
        bucket_count_ = 0;
        retired_ = true;
    }
    void clear() {
        erase_if([](Value&) { return true; });
        // 一時的な容量不足で拡張できなかった場合も、表の再利用時には再試行する。
        index_exhausted_ = false;
    }

   private:
    void* allocate(std::size_t bytes) {
        if constexpr (!ExternalLoadEighths) return arena_->allocate(bytes);
        if (arena_ && !arena_->reserve_external(bytes)) return nullptr;
        void* ptr;
        if constexpr (alignof(Node) > __STDCPP_DEFAULT_NEW_ALIGNMENT__)
            ptr = ::operator new(bytes, std::align_val_t(alignof(Node)), std::nothrow);
        else ptr = ::operator new(bytes, std::nothrow);
        if (!ptr && arena_) arena_->release_external(bytes);
        return ptr;
    }
    void release(void* ptr, std::size_t bytes) {
        if constexpr (ExternalLoadEighths) {
            if constexpr (alignof(Node) > __STDCPP_DEFAULT_NEW_ALIGNMENT__)
                ::operator delete(ptr, std::align_val_t(alignof(Node)));
            else ::operator delete(ptr);
            if (arena_) arena_->release_external(bytes);
        } else arena_->release(ptr);
    }
    std::size_t threshold() const {
        return bucket_count_ / 8 * ExternalLoadEighths + bucket_count_ % 8 * ExternalLoadEighths / 8;
    }
    std::size_t bucket(const Key& key) const { return Hash{}(key) % bucket_count_; }
    // Node自体は移動せず、探索中に保持しているValueへのポインターを維持する。
    void maybe_expand() {
        if constexpr (ExternalLoadEighths) {
            if (size_ > threshold() && !index_exhausted_)
                index_exhausted_ = !rehash(bucket_count_ * 2 + 1);
            return;
        }
        // 小さい領域では索引の追加確保が記録やGCに使う容量を圧迫する。
        if (arena_->capacity() < 1024 * 1024 || index_exhausted_ || size_ < bucket_count_) return;
        if (bucket_count_ > std::numeric_limits<std::size_t>::max() / 4) { index_exhausted_ = true; return; }
        const std::size_t count = bucket_count_ * 4;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(Node*)
            || count * sizeof(Node*) > arena_->capacity() / 8) { index_exhausted_ = true; return; }
        index_exhausted_ = !rehash(count);
    }
    bool rehash(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(Node*)) return false;
        auto** next = static_cast<Node**>(allocate(count * sizeof(Node*)));
        if (!next) return false;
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
        if (buckets_) release(buckets_, bucket_count_ * sizeof(Node*));
        buckets_ = next;
        bucket_count_ = count;
        return true;
    }
    void destroy(Node* node) {
        node->~Node();
        release(node, sizeof(Node));
        --size_;
    }
    BoundedArena* arena_ = nullptr;
    Node** buckets_ = nullptr;
    std::size_t bucket_count_ = 0;
    std::size_t size_ = 0;
    bool index_exhausted_ = false;
    bool retired_ = false;
};

// 補助表は必要になったときだけバケットを確保し、キー全体を照合する。
template<typename Key, typename Value>
using AuxiliaryMap = BoundedBoardMap<Value, Key, std::hash<Key>, 8>;

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_BOUNDED_BOARD_MAP_H_INCLUDED
