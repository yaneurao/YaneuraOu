// Bounded board-key index for experimental GPS df-pn tables.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_BOUNDED_BOARD_MAP_H_INCLUDED
#define GPS_DFPN_BOUNDED_BOARD_MAP_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <functional>
#include <new>

#include "../../extra/key128.h"
#include "bounded_arena.h"

namespace YaneuraOu::Mate::GpsDfpn {

// キー、バケットとリスト本体を指定領域に置く単一スレッド用の表。
// 値が確保する追加領域は値自身が管理する。領域はこの表より長く生存すること。
template<typename Value>
class BoundedBoardMap {
    struct Node {
        Node(const HASH_KEY& board, Node* following) : key(board), next(following) {}
        HASH_KEY key;
        Value value;
        Node* next;
    };
   public:
    explicit BoundedBoardMap(BoundedArena* arena) : arena_(arena) {
        if (!arena_)
            return;
        bucket_count_ = std::max<std::size_t>(1, std::min<std::size_t>(4096, arena_->capacity() / 512));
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

    Value* find(const HASH_KEY& key) {
        if (!buckets_)
            return nullptr;
        for (Node* node = buckets_[bucket(key)]; node; node = node->next)
            if (node->key == key)
                return &node->value;
        return nullptr;
    }
    const Value* find(const HASH_KEY& key) const {
        return const_cast<BoundedBoardMap*>(this)->find(key);
    }

    Value* get_or_create(const HASH_KEY& key) {
        if (!buckets_)
            return nullptr;
        if (auto* value = find(key))
            return value;
        void* memory = arena_->allocate(sizeof(Node));
        if (!memory)
            return nullptr;
        const auto index = bucket(key);
        Node* node = ::new (memory) Node(key, buckets_[index]);
        buckets_[index] = node;
        return &node->value;
    }

    bool erase(const HASH_KEY& key) {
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
    void clear() { erase_if([](Value&) { return true; }); }

   private:
    std::size_t bucket(const HASH_KEY& key) const { return std::hash<HASH_KEY>{}(key) % bucket_count_; }
    void destroy(Node* node) {
        node->~Node();
        arena_->release(node);
    }
    BoundedArena* arena_ = nullptr;
    Node** buckets_ = nullptr;
    std::size_t bucket_count_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_BOUNDED_BOARD_MAP_H_INCLUDED
