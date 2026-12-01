// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, DfpnPathRecord and DfpnPathList.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PATH_RECORD_H_INCLUDED
#define GPS_DFPN_PATH_RECORD_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <forward_list>
#include <new>
#include <utility>

#include "bounded_arena.h"
#include "path_encoding.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 既定では通常のリスト、領域を指定した場合は循環手順だけをその領域に保存する。
// 領域はこのリストより長く生存しなければならない。
class TwinList {
    struct Node { PathEncoding path; Node* next; };
   public:
    explicit TwinList(BoundedArena* arena = nullptr) : arena_(arena) {}
    ~TwinList() { clear(); }
    TwinList(const TwinList&) = delete;
    TwinList& operator=(const TwinList&) = delete;
    TwinList(TwinList&& other) noexcept : fallback_(std::move(other.fallback_)), arena_(other.arena_),
                                          head_(std::exchange(other.head_, nullptr)),
                                          size_(std::exchange(other.size_, 0)) {}
    TwinList& operator=(TwinList&&) = delete;
    bool empty() const { return size_ == 0; }
    std::size_t size() const { return size_; }
    bool contains(const PathEncoding& path) const {
        if (!arena_)
            return std::find(fallback_.begin(), fallback_.end(), path) != fallback_.end();
        for (const Node* node = head_; node; node = node->next)
            if (node->path == path)
                return true;
        return false;
    }
    bool push_front(const PathEncoding& path) {
        if (!arena_)
            fallback_.push_front(path);
        else
        {
            void* memory = arena_->allocate(sizeof(Node));
            if (!memory)
                return false;
            head_ = ::new (memory) Node{path, head_};
        }
        ++size_;
        return true;
    }
    void clear() {
        if (arena_)
            while (head_)
            {
                Node* node = head_;
                head_ = node->next;
                node->~Node();
                arena_->release(node);
            }
        else
            fallback_.clear();
        size_ = 0;
    }
   private:
    std::forward_list<PathEncoding> fallback_;
    BoundedArena* arena_ = nullptr;
    Node* head_ = nullptr;
    std::size_t size_ = 0;
};

struct PathRecord {
    explicit PathRecord(BoundedArena* arena = nullptr) : twins(arena) {}
    static constexpr int MaxDistance = 1024 * 128;
    TwinList twins;
    int distance = MaxDistance;
    bool visiting = false;
    std::size_t node_count = 0;

    // 確定済みの子局面は、手順上の循環よりもその確定結果を優先する。
    bool is_loop(const PathEncoding& path, bool child_final) const {
        return !child_final
            && (visiting || twins.contains(path));
    }
};

// 探索中だけ訪問済みとし、途中で関数から戻っても元に戻す。
class VisitLock {
   public:
    explicit VisitLock(PathRecord& record) : record_(record) {
        assert(!record_.visiting);
        record_.visiting = true;
    }
    ~VisitLock() {
        assert(record_.visiting);
        record_.visiting = false;
    }
    VisitLock(const VisitLock&) = delete;
    VisitLock& operator=(const VisitLock&) = delete;

   private:
    PathRecord& record_;
};

enum class LoopToDominance { None, BadAttackLoop };

// 同じ盤面・手番に対応する手駒ごとの記録。駒の総数と攻方が同じ
// 探索に限って共有する。並列利用時の同期は所有者が行う。
class PathList {
    struct Node {
        Node(Hand hand, BoundedArena* twin_arena, Node* following) :
            black(hand), record(twin_arena), next(following) {}
        Hand black;
        PathRecord record;
        Node* next;
    };
   public:
    PathList() = default;
    ~PathList() { clear(); }
    PathList(const PathList&) = delete;
    PathList& operator=(const PathList&) = delete;
    PathList(PathList&& other) noexcept : records_(std::exchange(other.records_, nullptr)),
                                          size_(std::exchange(other.size_, 0)), arena_(other.arena_) {}
    PathList& operator=(PathList&&) = delete;

    PathRecord* try_allocate(Color attack, Hand black, int depth, LoopToDominance& loop,
                             BoundedArena* twin_arena = nullptr, BoundedArena* record_arena = nullptr) {
        assert((attack == BLACK || attack == WHITE) && depth >= 0);
        assert(!records_ || arena_ == record_arena);
        loop = LoopToDominance::None;
        Node* found = nullptr;
        for (Node* it = records_; it; it = it->next)
        {
            if (it->black == black)
            {
                assert(it->record.distance != PathRecord::MaxDistance);
                found = it;
                if (loop != LoopToDominance::None || it->record.visiting)
                    break;
            }
            if (!it->record.visiting)
                continue;
            if (hand_is_equal_or_superior(it->black, black))
            {
                if (attack == BLACK)
                    loop = LoopToDominance::BadAttackLoop;
            }
            else if (hand_is_equal_or_superior(black, it->black))
            {
                if (attack == WHITE)
                    loop = LoopToDominance::BadAttackLoop;
            }
            if (loop != LoopToDominance::None && found)
                break;
        }
        if (found)
        {
            found->record.distance = std::min(depth, found->record.distance);
            return &found->record;
        }
        void* memory = record_arena ? record_arena->allocate(sizeof(Node)) : std::malloc(sizeof(Node));
        if (!memory)
            return nullptr;
        arena_ = record_arena;
        records_ = ::new (memory) Node(black, twin_arena, records_);
        ++size_;
        records_->record.distance = depth;
        return &records_->record;
    }

    // 無制限の呼び出し元向け。上限を指定する場合はtry_allocateを用いる。
    PathRecord& allocate(Color attack, Hand black, int depth, LoopToDominance& loop,
                         BoundedArena* twin_arena = nullptr) {
        PathRecord* record = try_allocate(attack, black, depth, loop, twin_arena);
        assert(record);
        return *record;
    }

    const PathRecord* probe(Hand black) const {
        for (const Node* entry = records_; entry; entry = entry->next)
            if (entry->black == black)
                return &entry->record;
        return nullptr;
    }

    bool may_repeat(Color attack, Hand black) const {
        assert(attack == BLACK || attack == WHITE);
        for (const Node* entry = records_; entry; entry = entry->next)
        {
            if (entry->black == black && (entry->record.visiting || !entry->record.twins.empty()))
                return true;
            if (!entry->record.visiting)
                continue;
            if (attack == BLACK && hand_is_equal_or_superior(entry->black, black))
                return true;
            if (attack == WHITE && hand_is_equal_or_superior(black, entry->black))
                return true;
        }
        return false;
    }

    std::size_t size() const { return size_; }

    // OSLと同じ保持条件。探索中の記録の参照を無効にしない。
    std::size_t collect(std::size_t threshold, std::size_t* removed_twins = nullptr) {
        assert(threshold >= 10);
        const auto before = size_;
        Node** link = &records_;
        while (*link)
        {
            Node* node = *link;
            const auto& r = node->record;
            if (r.visiting || r.node_count > threshold
                || (!r.twins.empty() && r.node_count > threshold - 10))
                link = &node->next;
            else
            {
                if (removed_twins)
                    *removed_twins += r.twins.size();
                *link = node->next;
                destroy(node);
                --size_;
            }
        }
        return before - size_;
    }

   private:
    void destroy(Node* node) {
        node->~Node();
        if (arena_)
            arena_->release(node);
        else
            std::free(node);
    }
    void clear() {
        while (records_)
        {
            Node* node = records_;
            records_ = node->next;
            destroy(node);
        }
        size_ = 0;
    }
    Node* records_ = nullptr;
    std::size_t size_ = 0;
    BoundedArena* arena_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PATH_RECORD_H_INCLUDED
