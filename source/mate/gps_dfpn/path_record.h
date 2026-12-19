// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, DfpnPathRecord and DfpnPathList.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PATH_RECORD_H_INCLUDED
#define GPS_DFPN_PATH_RECORD_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <forward_list>
#include <iterator>
#include <new>
#include <type_traits>
#include <utility>

#include "bounded_arena.h"
#include "path_encoding.h"

namespace YaneuraOu::Mate::GpsDfpn {

namespace detail {
void* allocate_twin_node(std::size_t count, std::size_t size);
void release_twin_node(void* node) noexcept;

// 確保元は各ノードに記録するため、異なるarenaのノードも同じリストで解放できる。
template<typename T> struct TwinAllocator {
    using value_type = T;
    using is_always_equal = std::true_type;
    TwinAllocator() noexcept = default;
    template<typename U> TwinAllocator(const TwinAllocator<U>&) noexcept {}
    T* allocate(std::size_t count) {
        static_assert(alignof(T) <= 8, "twin node alignment exceeds its allocation header");
        return static_cast<T*>(allocate_twin_node(count, sizeof(T)));
    }
    void deallocate(T* node, std::size_t) noexcept { release_twin_node(node); }
    template<typename U> bool operator==(const TwinAllocator<U>&) const noexcept { return true; }
    template<typename U> bool operator!=(const TwinAllocator<U>&) const noexcept { return false; }
};
} // namespace detail

// 本家のSimpleTwinListと同じ前方リスト。指定されたarenaは解放まで生存すること。
class TwinList {
   public:
    TwinList() = default;
    ~TwinList() = default;
    TwinList(const TwinList&) = delete;
    TwinList& operator=(const TwinList&) = delete;
    TwinList(TwinList&& other) noexcept : paths_(std::move(other.paths_)) {}
    TwinList& operator=(TwinList&&) = delete;
    bool empty() const { return paths_.empty(); }
    // 件数は回収時にだけ必要なので、各経路記録には保持しない。
    std::size_t size() const {
        return static_cast<std::size_t>(std::distance(paths_.begin(), paths_.end()));
    }
    bool contains(const PathEncoding& path) const {
        for (const auto& value : paths_)
            if (value == path)
                return true;
        return false;
    }
    bool push_front(const PathEncoding& path, BoundedArena* arena = nullptr);
    void clear() { paths_.clear(); }
   private:
    std::forward_list<PathEncoding, detail::TwinAllocator<PathEncoding>> paths_;
};

struct PathRecord {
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

    // 本家と同じく探索中なら先に循環と判定する。手順記録が空の場合も
    // 子の手順を生成する必要はない。確定済みの子は呼び出し側で除く。
    bool is_loop_after_move(const PathEncoding& parent, Move move) const {
        if (visiting)
            return true;
        if (twins.empty())
            return false;
        PathEncoding child = parent;
        child.push(move);
        return twins.contains(child);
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
        Node(Hand hand, Node* following) : black(hand), next(following) {}
        Hand black;
        PathRecord record;
        Node* next;
    };
   public:
    PathList() = default;
    ~PathList() { clear(); }
    PathList(const PathList&) = delete;
    PathList& operator=(const PathList&) = delete;
    PathList(PathList&& other) noexcept : records_(std::exchange(other.records_, nullptr)), arena_(other.arena_) {}
    PathList& operator=(PathList&&) = delete;

    PathRecord* try_allocate(Color attack, Hand black, int depth, LoopToDominance& loop,
                             BoundedArena* record_arena = nullptr, bool* inserted = nullptr) {
        assert((attack == BLACK || attack == WHITE) && depth >= 0);
        assert(!records_ || arena_ == record_arena);
        if (inserted) *inserted = false;
        Node* found = attack == BLACK ? find<BLACK>(black, loop) : find<WHITE>(black, loop);
        if (found)
        {
            found->record.distance = std::min(depth, found->record.distance);
            return &found->record;
        }
        void* memory = record_arena ? record_arena->allocate(sizeof(Node)) : std::malloc(sizeof(Node));
        if (!memory)
            return nullptr;
        arena_ = record_arena;
        records_ = ::new (memory) Node(black, records_);
        if (inserted) *inserted = true;
        records_->record.distance = depth;
        return &records_->record;
    }

    // 無制限の呼び出し元向け。上限を指定する場合はtry_allocateを用いる。
    PathRecord& allocate(Color attack, Hand black, int depth, LoopToDominance& loop) {
        PathRecord* record = try_allocate(attack, black, depth, loop);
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

    bool empty() const { return records_ == nullptr; }

    // OSLと同じ保持条件。探索中の記録の参照を無効にしない。
    std::size_t collect(std::size_t threshold, std::size_t* removed_twins = nullptr) {
        assert(threshold >= 10);
        std::size_t removed = 0;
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
                ++removed;
            }
        }
        return removed;
    }

   private:
    // GPS本家と同様、一覧走査中の攻め方をコンパイル時に確定する。
    template<Color Attack>
    Node* find(Hand black, LoopToDominance& loop) {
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
                if constexpr (Attack == BLACK)
                    loop = LoopToDominance::BadAttackLoop;
            }
            else if (hand_is_equal_or_superior(black, it->black))
            {
                if constexpr (Attack == WHITE)
                    loop = LoopToDominance::BadAttackLoop;
            }
            if (loop != LoopToDominance::None && found)
                break;
        }
        return found;
    }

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
    }
    Node* records_ = nullptr;
    BoundedArena* arena_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PATH_RECORD_H_INCLUDED
