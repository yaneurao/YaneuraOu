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
void* allocate_list_node(std::size_t count, std::size_t size);
void release_list_node(void* node) noexcept;

// 確保元は各ノードに記録するため、異なるarenaのノードも同じリストで解放できる。
template<typename T> struct ListAllocator {
    using value_type = T;
    using is_always_equal = std::true_type;
    ListAllocator() noexcept = default;
    template<typename U> ListAllocator(const ListAllocator<U>&) noexcept {}
    T* allocate(std::size_t count) {
        static_assert(alignof(T) <= 8, "list node alignment exceeds its allocation header");
        return static_cast<T*>(allocate_list_node(count, sizeof(T)));
    }
    void deallocate(T* node, std::size_t) noexcept { release_list_node(node); }
    template<typename U> bool operator==(const ListAllocator<U>&) const noexcept { return true; }
    template<typename U> bool operator!=(const ListAllocator<U>&) const noexcept { return false; }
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
    std::forward_list<PathEncoding, detail::ListAllocator<PathEncoding>> paths_;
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
    using Entry = std::pair<Hand, PathRecord>;
    using List = std::forward_list<Entry, detail::ListAllocator<Entry>>;
   public:
    PathList() = default;
    ~PathList() = default;
    PathList(const PathList&) = delete;
    PathList& operator=(const PathList&) = delete;
    PathList(PathList&& other) noexcept : records_(std::move(other.records_)) {}
    PathList& operator=(PathList&&) = delete;

    PathRecord* try_allocate(Color attack, Hand black, int depth, LoopToDominance& loop,
                             BoundedArena* record_arena = nullptr, bool* inserted = nullptr);

    PathRecord& allocate(Color attack, Hand black, int depth, LoopToDominance& loop) {
        PathRecord* record = try_allocate(attack, black, depth, loop);
        assert(record);
        return *record;
    }

    const PathRecord* probe(Hand black) const {
        for (const auto& entry : records_)
            if (entry.first == black)
                return &entry.second;
        return nullptr;
    }

    bool may_repeat(Color attack, Hand black) const {
        assert(attack == BLACK || attack == WHITE);
        for (const auto& entry : records_)
        {
            if (entry.first == black && (entry.second.visiting || !entry.second.twins.empty()))
                return true;
            if (!entry.second.visiting)
                continue;
            if (attack == BLACK && hand_is_equal_or_superior(entry.first, black))
                return true;
            if (attack == WHITE && hand_is_equal_or_superior(black, entry.first))
                return true;
        }
        return false;
    }

    bool empty() const { return records_.empty(); }

    // 本家と同様、先頭以外を走査し、最後に先頭を回収する。
    std::size_t collect(std::size_t threshold, std::size_t* removed_twins = nullptr) {
        assert(threshold >= 10);
        std::size_t removed = 0;
        const auto precious = [threshold](const PathRecord& record) {
            return record.visiting || record.node_count > threshold
                || (!record.twins.empty() && record.node_count > threshold - 10);
        };
        auto current = records_.begin();
        while (current != records_.end()) {
            auto next = std::next(current);
            if (next == records_.end()) break;
            if (precious(next->second)) ++current;
            else {
                if (removed_twins) *removed_twins += next->second.twins.size();
                records_.erase_after(current);
                ++removed;
            }
        }
        if (!records_.empty() && !precious(records_.front().second)) {
            if (removed_twins) *removed_twins += records_.front().second.twins.size();
            records_.pop_front();
            ++removed;
        }
        return removed;
    }

   private:
    template<Color Attack>
    Entry* find(Hand black, LoopToDominance& loop) {
        loop = LoopToDominance::None;
        Entry* found = nullptr;
        for (auto& entry : records_)
        {
            if (entry.first == black)
            {
                assert(entry.second.distance != PathRecord::MaxDistance);
                found = &entry;
                if (loop != LoopToDominance::None || entry.second.visiting)
                    break;
            }
            if (!entry.second.visiting)
                continue;
            if (hand_is_equal_or_superior(entry.first, black)) {
                if constexpr (Attack == BLACK) loop = LoopToDominance::BadAttackLoop;
            } else if (hand_is_equal_or_superior(black, entry.first)) {
                if constexpr (Attack == WHITE) loop = LoopToDominance::BadAttackLoop;
            }
            if (loop != LoopToDominance::None && found)
                break;
        }
        return found;
    }
    List records_;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PATH_RECORD_H_INCLUDED
