// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, DfpnPathRecord and DfpnPathList.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PATH_RECORD_H_INCLUDED
#define GPS_DFPN_PATH_RECORD_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstddef>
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
   public:
    PathRecord& allocate(Color attack, Hand black, int depth, LoopToDominance& loop,
                         BoundedArena* arena = nullptr) {
        assert((attack == BLACK || attack == WHITE) && depth >= 0);
        loop = LoopToDominance::None;
        auto found = records.end();
        for (auto it = records.begin(); it != records.end(); ++it)
        {
            if (it->first == black)
            {
                assert(it->second.distance != PathRecord::MaxDistance);
                found = it;
                if (loop != LoopToDominance::None || it->second.visiting)
                    break;
            }
            if (!it->second.visiting)
                continue;
            if (hand_is_equal_or_superior(it->first, black))
            {
                if (attack == BLACK)
                    loop = LoopToDominance::BadAttackLoop;
            }
            else if (hand_is_equal_or_superior(black, it->first))
            {
                if (attack == WHITE)
                    loop = LoopToDominance::BadAttackLoop;
            }
            if (loop != LoopToDominance::None && found != records.end())
                break;
        }
        if (found != records.end())
        {
            found->second.distance = std::min(depth, found->second.distance);
            return found->second;
        }
        records.emplace_front(black, PathRecord{arena});
        ++size_;
        records.front().second.distance = depth;
        return records.front().second;
    }

    const PathRecord* probe(Hand black) const {
        for (const auto& entry : records)
            if (entry.first == black)
                return &entry.second;
        return nullptr;
    }

    // 既存の探索経路を変更せず、訪問中・優越循環または手順依存の記録を調べる。
    // 手順符号がない呼び出し元では、同じ手駒の循環記録を保守的に全て扱う。
    bool may_repeat(Color attack, Hand black) const {
        assert(attack == BLACK || attack == WHITE);
        for (const auto& entry : records)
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

    std::size_t size() const { return size_; }

    // OSLと同じ保持条件。探索中の記録の参照を無効にしない。
    std::size_t collect(std::size_t threshold, std::size_t* removed_twins = nullptr) {
        assert(threshold >= 10);
        const auto precious = [threshold](const auto& entry) {
            const auto& r = entry.second;
            return r.visiting || r.node_count > threshold
                || (!r.twins.empty() && r.node_count > threshold - 10);
        };
        const auto before = size_;
        auto prev = records.before_begin();
        for (auto it = records.begin(); it != records.end();)
            if (!precious(*it))
            {
                if (removed_twins)
                    *removed_twins += it->second.twins.size();
                it = records.erase_after(prev);
                --size_;
            }
            else
            {
                prev = it;
                ++it;
            }
        return before - size_;
    }

   private:
    std::forward_list<std::pair<Hand, PathRecord>> records;
    std::size_t size_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PATH_RECORD_H_INCLUDED
