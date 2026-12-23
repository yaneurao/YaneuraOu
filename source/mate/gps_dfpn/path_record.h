// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, DfpnPathRecord and DfpnPathList.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PATH_RECORD_H_INCLUDED
#define GPS_DFPN_PATH_RECORD_H_INCLUDED

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <forward_list>
#include <iterator>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>

#include "../../extra/bitop.h"
#include "bounded_arena.h"
#include "osl_list_allocator.h"
#include "path_encoding.h"

namespace YaneuraOu::Mate::GpsDfpn {

// PathEncoding の等値判定は64bitの value() だけを使う。深さは手順を延ばす側が保持する。
// １局面に多数の循環手順が集まる長編でも、リンクと領域管理情報を毎回確保しない。
class TwinList {
    struct Chunk {
        std::size_t count = 0;
        std::array<std::uint64_t, 14> values;
        Chunk() noexcept {}
    };
    using List = std::forward_list<Chunk, detail::ListAllocator<Chunk>>;
   public:
    TwinList() = default;
    ~TwinList() = default;
    TwinList(const TwinList&) = delete;
    TwinList& operator=(const TwinList&) = delete;
    TwinList(TwinList&& other) noexcept : paths_(std::move(other.paths_)) {}
    TwinList& operator=(TwinList&&) = delete;
    bool empty() const { return paths_.empty(); }
    std::size_t size() const {
        std::size_t count = 0;
        for (const auto& chunk : paths_) count += chunk.count;
        return count;
    }
    bool contains(const PathEncoding& path) const {
        for (const auto& chunk : paths_) {
#if defined(USE_AVX512)
            // 8～14件なら末尾と先頭の8件ずつで全件を覆える。
            // 重複部分は一致の有無に影響せず、未使用領域も読み込まない。
            if (chunk.count >= 8) {
                static_assert(std::tuple_size_v<decltype(chunk.values)> <= 16);
                const auto key = _mm512_set1_epi64(static_cast<std::int64_t>(path.value()));
                const auto* first = chunk.values.data();
                if (_mm512_cmpeq_epi64_mask(_mm512_loadu_si512(first + (chunk.count - 8)), key)
                    || _mm512_cmpeq_epi64_mask(_mm512_loadu_si512(first), key))
                    return true;
                continue;
            }
#endif
            for (auto i = chunk.count; i > 0; --i)
                if (chunk.values[i - 1] == path.value()) return true;
        }
        return false;
    }
    bool contains_after_move(const PathEncoding& parent, Move move) const {
        PathEncoding child = parent;
        child.push(move);
        return contains(child);
    }
    bool push_front(const PathEncoding& path, BoundedArena* arena = nullptr);
    void clear() { paths_.clear(); }
   private:
    List paths_;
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
    // 大半はこの２条件だけで決まるので、経路の生成・照合だけを別関数にする。
    FORCE_INLINE bool is_loop_after_move(const PathEncoding& parent, Move move) const {
        return visiting || (!twins.empty() && twins.contains_after_move(parent, move));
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
    PathList(PathList&& other) noexcept :
        first_(std::move(other.first_)), records_(std::move(other.records_)) {
        other.first_.reset();
    }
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
        return first_ && first_->first == black ? &first_->second : nullptr;
    }

    bool may_repeat(Color attack, Hand black) const {
        assert(attack == BLACK || attack == WHITE);
        const auto repeats = [&](const Entry& entry) {
            if (entry.first == black && !entry.second.twins.empty()) return true;
            if (!entry.second.visiting) return false;
            return attack == BLACK ? hand_is_equal_or_superior(entry.first, black)
                                   : hand_is_equal_or_superior(black, entry.first);
        };
        for (const auto& entry : records_)
            if (repeats(entry)) return true;
        return first_ && repeats(*first_);
    }

    bool empty() const { return !first_ && records_.empty(); }

    // 本家と同様、先頭以外を走査し、最後に先頭を回収する。
    std::size_t collect(std::size_t threshold, std::size_t* removed_twins = nullptr) {
        assert(threshold >= 10);
        std::size_t removed = 0;
        const auto precious = [threshold](const PathRecord& record) {
            return record.visiting || record.node_count > threshold
                || (!record.twins.empty() && record.node_count > threshold - 10);
        };
        // 先頭の回収を最後にする順序は保ち、末尾とその直前を同時に求める。
        auto previous = records_.before_begin();
        auto last = records_.begin();
        if (last != records_.end()) {
            for (auto it = std::next(last); it != records_.end();) {
                if (precious(it->second)) {
                    previous = last;
                    last = it++;
                } else {
                    if (removed_twins) *removed_twins += it->second.twins.size();
                    it = records_.erase_after(last);
                    ++removed;
                }
            }
            if (!precious(records_.front().second)) {
                // 残りが1件なら、末尾の直前も削除対象の先頭になる。
                if (previous == records_.begin()) previous = records_.before_begin();
                if (removed_twins) *removed_twins += records_.front().second.twins.size();
                records_.pop_front();
                ++removed;
            }
        }
        if (first_ && !precious(first_->second)) {
            if (removed_twins) *removed_twins += first_->second.twins.size();
            first_.reset();
            ++removed;
        }
        // この回収で世代が変わる場合に限り、前回訪問中で使えなかった枠も再利用する。
        // 古い順序を保ち、VisitLock が参照する記録は移動しない。
        if (removed && !first_ && !records_.empty() && records_.get_allocator().arena
            && !last->second.visiting) {
            first_.emplace(std::move(*last));
            records_.erase_after(previous);
        }
        return removed;
    }

   private:
    template<Color Attack>
    Entry* find(Hand black, LoopToDominance& loop) {
        loop = LoopToDominance::None;
        Entry* found = nullptr;
        const auto examine = [&](Entry& entry) {
            if (entry.first == black)
            {
                assert(entry.second.distance != PathRecord::MaxDistance);
                found = &entry;
                if (loop != LoopToDominance::None || entry.second.visiting)
                    return true;
            }
            if (!entry.second.visiting)
                return false;
            if (hand_is_equal_or_superior(entry.first, black)) {
                if constexpr (Attack == BLACK) loop = LoopToDominance::BadAttackLoop;
            } else if (hand_is_equal_or_superior(black, entry.first)) {
                if constexpr (Attack == WHITE) loop = LoopToDominance::BadAttackLoop;
            }
            return loop != LoopToDominance::None && found;
        };
        for (auto& entry : records_)
            if (examine(entry)) return found;
        if (first_) examine(*first_);
        return found;
    }
    // 固定表の最初の持駒記録を盤面索引に含め、別のリストノード確保を省く。
    // 後から追加した記録を先に調べ、最古の記録は最後に照合する。
    std::optional<Entry> first_;
    List records_;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PATH_RECORD_H_INCLUDED
