// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, DfpnPathTable.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PATH_TABLE_H_INCLUDED
#define GPS_DFPN_PATH_TABLE_H_INCLUDED

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>

#include "../../extra/key128.h"
#include "board_signature_hash.h"
#include "osl_arena_map.h"
#include "path_record.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 盤面キーは Position::board_key() と同様、手番を含み手駒を含まない。
// 攻方は表ごとに固定する。駒の総数が違う初期局面では clear() が必要。
// 探索スレッドごとに所有し、共有する場合の同期は呼び出し側が行う。
class PathTable {
   public:
    explicit PathTable(Color attack, BoundedArena* twin_arena = nullptr, BoundedArena* record_arena = nullptr,
                       bool retain_empty_boards = true) :
        attack_(attack), twin_arena_(twin_arena), record_arena_(record_arena), bounded_(record_arena),
        retain_empty_boards_(retain_empty_boards) {
        assert(attack == BLACK || attack == WHITE);
    }

    PathRecord* try_allocate(const HASH_KEY& board, Hand black, int depth, LoopToDominance& loop) {
        PathList* list = record_arena_ ? bounded_.get_or_create(board) : &table_[board];
        if (!list)
            return nullptr;
        bool inserted = false;
        auto* record = list->try_allocate(attack_, black, depth, loop, record_arena_, &inserted);
        size_ += inserted;
        // 領域不足で空のリストを作った場合は盤面記録を残さない。
        if (!record && list->empty())
        {
            if (record_arena_)
                bounded_.erase(board);
            else
                table_.erase(board);
        }
        return record;
    }

    PathRecord& allocate(const HASH_KEY& board, Hand black, int depth, LoopToDominance& loop) {
        auto* record = try_allocate(board, black, depth, loop);
        assert(record);
        return *record;
    }

    const PathRecord* probe(const HASH_KEY& board, Hand black) const {
        const auto* list = find(board);
        return list ? list->probe(black) : nullptr;
    }

    Color attack() const { return attack_; }
    bool may_repeat(const HASH_KEY& board, Hand black) const {
        const auto* list = find(board);
        return list && list->may_repeat(attack_, black);
    }

    std::size_t size() const { return size_; }
    // 本家の経路表はGC後に記録がなくなっても盤面キーを残す。
    bool has_board_entry(const HASH_KEY& board) const { return find(board) != nullptr; }
    std::size_t twin_count() const { return twin_count_; }

    // recordはこの表の訪問中の記録。循環手順の追加をここに集約する。
    bool add_twin(PathRecord& record, const PathEncoding& path) {
        if (!record.twins.push_front(path, twin_arena_))
            return false;
        ++twin_count_;
        return true;
    }
    std::size_t gc_threshold() const { return gc_threshold_; }
    std::uint64_t generation() const { return generation_; }
    void reserve(std::size_t count) { if (!record_arena_) table_.reserve(count); }

    // 回収は探索中の記録を保持するが、それ以外への参照は無効になり得る。
    // メモリ使用率に応じた追加の閾値調整は、ソルバー側で判断する。
    std::size_t collect() {
        std::size_t removed = 0, removed_twins = 0;
        // 本家と同様、既定では記録を回収しても盤面キー自体は保持する。
        // 訪問履歴だけを保持する研究用表は、容量を再利用するためキーも回収する。
        if (record_arena_)
            bounded_.erase_if([&](PathList& list) {
                removed += list.collect(gc_threshold_, &removed_twins);
                return !retain_empty_boards_ && list.empty();
            });
        else
            for (auto it = table_.begin(); it != table_.end();) {
                removed += it->second.collect(gc_threshold_, &removed_twins);
                if (!retain_empty_boards_ && it->second.empty()) it = table_.erase(it);
                else ++it;
            }
        assert(removed <= size_);
        size_ -= removed;
        assert(removed_twins <= twin_count_);
        twin_count_ -= removed_twins;
        if (removed)
            ++generation_;
        if (gc_threshold_ <= std::numeric_limits<std::size_t>::max() - 15)
            gc_threshold_ += 15;
        return removed;
    }

#if defined(GPS_DFPN_RESEARCH_OPTIONS)
    // 探索終了後、２領域全体がこの表に専有され、表を再使用しない場合のみ。
    // 循環手順も専用領域にあることを確認できなければ通常の破棄を行う。
    void retire_for_proof_reuse() {
        if (!record_arena_ || !twin_arena_ || record_arena_ == twin_arena_
            || !record_arena_->can_discard_all() || !twin_arena_->can_discard_all()) {
            clear();
            return;
        }
        bounded_.abandon_for_arena_discard();
        record_arena_->discard_all();
        twin_arena_->discard_all();
        ++generation_;
        size_ = twin_count_ = 0;
        gc_threshold_ = 10;
    }
#endif

    void clear() {
        if (record_arena_)
            bounded_.clear();
        else
            table_.clear();
        ++generation_;
        size_ = 0;
        twin_count_ = 0;
        gc_threshold_ = 10;
    }

   private:
    const PathList* find(const HASH_KEY& board) const {
        if (record_arena_)
            return bounded_.find(board);
        const auto it = table_.find(board);
        return it == table_.end() ? nullptr : &it->second;
    }
    Color attack_;
    BoundedArena* twin_arena_;
    BoundedArena* record_arena_;
    std::unordered_map<HASH_KEY, PathList, BoardSignatureHash> table_;
    // 上限付き表も本家および上限なし表と同じ32bit署名で索引を引く。
    // 署名が衝突しても盤面キー全体を照合する。
    OslArenaMap<PathList> bounded_;
    bool retain_empty_boards_;
    std::size_t size_ = 0;
    std::size_t twin_count_ = 0;
    std::size_t gc_threshold_ = 10;
    std::uint64_t generation_ = 0;
};

// 再帰中の回収後、親が保持する子の参照を使わないようにする。
// OSLも回収後、探索中の各局面の子参照を消去する。
template<typename Children>
inline void invalidate_collected_paths(Children& children, std::uint64_t before, const PathTable& paths) {
    if (before != paths.generation())
        for (auto&& child : children)
            child.state.path = nullptr;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PATH_TABLE_H_INCLUDED
