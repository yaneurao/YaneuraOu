// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, DfpnPathTable.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PATH_TABLE_H_INCLUDED
#define GPS_DFPN_PATH_TABLE_H_INCLUDED

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>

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
                       bool retain_empty_boards = true, bool parallel = false) :
        attack_(attack), twin_arena_(twin_arena), record_arena_(record_arena),
        table_(record_arena, record_arena ? search_bucket_limit(record_arena->capacity(), parallel) : SIZE_MAX),
        retain_empty_boards_(retain_empty_boards && !record_arena) {
        assert(attack == BLACK || attack == WHITE);
    }

    PathRecord* try_allocate(const HASH_KEY& board, Hand black, int depth, LoopToDominance& loop) {
        PathList* list = table_.get_or_create(board);
        if (!list)
            return nullptr;
        bool inserted = false;
        auto* record = list->try_allocate(attack_, black, depth, loop, record_arena_, &inserted);
        size_ += inserted;
        // 領域不足で空のリストを作った場合は盤面記録を残さない。
        if (!record && list->empty())
        {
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
    // 各探索スレッドの経路表は、子の局面表照会中には変化しない。
    using BucketHead = OslArenaMap<PathList>::BucketHead;
    // 固定表だけは先頭が空なら照会終了。互換表は先読みの戻り値を使えない。
    bool known_empty(BucketHead first) const { return !first && record_arena_; }
    BucketHead prefetch_bucket_head(const HASH_KEY& board) const {
        return table_.prefetch_bucket_head(board);
    }
    const PathRecord* probe_from(BucketHead first, const HASH_KEY& board, Hand black) const {
        const auto* list = table_.find_from(first, board);
        return list ? list->probe(black) : nullptr;
    }

    Color attack() const { return attack_; }
    bool may_repeat(const HASH_KEY& board, Hand black) const {
        const auto* list = find(board);
        return list && list->may_repeat(attack_, black);
    }

    std::size_t size() const { return size_; }
    // 上限付き表では空の盤面キーも回収する。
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
        // 無制限の本家互換表だけが空キーを保持する。固定領域では残すと新規局面が入らなくなる。
        table_.erase_if([&](PathList& list) {
            removed += list.collect(gc_threshold_, &removed_twins);
            return !retain_empty_boards_ && list.empty();
        });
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

#if defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)
    // 探索終了後、２領域全体がこの表に専有され、表を再使用しない場合のみ。
    // 循環手順も専用領域にあることを確認できなければ通常の破棄を行う。
    void retire_for_proof_reuse() {
        if (!record_arena_ || !twin_arena_ || record_arena_ == twin_arena_
            || !record_arena_->can_discard_all() || !twin_arena_->can_discard_all()) {
            clear();
            return;
        }
        // 固定表はバケット、PathListの全要素、循環手順をこの2領域にだけ持つ。
        // libstdc++の通常版ではforward_listに外部資源がないので、リンクを
        // たどって個別解放する必要はない。デバッグ用の管理情報などを持ちうる
        // 他の実装では、従来どおり全要素のデストラクタを呼ぶ。
#if defined(__GLIBCXX__) && !defined(_GLIBCXX_DEBUG)
        if (table_.fixed_) table_.fixed_->abandon_for_arena_discard();
#endif
        table_.abandon_for_arena_discard();
        record_arena_->discard_all();
        twin_arena_->discard_all();
        ++generation_;
        size_ = twin_count_ = 0;
        gc_threshold_ = 10;
    }
#endif

    void clear() {
        table_.clear();
        ++generation_;
        size_ = 0;
        twin_count_ = 0;
        gc_threshold_ = 10;
    }

   private:
    const PathList* find(const HASH_KEY& board) const {
        return table_.find(board);
    }
    Color attack_;
    BoundedArena* twin_arena_;
    BoundedArena* record_arena_;
    // 本家と同じく索引は１つ。上限の有無にかかわらず32bit署名で引く。
    // 署名が衝突しても盤面キー全体を照合する。
    OslArenaMap<PathList> table_;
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
        children.clear_paths();
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PATH_TABLE_H_INCLUDED
