// GPS-style unordered board index with a bounded allocator.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_OSL_ARENA_MAP_H_INCLUDED
#define GPS_DFPN_OSL_ARENA_MAP_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

#include "../../extra/key128.h"
#include "../../misc.h"
#include "board_signature_hash.h"
#include "bounded_board_map.h"

#include "path_record.h"
#include "record_list.h"

namespace YaneuraOu::Mate::GpsDfpn {

class BoundedArena;

// 局面表は区画ごと、経路表はワーカーごとの予算を渡す。単独探索の大きな表では
// GC開始の目安（512バイトに1件）に合わせ、64bit版の索引を約1/64に抑える。
// 小さい表では使用ビットと一括確保を有効にする4096個の境界を割らないよう、
// 従来の割り当てを上限にする。盤面キーの下位bitは手番なので奇数個にする。
// 並列探索では元の密度を維持する。ミクロコスモス（8GiB・32スレッド）の
// 序盤8000万ノードでは索引を1/4にすると両表の衝突走査が約4倍に増えた。
inline constexpr std::size_t search_bucket_limit(std::size_t bytes, bool parallel = false) {
    const auto old_limit = bytes / 128;
    if (parallel) return old_limit | 1;
    const auto target = bytes / 512;
    return std::min(old_limit, std::max<std::size_t>(4096, target)) | 1;
}

// 容量指定時は固定表、上限なしの場合も例外不要の専用表を使う。
template<typename Value>
class OslArenaMap {
    using FixedMap = BoundedBoardMap<Value, HASH_KEY, BoardSignatureHash>;
    using Map = BoundedBoardMap<Value, HASH_KEY, BoardSignatureHash, std::is_same_v<Value, RecordList> ? 3 : 2>;
   public:
    explicit OslArenaMap(BoundedArena* arena = nullptr, std::size_t bucket_limit = SIZE_MAX) {
        if (arena) fixed_.emplace(arena, bucket_limit, true);
        else map_.emplace();
    }
    bool has_index() const { return fixed_ && fixed_->has_index(); }

    void prefetch_occupancy(const HASH_KEY& key) const {
        if (fixed_) fixed_->prefetch_occupancy(key);
    }
    void prefetch_slot(const HASH_KEY& key) const {
        if (fixed_) fixed_->prefetch_slot(key);
    }
    bool definitely_empty(const HASH_KEY& key) const {
        return fixed_ && fixed_->definitely_empty(key);
    }
    Value* find(const HASH_KEY& key) {
        return fixed_ ? fixed_->find(key) : map_ ? map_->find(key) : nullptr;
    }
    const Value* find(const HASH_KEY& key) const { return const_cast<OslArenaMap*>(this)->find(key); }
    using BucketHead = typename FixedMap::BucketHead;
    BucketHead prefetch_bucket_head(const HASH_KEY& key) const {
        if (fixed_) return fixed_->prefetch_bucket_head(key);
        if (map_) map_->prefetch_bucket_head(key);
        return nullptr;
    }
    const Value* find_from(BucketHead first, const HASH_KEY& key) const {
        return fixed_ ? FixedMap::find_from(first, key) : find(key);
    }
    Value* get_or_create(const HASH_KEY& key) {
        return fixed_ ? fixed_->get_or_create(key) : map_ ? map_->get_or_create(key) : nullptr;
    }
    bool erase(const HASH_KEY& key) { return fixed_ ? fixed_->erase(key) : map_ && map_->erase(key); }
    bool reserve(std::size_t count) { return map_ && map_->reserve(count); }
    void clear() { if (fixed_) fixed_->clear(); else if (map_) map_->clear(); }
    void abandon_for_arena_discard() { fixed_.reset(); map_.reset(); }
    template<typename F>
    void erase_if(F predicate) {
        if (fixed_) fixed_->erase_if(predicate);
        else if (map_) map_->erase_if(predicate);
    }
    template<typename F>
    bool any_of(F predicate) const {
        return fixed_ ? fixed_->any_of(predicate) : map_ && map_->any_of(predicate);
    }
   private:
    friend class PathTable;
    std::optional<FixedMap> fixed_;
    std::optional<Map> map_;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
