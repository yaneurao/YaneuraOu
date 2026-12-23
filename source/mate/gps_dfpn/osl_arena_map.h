// GPS-style unordered board index with a bounded allocator.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_OSL_ARENA_MAP_H_INCLUDED
#define GPS_DFPN_OSL_ARENA_MAP_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>

#include "../../extra/key128.h"
#include "../../misc.h"
#include "board_signature_hash.h"
#include "bounded_board_map.h"
#include "osl_list_allocator.h"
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

// 容量指定時は固定バケットとノードを同じ領域に置く。無制限の互換表だけがunordered_mapを使う。
// 呼び出し側は従来どおりnullptrで容量不足を受け取る。
template<typename Value>
class OslArenaMap {
    using FixedMap = BoundedBoardMap<Value, HASH_KEY, BoardSignatureHash>;
    using Pair = std::pair<const HASH_KEY, Value>;
    using Map = std::unordered_map<HASH_KEY, Value, BoardSignatureHash,
                                   std::equal_to<HASH_KEY>, detail::ListAllocator<Pair>>;
    using Predicate = bool (*)(void*, Value&);
    using ConstPredicate = bool (*)(void*, const Value&);

   public:
    explicit OslArenaMap(BoundedArena* arena, std::size_t bucket_limit = SIZE_MAX);
    ~OslArenaMap();
    OslArenaMap(const OslArenaMap&) = delete;
    OslArenaMap& operator=(const OslArenaMap&) = delete;

    bool definitely_empty(const HASH_KEY& key) const {
        return fixed_ && fixed_->definitely_empty(key);
    }
    Value* find(const HASH_KEY& key) {
        if (fixed_) return fixed_->find(key);
        if (!map_) return nullptr;
        const auto it = map_->find(key);
        return it == map_->end() ? nullptr : &it->second;
    }
    const Value* find(const HASH_KEY& key) const {
        return const_cast<OslArenaMap*>(this)->find(key);
    }
    using BucketHead = typename FixedMap::BucketHead;
    BucketHead prefetch_bucket_head(const HASH_KEY& key) const {
        if (fixed_) return fixed_->prefetch_bucket_head(key);
#if !defined(NO_PREFETCH)
        if (!map_ || map_->empty()) return nullptr;
        const auto bucket = map_->bucket(key);
        const auto it = map_->begin(bucket);
        if (it != map_->end(bucket)) prefetch(std::addressof(*it));
#endif
        return nullptr;
    }
    const Value* find_from(BucketHead first, const HASH_KEY& key) const {
        return fixed_ ? FixedMap::find_from(first, key) : find(key);
    }
    Value* get_or_create(const HASH_KEY& key);
    bool erase(const HASH_KEY& key);
    bool reserve(std::size_t count);
    void clear();
    // 標準コンテナのデストラクタを呼んでからarenaを一括破棄する。
    void abandon_for_arena_discard();

    template<typename F>
    void erase_if(F predicate) {
        erase_if_impl(std::addressof(predicate), [](void* context, Value& value) {
            return (*static_cast<F*>(context))(value);
        });
    }
    template<typename F>
    bool any_of(F predicate) const {
        return any_of_impl(std::addressof(predicate), [](void* context, const Value& value) {
            return (*static_cast<F*>(context))(value);
        });
    }

   private:
#if defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)
    friend class PathTable;
#endif
    void erase_if_impl(void* context, Predicate predicate);
    bool any_of_impl(void* context, ConstPredicate predicate) const;
    std::optional<FixedMap> fixed_;
    std::optional<Map> map_;
    bool active_;
};

extern template class OslArenaMap<PathList>;
extern template class OslArenaMap<RecordList>;

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
