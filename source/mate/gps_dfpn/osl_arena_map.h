// GPS-style unordered board index with a bounded allocator.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_OSL_ARENA_MAP_H_INCLUDED
#define GPS_DFPN_OSL_ARENA_MAP_H_INCLUDED

#include <cstddef>
#include <memory>

#include "../../extra/key128.h"
#include "board_signature_hash.h"

namespace YaneuraOu::Mate::GpsDfpn {

class BoundedArena;
class PathList;
class RecordList;

// std::unordered_mapの確保失敗は、例外を有効にした実装ファイル内で捕捉する。
// 呼び出し側は従来どおりnullptrで容量不足を受け取る。
template<typename Value>
class OslArenaMap {
    struct Impl;
    using Predicate = bool (*)(void*, Value&);
    using ConstPredicate = bool (*)(void*, const Value&);

   public:
    explicit OslArenaMap(BoundedArena* arena, std::size_t initial_bucket_limit = 4096);
    ~OslArenaMap();
    OslArenaMap(const OslArenaMap&) = delete;
    OslArenaMap& operator=(const OslArenaMap&) = delete;

    Value* find(const HASH_KEY& key);
    const Value* find(const HASH_KEY& key) const;
    Value* get_or_create(const HASH_KEY& key);
    bool erase(const HASH_KEY& key);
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
    void erase_if_impl(void* context, Predicate predicate);
    bool any_of_impl(void* context, ConstPredicate predicate) const;
    BoundedArena* arena_;
    Impl* impl_;
};

extern template class OslArenaMap<PathList>;
extern template class OslArenaMap<RecordList>;

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
