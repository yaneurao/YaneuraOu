// GPS df-pn board index. Keep the whole key for collision checks.
#ifndef GPS_DFPN_OSL_ARENA_MAP_H_INCLUDED
#define GPS_DFPN_OSL_ARENA_MAP_H_INCLUDED

#include <type_traits>
#include "board_signature_hash.h"
#include "bounded_board_map.h"
#include "path_record.h"
#include "record_list.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 従来の負荷率（局面表3/8、経路表1/4）を維持する。ノードとバケットは
// 外部確保分として Hash に計上し、上限未指定の経路表でも同じ索引を使う。
template<typename Value>
using OslArenaMap = BoundedBoardMap<Value, HASH_KEY, BoardSignatureHash,
                                    std::is_same_v<Value, RecordList> ? 3 : 2>;

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
