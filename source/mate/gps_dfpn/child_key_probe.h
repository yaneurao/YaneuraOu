// Child position lookup for the experimental GPS df-pn search.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CHILD_KEY_PROBE_H_INCLUDED
#define GPS_DFPN_CHILD_KEY_PROBE_H_INCLUDED

#include <optional>
#include <utility>

#include "predecessor.h"
#include "record_table.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct ChildKeyProbe {
    PredecessorKey key;
    Record record;
};

// 本家同様、実際に着手せず子のキーを計算する。
// 保存手がある場合は、衝突時の合法手検査を省けないので呼び出し側へ戻す。
// 共有表や独自の照会器には適用しない。
inline std::optional<ChildKeyProbe> probe_child_without_move(const Position& pos, Move move,
                                                              const RecordTable& records) {
    const auto key = successor_key(pos.board_key(), {pos.hand_of(BLACK), pos.hand_of(WHITE)},
                                   pos.side_to_move(), move, pos.piece_on(move.to_sq()));
    if (!key)
        return std::nullopt;
    auto record = records.probe(key->board, key->stands[BLACK], key->stands[WHITE]);
    if (record.best_move.is_ok())
        return std::nullopt;
    return ChildKeyProbe{*key, std::move(record)};
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_CHILD_KEY_PROBE_H_INCLUDED
