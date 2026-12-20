// Child position lookup for the experimental GPS df-pn search.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CHILD_KEY_PROBE_H_INCLUDED
#define GPS_DFPN_CHILD_KEY_PROBE_H_INCLUDED

#include <array>
#include <optional>
#include <type_traits>
#include <utility>

#include "predecessor.h"
#include "concurrent_position_record_table.h"
#include "path_table.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 本家Node::hashesに対応する子局面キー。指し手が差し替えられた場合は使わない。
struct ChildPositionKey {
    HASH_KEY board;
    std::array<Hand, COLOR_NB> stands;
    Color turn;
    Move move;
    ChildPositionKey(Move m, const PredecessorKey& key) :
        board(key.board), stands(key.stands), turn(key.turn), move(m) {}
    PredecessorKey position() const { return {board, stands, turn}; }
};

struct ChildKeyProbe {
    PredecessorKey key;
    Record record;
    bool dominance_hit = false;
};

// 本家同様、実際に着手せず子のキーを計算する。
// 保存手がある場合は、呼び出し側で実着手して合法手検査を行う。
// 共有表では、記録と優越フラグを同じロック内でコピーする。
template<typename Records>
inline constexpr bool supports_child_key_probe = std::is_same_v<Records, RecordTable>
                                              || std::is_same_v<Records, SharedPositionRecordView>;
template<typename Records>
inline std::optional<ChildKeyProbe> probe_child_without_move(const Position& pos, Move move,
                                                              const Records& records,
                                                              const PathTable* prefetch_paths = nullptr) {
    static_assert(supports_child_key_probe<Records>);
    const auto key = successor_key(pos.board_key(), {pos.hand_of(BLACK), pos.hand_of(WHITE)},
                                   pos.side_to_move(), move, pos.piece_on(move.to_sq()));
    if (!key)
        return std::nullopt;
    // 局面表の照会に先立ち、後で調べる経路表のバケット先頭を先読みする。
    // 確定した子では不要になることもあるが、49問の単独探索では短縮した。
    if (prefetch_paths) prefetch_paths->prefetch_bucket_head(key->board);
    bool dominance_hit = false;
    auto record = [&] {
        if constexpr (std::is_same_v<Records, SharedPositionRecordView>)
            return records.probe_child(pos, key->board, key->stands[BLACK], key->stands[WHITE], &dominance_hit);
        else
            return records.probe(key->board, key->stands[BLACK], key->stands[WHITE], &dominance_hit);
    }();
    return ChildKeyProbe{*key, std::move(record), dominance_hit};
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_CHILD_KEY_PROBE_H_INCLUDED
