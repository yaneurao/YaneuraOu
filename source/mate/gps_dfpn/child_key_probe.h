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

// 本家同様、実際に着手せず子のキーを計算する。
// 合流元の追跡時には親局面と指し手から再計算し、各深さの子配列には残さない。
// 保存手がある場合は、呼び出し側で実着手して合法手検査を行う。
// 共有表では、記録と優越フラグを同じロック内でコピーする。
template<typename Records>
inline constexpr bool supports_child_key_probe = std::is_same_v<Records, RecordTable>
                                              || std::is_same_v<Records, SharedPositionRecordView>;
inline std::optional<PredecessorKey> child_key_without_move(const Position& pos, Move move) {
    return successor_key(pos.board_key(), {pos.hand_of(BLACK), pos.hand_of(WHITE)},
                         pos.side_to_move(), move, pos.piece_on(move.to_sq()));
}

// rshogi の子展開と同様、照会前に複数のバケットをまとめて先読みする。
// 現在の展開でだけ使う。候補が多い場合やキーを作れない場合は逐次照会に戻す。
class ChildProbeKeys {
   public:
    template<typename Records, typename Moves, typename Solved>
    void prepare(const Position& pos, const Records& records, const PathTable& paths, const Moves& moves, const Solved& solved) {
        ready_ = false;
        if constexpr (std::is_same_v<Records, SharedPositionRecordView>) {
            if (!records.parallel_enabled() || records.depth_scoped()
                || moves.size() < 2 || moves.size() > keys_.size()) return;
            for (std::size_t i = 0; i < moves.size(); ++i) {
                if (solved.test(i)) continue;
                const auto key = child_key_without_move(pos, moves[i]);
                if (!key) return;
                keys_[i] = *key;
                paths.prefetch_occupancy(key->board);
            }
            for (std::size_t i = 0; i < moves.size(); ++i)
                if (!solved.test(i)) records.prefetch_slot(keys_[i].board);
            ready_ = true;
        }
    }

    // 解決済みの子のキーは作っていない。実際に照会する子にだけ使う。
    const PredecessorKey* get(std::size_t i) const { return ready_ ? &keys_[i] : nullptr; }

   private:
    std::array<PredecessorKey, 16> keys_;
    bool ready_ = false;
};

// キーは呼び出し側で保持し、照会結果をそのまま子の Record に初期化する。
template<typename Records>
inline Record probe_child_record(const Position& pos, const PredecessorKey& key,
                                 const Records& records, bool& dominance_hit) {
    static_assert(supports_child_key_probe<Records>);
    dominance_hit = false;
    if constexpr (std::is_same_v<Records, SharedPositionRecordView>)
        return records.probe_child(pos, key.board, key.stands[BLACK], key.stands[WHITE], &dominance_hit);
    else
        return records.probe(key.board, key.stands[BLACK], key.stands[WHITE], &dominance_hit);
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_CHILD_KEY_PROBE_H_INCLUDED
