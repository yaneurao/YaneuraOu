// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::defense child probing.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_DEFENSE_CHILD_H_INCLUDED
#define GPS_DFPN_DEFENSE_CHILD_H_INCLUDED

#include <cassert>
#include <type_traits>

#include "../../position.h"
#include "child_key_probe.h"
#include "path_table.h"
#include "record_table.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct DefenseChild {
    Record record;
    // PathTableの回収・クリアにより参照は無効になり得る。
    const PathRecord* path = nullptr;
    unsigned working = 0;
    std::optional<ChildPositionKey> child_key = std::nullopt;
};

// 合法な応手を一時的に進め、子の局面・手順表を参照して元に戻す。
// 両表の攻方は現在の手番の相手とし、駒の総数は同じ探索であること。
// 元実装の固定深さの詰み探索・合流シミュレーションは未接続。
// skip_mate_pathは詰みの子を親側で直ちに解決済みにする呼び出し元だけが指定する。
template<typename Records>
inline DefenseChild probe_defense_child(Position& pos, Move move, const Records& records,
                                        const PathTable& paths, bool skip_mate_path = false) {
    assert(pos.checkers() && move.is_ok() && move.moved_after_piece() != NO_PIECE);
    assert(pos.legal(move));
    if constexpr (supports_child_key_probe<Records>)
        if (auto key = child_key_without_move(pos, move))
        {
            // 攻方と同様、局面表の照会と保存手の検証中に経路表の先頭を先読みする。
            const auto first = paths.prefetch_bucket_head(key->board);
            bool dominance_hit;
            DefenseChild child{probe_child_record(pos, *key, records, dominance_hit)};
            if (child.record.best_move != Move::none())
            {
#if defined(GPS_LAZY_PROBE_STUDY)
                // 一時着手した子局面で保存手の合法性を検証し、親へ戻す。
                const bool suspended = pos.gps_begin_probe();
#endif
                pos.do_move(move);
                records.validate_probe(pos, child.record, dominance_hit);
                pos.undo_move(move);
#if defined(GPS_LAZY_PROBE_STUDY)
                if (suspended) pos.gps_end_probe();
#endif
            }
            child.child_key.emplace(move, *key);
            if constexpr (!std::is_same_v<Records, RecordTable>)
                child.working = child.record.working_thread_count();
            if (!child.record.proof_disproof.is_checkmate_fail()
                && (!skip_mate_path || !child.record.proof_disproof.is_checkmate_success()))
                child.path = paths.probe_from(first, key->board, key->stands[BLACK]);
            return child;
        }
    pos.do_move(move);
    DefenseChild child{records.probe(pos), nullptr};
    child.child_key = ChildPositionKey{move, {pos.board_key(), {pos.hand_of(BLACK), pos.hand_of(WHITE)}, pos.side_to_move()}};
    if (!child.record.proof_disproof.is_checkmate_fail()
        && (!skip_mate_path || !child.record.proof_disproof.is_checkmate_success()))
        child.path = paths.probe(pos.board_key(), pos.hand_of(BLACK));
    pos.undo_move(move);
    if constexpr (!std::is_same_v<Records, RecordTable>)
        child.working = child.record.working_thread_count();
    return child;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_DEFENSE_CHILD_H_INCLUDED
