// Experimental GPS attack-child probing with an exact history context.
#ifndef GPS_DFPN_HISTORY_ATTACK_CHILD_H_INCLUDED
#define GPS_DFPN_HISTORY_ATTACK_CHILD_H_INCLUDED

#include <utility>

#include "attack_child.h"
#include "history_search_context.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct HistoryAttackChild {
    HistoryStatus status = HistoryStatus::InvalidHistory;
    FourfoldCheck fourfold = FourfoldCheck::None;
    bool found = false;
    std::optional<AttackChild> child;
};

// 既存GPSの初期値・打歩詰め変換を利用し、局面表は完全な履歴で照合する。
// 循環は分類をそのまま返し、証明数や不詰の記録に変換しない。
// moveは合法な王手、remainingは子局面の残り手数。局面の空きは呼び出し側が保証する。
inline HistoryAttackChild probe_history_attack_child(Position& pos, Move move, int remaining,
                                                     HistorySearchContext& context,
                                                     std::optional<std::uint8_t>* liberty_mask_cache = nullptr) {
    HistoryAttackChild result;
    assert(move.is_ok() && move.moved_after_piece() != NO_PIECE);
    assert(pos.legal(move) && pos.gives_check(move));
    if (pos.square<KING>(~pos.side_to_move()) == SQ_NB) return result;
    const auto cost = attack_proof_cost(pos, move);
    auto probe = context.probe_child<true>(pos, move, remaining, pos.piece_on(move.to_sq()));
    result.status = probe.status;
    result.fourfold = probe.fourfold;
    result.found = probe.found;
    if (probe.status == HistoryStatus::Ready)
    {
        AttackChild child{std::move(probe.record), nullptr, cost, false, probe.working};
        if (initialize_attack_child(pos, move, child, liberty_mask_cache)) result.child = std::move(child);
    }
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_ATTACK_CHILD_H_INCLUDED
