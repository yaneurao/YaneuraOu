// Experimental GPS defense-child probing with an exact history context.
#ifndef GPS_DFPN_HISTORY_DEFENSE_CHILD_H_INCLUDED
#define GPS_DFPN_HISTORY_DEFENSE_CHILD_H_INCLUDED

#include <optional>
#include <utility>

#include "defense_child.h"
#include "history_search_context.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct HistoryDefenseChild {
    HistoryStatus status = HistoryStatus::InvalidHistory;
    FourfoldCheck fourfold = FourfoldCheck::None;
    bool found = false;
    std::optional<DefenseChild> child;
};

// 子の記録は履歴・残り手数を完全照合する。循環は不詰に変換しない。
// moveは合法な応手、remainingは子局面の残り手数。局面の空きは呼び出し側が保証する。
inline HistoryDefenseChild probe_history_defense_child(Position& pos, Move move, int remaining,
                                                       HistorySearchContext& context) {
    assert(pos.checkers() && move.is_ok() && move.moved_after_piece() != NO_PIECE);
    assert(pos.legal(move));
    auto probe = context.probe_child(pos, move, remaining, pos.piece_on(move.to_sq()));
    HistoryDefenseChild result;
    result.status = probe.status;
    result.fourfold = probe.fourfold;
    result.found = probe.found;
    if (probe.status == HistoryStatus::Ready) result.child = DefenseChild{std::move(probe.record), nullptr, probe.working};
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_DEFENSE_CHILD_H_INCLUDED
