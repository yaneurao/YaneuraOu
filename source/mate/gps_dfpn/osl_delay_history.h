// Based on cshogi's OSL grandparent suitability test (src/osl_dfpn.cpp, 5e9e03d8), GPL-3.0.
#ifndef GPS_DFPN_OSL_DELAY_HISTORY_H_INCLUDED
#define GPS_DFPN_OSL_DELAY_HISTORY_H_INCLUDED

#include <vector>

#include "../../types.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct OslHistoryMove {
    Move move;
    bool captured = false; // 着手前に移動先に駒があったか。
};

// 攻方の王手、受方の応手、攻方の取り返しという直近3手の関係。
inline bool osl_grandparent_suitable(const std::vector<OslHistoryMove>& history) {
    if (history.size() < 3)
        return false;
    const auto& check = history[history.size() - 3];
    const auto& escape = history[history.size() - 2];
    const auto& recapture = history.back();
    return check.move.is_ok() && escape.move.is_ok() && recapture.move.is_ok()
        && !recapture.move.is_drop() && !escape.captured
        && recapture.move.to_sq() == escape.move.to_sq()
        && check.move.to_sq() == recapture.move.from_sq();
}

// 局面表に保存済みの升を優先する。初回は条件を満たす取り返し先か玉の升を記録する。
inline Square osl_recorded_delay_square(Square king, Square recorded, const std::vector<OslHistoryMove>& history) {
    if (recorded != SQ_NB)
        return recorded;
    return osl_grandparent_suitable(history) ? history.back().move.to_sq() : king;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_OSL_DELAY_HISTORY_H_INCLUDED
