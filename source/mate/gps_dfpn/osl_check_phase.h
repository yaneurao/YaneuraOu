// Based on the check-generation phase classifier in cshogi's OSL df-pn port,
// src/osl_dfpn.cpp (5e9e03d8), GPL-3.0. Not yet connected to the search.
#ifndef GPS_DFPN_OSL_CHECK_PHASE_H_INCLUDED
#define GPS_DFPN_OSL_CHECK_PHASE_H_INCLUDED

#include <optional>

#include "../../types.h"

namespace YaneuraOu::Mate::GpsDfpn {

// OSLのAddEffectWithEffectに対応する生成段階。手の集合を生成するものではない。
enum class OslCheckPhase {
    Up = 0, Knight = 1, UpLeft = 2, UpRight = 3, Left = 4, Right = 5,
    Down = 6, DownLeft = 7, DownRight = 8, RookLong = 9, BishopLong = 10,
    DropGold = 11, DropSilver = 12, DropBishop = 13, DropRook = 14, Other = 15
};

// 駒打ちの段階のみを分類する。盤上の移動は今後の移植対象。
inline std::optional<OslCheckPhase> osl_check_drop_phase(Move move) {
    if (!move.is_ok() || !move.is_drop())
        return std::nullopt;
    switch (move.move_dropped_piece())
    {
    case PAWN:
    case LANCE: return OslCheckPhase::Up;
    case KNIGHT: return OslCheckPhase::Knight;
    case GOLD: return OslCheckPhase::DropGold;
    case SILVER: return OslCheckPhase::DropSilver;
    case BISHOP: return OslCheckPhase::DropBishop;
    case ROOK: return OslCheckPhase::DropRook;
    default: return std::nullopt;
    }
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_OSL_CHECK_PHASE_H_INCLUDED
