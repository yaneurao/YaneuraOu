// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::generateEscape.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_ESCAPE_MOVES_H_INCLUDED
#define GPS_DFPN_ESCAPE_MOVES_H_INCLUDED

#include <vector>

#include "../../movegen.h"
#include "move_order.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct EscapeMoves {
    bool in_check;
    std::vector<Move> moves;
};

// 初期の応手省略は使わず、OSLのneed_full_widthに相当する全合法応手を生成する。
// 指し手の順序はOSLと異なる。王手されていない局面は詰みと判定してはならない。
inline EscapeMoves generate_escape_moves(const Position& pos) {
    EscapeMoves result{bool(pos.checkers()), {}};
    if (!result.in_check)
        return result;
    for (Move move : MoveList<LEGAL_ALL>(pos))
        result.moves.push_back(move);
    order_promotion_pairs(result.moves);
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_ESCAPE_MOVES_H_INCLUDED
