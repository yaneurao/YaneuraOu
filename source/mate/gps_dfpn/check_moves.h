// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::generateCheck.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CHECK_MOVES_H_INCLUDED
#define GPS_DFPN_CHECK_MOVES_H_INCLUDED

#include <vector>

#include "../../movegen.h"
#include "pawn_drop_check.h"
#include "move_order.h"
#include "osl_move_order.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct CheckMoves {
    std::vector<Move> moves;
    bool has_pawn_checkmate = false;
};

// 攻方の合法な王手を生成する。自玉に王手がある場合も、玉以外の
// 駒による回避王手を含める。受方の玉がいなければ空集合。
// 手順の並び順はOSLと異なる。探索本体でbitsetを使う際は固定する必要がある。
inline CheckMoves generate_check_moves(const Position& pos, bool osl_order = false) {
    CheckMoves result;
    if (pos.square<KING>(~pos.side_to_move()) == SQ_NB)
        return result;
    if (pos.checkers())
    {
        for (Move move : MoveList<LEGAL_ALL>(pos))
            if (pos.gives_check(move))
                result.moves.push_back(move);
    }
    else
    {
        result.has_pawn_checkmate = has_pawn_drop_mate_candidate(pos);
        for (Move move : MoveList<CHECKS_ALL>(pos))
            if (pos.legal(move))
                result.moves.push_back(move);
    }
    order_promotion_pairs(result.moves);
    if (osl_order)
        order_osl_segments(pos, result.moves);
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_CHECK_MOVES_H_INCLUDED
