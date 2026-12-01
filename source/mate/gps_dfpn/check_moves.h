// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::generateCheck.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CHECK_MOVES_H_INCLUDED
#define GPS_DFPN_CHECK_MOVES_H_INCLUDED

#include <vector>

#include "../../movegen.h"
#include "pawn_drop_check.h"
#include "move_order.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct CheckMoves {
    std::vector<Move> moves;
    bool has_pawn_checkmate = false;
};

// 攻方の合法な王手を生成する。元実装と同じく、自玉に王手がある
// 場合は玉の回避手による王手に限る。受方の玉がいなければ空集合。
// 手順の並び順はOSLと異なる。探索本体でbitsetを使う際は固定する必要がある。
inline CheckMoves generate_check_moves(const Position& pos) {
    CheckMoves result;
    if (pos.square<KING>(~pos.side_to_move()) == SQ_NB)
        return result;
    if (pos.checkers())
    {
        for (Move move : MoveList<LEGAL_ALL>(pos))
            if (!move.is_drop() && type_of(pos.moved_piece(move)) == KING && pos.gives_check(move))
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
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_CHECK_MOVES_H_INCLUDED
