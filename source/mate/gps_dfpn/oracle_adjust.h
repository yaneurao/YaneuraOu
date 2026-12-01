// Check-move adjustment for the experimental GPS df-pn oracle port.
// Based on OpenShogiLib std/osl/checkmate/oracleAdjust.h.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_ORACLE_ADJUST_H_INCLUDED
#define GPS_DFPN_ORACLE_ADJUST_H_INCLUDED

#include "check_moves.h"

namespace YaneuraOu::Mate::GpsDfpn {

// オラクルの王手を、対象局面で同じ移動先・着手後の駒となる合法王手に対応させる。
// 元の移動元が使えない遠方駒は、同じ方向から利く飛車・角・香に限り代用する。
// 候補がない場合はMove::none()を返し、詰み・不詰は判定しない。
inline Move adjust_oracle_check(const Position& pos, Move oracle_move) {
    if (!oracle_move.is_ok() || !is_ok(oracle_move.to_sq()))
        return Move::none();
    const Piece after = oracle_move.moved_after_piece();
    if (after == NO_PIECE || !is_ok(after) || color_of(after) != pos.side_to_move())
        return Move::none();
    if (!oracle_move.is_drop() && !is_ok(oracle_move.from_sq()))
        return Move::none();
    const auto checks = generate_check_moves(pos);
    for (Move candidate : checks.moves)
    {
        if (candidate.to_sq() != oracle_move.to_sq() || candidate.is_drop() != oracle_move.is_drop()
            || candidate.moved_after_piece() != after)
            continue;
        if (candidate.is_drop())
        {
            if (candidate.move_dropped_piece() == oracle_move.move_dropped_piece())
                return candidate;
        }
        else if (candidate.from_sq() == oracle_move.from_sq()
                 && candidate.is_promote() == oracle_move.is_promote())
            return candidate;
    }
    if (oracle_move.is_drop() || !has_long_effect(after))
        return Move::none();
    const Piece before = oracle_move.is_promote() ? raw_of(after) : after;
    const Piece original_square = pos.piece_on(oracle_move.from_sq());
    if (original_square != NO_PIECE && type_of(original_square) == type_of(before))
        return Move::none();
    const PieceType raw = raw_type_of(after);
    if (raw != ROOK && raw != BISHOP && raw != LANCE)
        return Move::none();
    const auto sign = [](int v) { return (v > 0) - (v < 0); };
    const Square to = oracle_move.to_sq();
    const int dx = sign(int(file_of(oracle_move.from_sq())) - int(file_of(to)));
    const int dy = sign(int(rank_of(oracle_move.from_sq())) - int(rank_of(to)));
    for (Move candidate : checks.moves)
    {
        if (candidate.is_drop() || candidate.to_sq() != to || candidate.moved_after_piece() != after)
            continue;
        const Piece actual_before = pos.piece_on(candidate.from_sq());
        if (actual_before != before && !(actual_before == after && !candidate.is_promote()))
            continue;
        if (sign(int(file_of(candidate.from_sq())) - int(file_of(to))) == dx
            && sign(int(rank_of(candidate.from_sq())) - int(rank_of(to))) == dy)
            return candidate;
    }
    return Move::none();
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_ORACLE_ADJUST_H_INCLUDED
