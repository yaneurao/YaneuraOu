// Check-move adjustment for the experimental GPS df-pn oracle port.
// Based on OpenShogiLib std/osl/checkmate/oracleAdjust.h.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_ORACLE_ADJUST_H_INCLUDED
#define GPS_DFPN_ORACLE_ADJUST_H_INCLUDED

#include "check_moves.h"
#include "osl_piece_numbers.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 局面の指し手判定へ渡す前に、32bit指し手の升と駒種を確認する。
inline bool well_formed_oracle_move(Move move) {
    if (!move.is_ok() || !is_ok(move.to_sq()) || move.to_sq() == SQ_NB)
        return false;
    const Piece after = move.moved_after_piece();
    if (after == NO_PIECE || !is_ok(after) || type_of(after) == NO_PIECE_TYPE
        || type_of(after) > DRAGON)
        return false;
    if (move.is_drop())
        return !move.is_promote() && move.move_dropped_piece() >= PAWN
            && move.move_dropped_piece() < PIECE_HAND_NB && type_of(after) == move.move_dropped_piece();
    return is_ok(move.from_sq()) && move.from_sq() != SQ_NB && move.from_sq() != move.to_sq();
}

// オラクルの王手を、対象局面で同じ移動先・着手後の駒となる合法王手に対応させる。
// 元の移動元が使えない遠方駒は、同じ方向から利く飛車・角・香に限り代用する。
// 候補がない場合はMove::none()を返し、詰み・不詰は判定しない。
inline Move adjust_oracle_check(const Position& pos, Move oracle_move, bool unique_alternate = false,
                                const OslPieceNumbers* numbers = nullptr) {
    if (!well_formed_oracle_move(oracle_move))
        return Move::none();
    const Piece after = oracle_move.moved_after_piece();
    if (color_of(after) != pos.side_to_move())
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
    const Piece before = oracle_move.is_promote() ? raw_of(after) : after;
    // 成香は遠方利きを失うが、成る前の香は移動元の調整対象になる。
    if (oracle_move.is_drop() || !has_long_effect(before))
        return Move::none();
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
    Move alternate = Move::none();
    bool multiple_alternates = false;
    int alternate_number = -1;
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
        if (alternate.is_ok())
            multiple_alternates = true;
        const int number = numbers ? numbers->number_at(candidate.from_sq()) : -1;
        if (!alternate.is_ok() || (numbers && number > alternate_number))
        {
            alternate = candidate;
            alternate_number = number;
        }
    }
    // 本家は合法手へ絞る前に同じ方向の遠方駒を優先する。該当駒が
    // 成れない等の理由で使えない場合、別方向の駒には切り替えない。
    if (unique_alternate)
    {
        Bitboard attackers = pos.attackers_to(pos.side_to_move(), to);
        while (attackers)
        {
            const Square from = attackers.pop_lsb();
            if (raw_type_of(pos.piece_on(from)) == raw
                && sign(int(file_of(from)) - int(file_of(to))) == dx
                && sign(int(rank_of(from)) - int(rank_of(to))) == dy)
                return Move::none();
        }
    }
    // 本家は同じ方向の候補がなくても最後の候補を試す場合がある。
    // 比較時は、候補が一つで本家の駒番号順に依存しない場合のみ再現する。
    return unique_alternate && (!multiple_alternates || (numbers && alternate_number >= 0))
         ? alternate : Move::none();
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_ORACLE_ADJUST_H_INCLUDED
