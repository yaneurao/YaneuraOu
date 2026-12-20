// Validation of stored moves before passing them to Position's move checks.
#ifndef GPS_DFPN_MOVE_VALIDATION_H_INCLUDED
#define GPS_DFPN_MOVE_VALIDATION_H_INCLUDED

#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 子局面キーの計算では駒打ちと移動の分岐を検査と共用する。
template<bool Drop>
inline bool well_formed_oracle_move(Move move) {
    ASSERT_LV3(move.is_drop() == Drop);
    // 移動後の駒がある32bit指し手では Move::is_ok() は必ず真（types.h 参照）。
    if (!is_ok(move.to_sq()) || move.to_sq() == SQ_NB)
        return false;
    const Piece after = move.moved_after_piece();
    if (after == NO_PIECE || !is_ok(after) || type_of(after) == NO_PIECE_TYPE
        || type_of(after) > DRAGON)
        return false;
    if constexpr (Drop)
        return !move.is_promote() && move.move_dropped_piece() >= PAWN
            && move.move_dropped_piece() < PIECE_HAND_NB && type_of(after) == move.move_dropped_piece();
    return is_ok(move.from_sq()) && move.from_sq() != SQ_NB && move.from_sq() != move.to_sq();
}

inline bool well_formed_oracle_move(Move move) {
    return move.is_drop() ? well_formed_oracle_move<true>(move) : well_formed_oracle_move<false>(move);
}

// pseudo_legal()は正常な生成手を前提とし、相手玉を取る手も自らは除外しない。
inline bool valid_position_move(const Position& pos, Move move) {
    if (!well_formed_oracle_move(move)) return false;
    const Color us = pos.side_to_move();
    const Rank to_rank = relative_rank(us, rank_of(move.to_sq()));
    // pseudo_legal() assumes a generated move: reject malformed promotions and
    // drops or non-promotions that leave an immobile piece ourselves.
    if (move.is_promote()) {
        if (relative_rank(us, rank_of(move.from_sq())) > RANK_3 && to_rank > RANK_3)
            return false;
    } else {
        const PieceType pt = type_of(move.moved_after_piece());
        if (((pt == PAWN || pt == LANCE) && to_rank == RANK_1)
            || (pt == KNIGHT && to_rank <= RANK_2))
            return false;
    }
    return type_of(pos.piece_on(move.to_sq())) != KING
        && pos.pseudo_legal(move, true) && pos.legal(move);
}
inline bool valid_stored_move(const Position& pos, Move move, Color attacker) {
    return valid_position_move(pos, move) && (pos.side_to_move() != attacker || pos.gives_check(move));
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_MOVE_VALIDATION_H_INCLUDED
