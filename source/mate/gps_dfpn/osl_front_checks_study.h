// Experimental first board-check stage, following OSL AddEffectWithEffect.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_OSL_FRONT_CHECKS_STUDY_H_INCLUDED
#define GPS_DFPN_OSL_FRONT_CHECKS_STUDY_H_INCLUDED

#include <array>
#include <cstddef>
#include <optional>

#include "osl_check_raw_order.h"

namespace YaneuraOu::Mate::GpsDfpn {

#if defined(GPS_PACKED_EFFECT_STUDY)
struct OslFrontBoardChecks {
    std::array<Move, 80> moves{};
    std::size_t size = 0;
};

// 玉の直前への盤上駒の直接王手だけ。本家の駒番号順に生成する。
// 開き王手、玉前の自駒、香の特殊生成がある場合は未対応として返す。
// これ以外の王手段階との合成と探索への接続はまだ行っていない。
inline std::optional<OslFrontBoardChecks> osl_front_board_checks(const Position& pos) {
    const Color us = pos.side_to_move();
    const Square king = pos.square<KING>(~us);
    if (!pos.gps_effect_valid() || pos.checkers() || king == SQ_NB
        || (pos.blockers_for_king(~us) & pos.pieces(us)))
        return std::nullopt;
    const int rank = int(rank_of(king)) + (us == BLACK ? 1 : -1);
    if (rank < 0 || rank >= 9)
        return OslFrontBoardChecks{};
    const Square to = Square(int(file_of(king)) * 9 + rank);
    const Piece target = pos.piece_on(to);
    if ((target != NO_PIECE && color_of(target) == us) || osl_has_lance_effect(pos, us, to))
        return std::nullopt;

    OslFrontBoardChecks result;
    u64 candidates = pos.gps_effect_pieces(us, to);
    while (candidates) {
        const auto id = unsigned(pop_lsb(candidates));
        const Square from = pos.gps_piece_number_square(id);
        const Piece pc = pos.piece_on(from);
        const PieceType pt = type_of(pc);
        if (pt == KING) continue;
        const auto append = [&](Move move) {
            if (pos.pseudo_legal(move, true) && pos.legal(move) && pos.gives_check(move))
                result.moves[result.size++] = move;
        };
        if (pt >= PAWN && pt <= ROOK && canPromote(us, from, to))
            append(make_move_promote(from, to, pc));
        const Move plain = make_move(from, to, pc);
        if (!osl_ignored_unpromotion(plain, us))
            append(plain);
    }
    return result;
}
#endif

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
