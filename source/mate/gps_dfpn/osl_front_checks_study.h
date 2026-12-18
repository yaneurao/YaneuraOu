// Experimental adjacent board-check stages, following OSL AddEffectWithEffect.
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

// 玉の周囲の指定方向への盤上駒の直接王手。本家の駒番号順に生成する。
// 開き王手と前方での香の特殊生成は未対応として返す。
// これ以外の王手段階との合成と探索への接続はまだ行っていない。
inline std::optional<OslFrontBoardChecks> osl_adjacent_board_checks(const Position& pos, OslCheckPhase phase) {
    const Color us = pos.side_to_move();
    const Square king = pos.square<KING>(~us);
    if (!pos.gps_effect_valid() || pos.checkers() || king == SQ_NB
        || (pos.blockers_for_king(~us) & pos.pieces(us)))
        return std::nullopt;
    int df = 0, dr = 0;
    switch (phase) {
    case OslCheckPhase::Up:        dr = -1; break;
    case OslCheckPhase::UpLeft:    df =  1; dr = -1; break;
    case OslCheckPhase::UpRight:   df = -1; dr = -1; break;
    case OslCheckPhase::Left:      df =  1; break;
    case OslCheckPhase::Right:     df = -1; break;
    case OslCheckPhase::Down:      dr =  1; break;
    case OslCheckPhase::DownLeft:  df =  1; dr =  1; break;
    case OslCheckPhase::DownRight: df = -1; dr =  1; break;
    default: return std::nullopt;
    }
    const int sign = us == BLACK ? 1 : -1;
    const int file = int(file_of(king)) - sign * df;
    const int rank = int(rank_of(king)) - sign * dr;
    if (file < 0 || file >= 9 || rank < 0 || rank >= 9)
        return OslFrontBoardChecks{};
    const Square to = Square(file * 9 + rank);
    const Piece target = pos.piece_on(to);
    if (phase == OslCheckPhase::Up && osl_has_lance_effect(pos, us, to))
        return std::nullopt;
    if (target != NO_PIECE && color_of(target) == us)
        return OslFrontBoardChecks{};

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

inline std::optional<OslFrontBoardChecks> osl_front_board_checks(const Position& pos) {
    return osl_adjacent_board_checks(pos, OslCheckPhase::Up);
}

// 桂の左右それぞれの生成段階で、盤上の桂だけを本家の駒番号順に返す。
// 駒打ちとの合成は未実装。開き王手がある局面は未対応とする。
inline std::optional<OslFrontBoardChecks> osl_knight_board_checks(const Position& pos, bool left) {
    const Color us = pos.side_to_move();
    const Square king = pos.square<KING>(~us);
    if (!pos.gps_effect_valid() || pos.checkers() || king == SQ_NB
        || (pos.blockers_for_king(~us) & pos.pieces(us)))
        return std::nullopt;
    const int sign = us == BLACK ? 1 : -1;
    const int file = int(file_of(king)) - sign * (left ? 1 : -1);
    const int rank = int(rank_of(king)) + sign * 2;
    if (file < 0 || file >= 9 || rank < 0 || rank >= 9)
        return OslFrontBoardChecks{};
    const Square to = Square(file * 9 + rank);
    const Piece target = pos.piece_on(to);
    if (target != NO_PIECE && color_of(target) == us)
        return OslFrontBoardChecks{};

    OslFrontBoardChecks result;
    u64 candidates = pos.gps_effect_pieces(us, to);
    while (candidates) {
        const auto id = unsigned(pop_lsb(candidates));
        const Square from = pos.gps_piece_number_square(id);
        const Piece pc = pos.piece_on(from);
        if (type_of(pc) != KNIGHT) continue;
        const Move move = make_move(from, to, pc);
        if (pos.pseudo_legal(move, true) && pos.legal(move) && pos.gives_check(move))
            result.moves[result.size++] = move;
    }
    return result;
}
#endif

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
