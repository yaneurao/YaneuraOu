// Based on the check-generation phase classifier in cshogi's OSL df-pn port,
// src/osl_dfpn.cpp (5e9e03d8), GPL-3.0. Not yet connected to the search.
#ifndef GPS_DFPN_OSL_CHECK_PHASE_H_INCLUDED
#define GPS_DFPN_OSL_CHECK_PHASE_H_INCLUDED

#include <cstdlib>
#include <optional>

#include "../../attacks.h"
#include "../../position.h"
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

// 開き王手の可能性がある手は保留し、それ以外の直接王手だけを分類する。
// moveは合法な王手。王手回避中の攻方の生成順は異なるため、ここでは扱わない。
inline std::optional<OslCheckPhase> osl_check_direct_phase(const Position& pos, Move move) {
    if (!move.is_ok() || move.is_drop() || pos.checkers())
        return std::nullopt;
    const Square from = move.from_sq(), to = move.to_sq();
    const Color attack = pos.side_to_move();
    const Square king = pos.square<KING>(~attack);
    if (from < SQ_ZERO || from >= SQ_NB || to < SQ_ZERO || to >= SQ_NB || king == SQ_NB
        || pos.blockers_for_king(~attack).test(from))
        return std::nullopt;
    Bitboard occupied = pos.pieces();
    occupied ^= from;
    occupied |= to;
    const Piece after = move.moved_after_piece();
    if (!Attacks::attacks_bb(after, to, occupied).test(king))
        return std::nullopt;
    const PieceType type = type_of(after);
    if (type == KNIGHT)
        return OslCheckPhase::Knight;
    const int sign = attack == BLACK ? 1 : -1;
    const int df = sign * (int(file_of(king)) - int(file_of(to)));
    const int dr = sign * (int(rank_of(king)) - int(rank_of(to)));
    const auto direction = [](int x, int y) -> std::optional<OslCheckPhase> {
        if (x == 0 && y == -1) return OslCheckPhase::Up;
        if (x == 1 && y == -1) return OslCheckPhase::UpLeft;
        if (x == -1 && y == -1) return OslCheckPhase::UpRight;
        if (x == 1 && y == 0) return OslCheckPhase::Left;
        if (x == -1 && y == 0) return OslCheckPhase::Right;
        if (x == 0 && y == 1) return OslCheckPhase::Down;
        if (x == 1 && y == 1) return OslCheckPhase::DownLeft;
        if (x == -1 && y == 1) return OslCheckPhase::DownRight;
        return std::nullopt;
    };
    if (df >= -1 && df <= 1 && dr >= -1 && dr <= 1)
        return direction(df, dr);
    if (type == BISHOP || type == HORSE)
        return OslCheckPhase::BishopLong;
    if (type == ROOK || type == DRAGON)
        return OslCheckPhase::RookLong;
    if (df == 0 || dr == 0 || std::abs(df) == std::abs(dr))
        return direction((df > 0) - (df < 0), (dr > 0) - (dr < 0));
    return std::nullopt;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_OSL_CHECK_PHASE_H_INCLUDED
