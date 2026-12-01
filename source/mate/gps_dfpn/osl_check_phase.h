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

// 駒打ちの段階を分類する。盤上の移動はosl_check_board_phaseで扱う。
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

inline std::optional<OslCheckPhase> osl_check_direction_phase(int x, int y) {
    if (x == 0 && y == -1) return OslCheckPhase::Up;
    if (x == 1 && y == -1) return OslCheckPhase::UpLeft;
    if (x == -1 && y == -1) return OslCheckPhase::UpRight;
    if (x == 1 && y == 0) return OslCheckPhase::Left;
    if (x == -1 && y == 0) return OslCheckPhase::Right;
    if (x == 0 && y == 1) return OslCheckPhase::Down;
    if (x == 1 && y == 1) return OslCheckPhase::DownLeft;
    if (x == -1 && y == 1) return OslCheckPhase::DownRight;
    return std::nullopt;
}

// 同じ生成段階の中で、方向や盤上の移動・駒打ちを区別する。
// moveは合法な王手で、phaseは同じ手に対する上記の分類結果。
inline std::optional<int> osl_check_subphase(const Position& pos, Move move, OslCheckPhase phase) {
    if (!move.is_ok() || move.to_sq() < SQ_ZERO || move.to_sq() >= SQ_NB || pos.checkers())
        return std::nullopt;
    const Color attack = pos.side_to_move();
    const Square king = pos.square<KING>(~attack);
    if (king == SQ_NB)
        return std::nullopt;
    const int sign = attack == BLACK ? 1 : -1;
    const int df = sign * (int(file_of(king)) - int(file_of(move.to_sq())));
    const int dr = sign * (int(rank_of(king)) - int(rank_of(move.to_sq())));
    if (phase == OslCheckPhase::Knight)
    {
        const int side = df == 1 && dr == -2 ? 0 : df == -1 && dr == -2 ? 1 : 2;
        return side * 2 + int(move.is_drop());
    }
    if (!move.is_drop())
        return 0;
    const PieceType type = move.move_dropped_piece();
    if (type == PAWN) return 1;
    if (type == LANCE) return 2;
    if (df != 0 && dr != 0 && std::abs(df) != std::abs(dr))
        return std::nullopt;
    const auto direction = osl_check_direction_phase((df > 0) - (df < 0), (dr > 0) - (dr < 0));
    if (!direction)
        return std::nullopt;
    switch (type)
    {
    case GOLD:
        switch (*direction) {
        case OslCheckPhase::Up: return 0;
        case OslCheckPhase::UpLeft: return 1;
        case OslCheckPhase::UpRight: return 2;
        case OslCheckPhase::Left: return 3;
        case OslCheckPhase::Right: return 4;
        case OslCheckPhase::Down: return 5;
        default: return 6;
        }
    case SILVER:
        switch (*direction) {
        case OslCheckPhase::DownLeft: return 0;
        case OslCheckPhase::DownRight: return 1;
        case OslCheckPhase::Up: return 2;
        case OslCheckPhase::UpLeft: return 3;
        case OslCheckPhase::UpRight: return 4;
        default: return 5;
        }
    case BISHOP:
        switch (*direction) {
        case OslCheckPhase::DownLeft: return 0;
        case OslCheckPhase::DownRight: return 1;
        case OslCheckPhase::UpLeft: return 2;
        case OslCheckPhase::UpRight: return 3;
        default: return 4;
        }
    case ROOK:
        switch (*direction) {
        case OslCheckPhase::Up: return 0;
        case OslCheckPhase::Left: return 1;
        case OslCheckPhase::Right: return 2;
        case OslCheckPhase::Down: return 3;
        default: return 4;
        }
    default: return std::nullopt;
    }
}

// 直接王手と、遠方利きによる開き王手を分類する。
// moveは合法な王手。王手回避中の攻方の生成順は異なるため、ここでは扱わない。
inline std::optional<OslCheckPhase> osl_check_board_phase(const Position& pos, Move move) {
    if (!move.is_ok() || move.is_drop() || pos.checkers())
        return std::nullopt;
    const Square from = move.from_sq(), to = move.to_sq();
    const Color attack = pos.side_to_move();
    const Square king = pos.square<KING>(~attack);
    if (from < SQ_ZERO || from >= SQ_NB || to < SQ_ZERO || to >= SQ_NB || king == SQ_NB)
        return std::nullopt;
    Bitboard occupied = pos.pieces();
    occupied ^= from;
    occupied |= to;
    const Piece after = move.moved_after_piece();
    const PieceType type = type_of(after);
    const bool direct = Attacks::attacks_bb(after, to, occupied).test(king);
    const bool blocker = pos.blockers_for_king(~attack).test(from);
    const bool direct_unpromoted_long = direct && (type == ROOK || type == BISHOP);
    if (blocker && !direct_unpromoted_long)
    {
        // 王と移動元の間に他の駒がなく、移動元だけが遠方利きを遮る場合。
        if (!(Attacks::between_exclusive_bb(king, from) & pos.pieces()))
        {
            Bitboard without = pos.pieces();
            without ^= from;
            Bitboard rook = pos.pieces(attack, ROOK, DRAGON) & Attacks::rookEffect(king, without);
            Bitboard bishop = pos.pieces(attack, BISHOP, HORSE) & Attacks::bishopEffect(king, without);
            while (rook)
            {
                const Square pinner = rook.pop_lsb();
                if ((Attacks::between_exclusive_bb(king, pinner) & pos.pieces()) == square_bb(from))
                    return OslCheckPhase::RookLong;
            }
            while (bishop)
            {
                const Square pinner = bishop.pop_lsb();
                if ((Attacks::between_exclusive_bb(king, pinner) & pos.pieces()) == square_bb(from))
                    return OslCheckPhase::BishopLong;
            }
        }
    }
    if (!direct)
    {
        if (!blocker || Attacks::line_bb(king, from).test(to))
            return std::nullopt;
        // 飛車・角以外の開きは移動元から玉への方向を使う。
        const int sign = attack == BLACK ? 1 : -1;
        const int df = sign * (int(file_of(king)) - int(file_of(from)));
        const int dr = sign * (int(rank_of(king)) - int(rank_of(from)));
        if (df != 0 && dr != 0 && std::abs(df) != std::abs(dr))
            return std::nullopt;
        return osl_check_direction_phase((df > 0) - (df < 0), (dr > 0) - (dr < 0));
    }
    if (type == KNIGHT)
        return OslCheckPhase::Knight;
    const int sign = attack == BLACK ? 1 : -1;
    const int df = sign * (int(file_of(king)) - int(file_of(to)));
    const int dr = sign * (int(rank_of(king)) - int(rank_of(to)));
    if (df >= -1 && df <= 1 && dr >= -1 && dr <= 1)
        return osl_check_direction_phase(df, dr);
    if (type == BISHOP || type == HORSE)
        return OslCheckPhase::BishopLong;
    if (type == ROOK || type == DRAGON)
        return OslCheckPhase::RookLong;
    if (df == 0 || dr == 0 || std::abs(df) == std::abs(dr))
        return osl_check_direction_phase((df > 0) - (df < 0), (dr > 0) - (dr < 0));
    return std::nullopt;
}

// 飛車・角の遠方段階を生成した駒の位置。直接移動なら移動元、開きなら背後の駒。
// moveは合法な王手で、phaseは同じ手に対するosl_check_board_phaseの結果。
inline std::optional<Square> osl_check_long_generator(const Position& pos, Move move, OslCheckPhase phase) {
    if (!move.is_ok() || move.is_drop() || pos.checkers()
        || (phase != OslCheckPhase::RookLong && phase != OslCheckPhase::BishopLong))
        return std::nullopt;
    const Square from = move.from_sq();
    const Color attack = pos.side_to_move();
    const Square king = pos.square<KING>(~attack);
    if (from < SQ_ZERO || from >= SQ_NB || king == SQ_NB)
        return std::nullopt;
    const PieceType moving = type_of(pos.piece_on(from));
    if ((phase == OslCheckPhase::RookLong && (moving == ROOK || moving == DRAGON))
        || (phase == OslCheckPhase::BishopLong && (moving == BISHOP || moving == HORSE)))
        return from;
    if (Attacks::between_exclusive_bb(king, from) & pos.pieces())
        return std::nullopt;
    Bitboard occupied = pos.pieces();
    occupied ^= from;
    Bitboard candidates = phase == OslCheckPhase::RookLong
                        ? pos.pieces(attack, ROOK, DRAGON) & Attacks::rookEffect(king, occupied)
                        : pos.pieces(attack, BISHOP, HORSE) & Attacks::bishopEffect(king, occupied);
    while (candidates)
    {
        const Square square = candidates.pop_lsb();
        if ((Attacks::between_exclusive_bb(king, square) & pos.pieces()) == square_bb(from))
            return square;
    }
    return std::nullopt;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_OSL_CHECK_PHASE_H_INCLUDED
