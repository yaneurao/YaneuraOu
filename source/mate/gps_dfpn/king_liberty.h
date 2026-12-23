// Based on OpenShogiLib core/osl/bits/king8Info.cc and proofNumberTable.cc.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_KING_LIBERTY_H_INCLUDED
#define GPS_DFPN_KING_LIBERTY_H_INCLUDED

#include <array>
#include <cassert>
#include <cstdint>

#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

// OSLのEdgeTableと同様、盤上または端を除いた升に向かう方向を玉位置ごとに持つ。
// ビット順は攻方から見たUL,U,UR,L,R,DL,D,DR。
constexpr auto make_king_direction_mask(bool exclude_edge) {
    std::array<std::array<std::uint8_t, SQ_NB>, COLOR_NB> result{};
    constexpr std::array<int, 8> dx = {1, 0, -1, 1, -1, 1, 0, -1};
    constexpr std::array<int, 8> dy = {-1, -1, -1, 0, 0, 1, 1, 1};
    for (int color = BLACK; color < COLOR_NB; ++color)
        for (int sq = SQ_ZERO; sq < SQ_NB; ++sq) {
            const int sign = color == BLACK ? -1 : 1;
            for (unsigned i = 0; i < dx.size(); ++i) {
                const int file = int(file_of(Square(sq))) + sign * dx[i];
                const int rank = int(rank_of(Square(sq))) + sign * dy[i];
                const int first = exclude_edge ? 1 : 0;
                const int last = exclude_edge ? 8 : 9;
                if (file >= first && file < last && rank >= first && rank < last)
                    result[color][sq] |= std::uint8_t(1u << i);
            }
        }
    return result;
}
inline constexpr auto king_board_direction_mask = make_king_direction_mask(false);
inline constexpr auto king_interior_direction_mask = make_king_direction_mask(true);

// 玉の逃げ道には利きの有無だけが必要。短い利きで塞がる升では
// 飛角香の利きを生成しない。馬・龍・玉の近接利きは銀と金に含まれる。
template<Color Attack>
inline bool attacks_escape(const Position& pos, Square to, const Bitboard& occupied) {
    constexpr Color defense = ~Attack;
    const auto ours = pos.pieces(Attack);
    if (((Attacks::pawnEffect<defense>(to) & pos.pieces(PAWN))
         | (Attacks::knightEffect<defense>(to) & pos.pieces(KNIGHT))
         | (Attacks::silverEffect<defense>(to) & pos.pieces(SILVER_HDK))
         | (Attacks::goldEffect<defense>(to) & pos.pieces(GOLDS_HDK))) & ours)
        return true;
    // 遮蔽物を無視しても届かない遠方駒は、占有に依存する利きを求めず除く。
    const auto bishops = ours & pos.pieces(BISHOP_HORSE) & Attacks::bishopStepEffect(to);
    const auto rooks = ours & ((pos.pieces(ROOK_DRAGON) & Attacks::rookStepEffect(to))
                               | (pos.pieces(LANCE) & Attacks::lanceStepEffect<defense>(to)));
    return (bishops && (Attacks::bishopEffect(to, occupied) & bishops))
        || (rooks && (Attacks::rookEffect(to, occupied) & rooks));
}

// 攻方から見たOSLの方向順 UL,U,UR,L,R,DL,D,DR。
// 王の移動に伴う遠方駒の利きの伸びも考慮する。
// exclude_edgeはOSLのEdgeTable::resetEdgeFromLibertyに対応する。
inline std::uint8_t king_liberty_mask(const Position& pos, Color attack, bool exclude_edge) {
    assert(attack == BLACK || attack == WHITE);
    const Color defense = ~attack;
    const Square king = pos.square<KING>(defense);
    if (king == SQ_NB)
        return 0;
    constexpr std::array<int, 8> dx = {1, 0, -1, 1, -1, 1, 0, -1};
    constexpr std::array<int, 8> dy = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int sign = attack == BLACK ? -1 : 1;
#if defined(GPS_PACKED_EFFECT_STUDY)
    const auto cached_liberty = [&] {
        auto cached = std::uint8_t(pos.gps_king8_info(defense) >> 8);
        if (exclude_edge)
            cached &= king_interior_direction_mask[attack][king];
        return cached;
    };
#if !defined(GPS_PACKED_EFFECT_VERIFY)
    if (pos.gps_effect_valid()) return cached_liberty();
#endif
#endif
    const Bitboard occupied = pos.pieces() ^ king;
    const std::uint8_t directions = exclude_edge ? king_interior_direction_mask[attack][king]
                                                  : king_board_direction_mask[attack][king];
    std::uint8_t result = 0;
    for (unsigned i = 0; i < dx.size(); ++i)
    {
        if (!(directions & (1u << i)))
            continue;
        const int file = int(file_of(king)) + sign * dx[i];
        const int rank = int(rank_of(king)) + sign * dy[i];
        const Square to = File(file) | Rank(rank);
        const Piece piece = pos.piece_on(to);
        if (piece != NO_PIECE && color_of(piece) == defense)
            continue;
        // 逃げ道には攻方の利きの有無だけが必要。先後の利き数は王手の
        // 着手先で必要になったときに、玉を戻した占有で求めて共有する。
        const bool attacked = attack == BLACK ? attacks_escape<BLACK>(pos, to, occupied)
                                              : attacks_escape<WHITE>(pos, to, occupied);
        ASSERT_LV5(attacked == bool(pos.attackers_to(attack, to, occupied)));
        if (!attacked)
            result |= std::uint8_t(1u << i);
    }
#if defined(GPS_PACKED_EFFECT_STUDY) && defined(GPS_PACKED_EFFECT_VERIFY)
    if (pos.gps_effect_valid() && cached_liberty() != result) std::abort();
#endif
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_KING_LIBERTY_H_INCLUDED
