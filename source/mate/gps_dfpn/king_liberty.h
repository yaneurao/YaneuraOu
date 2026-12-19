// Based on OpenShogiLib core/osl/bits/king8Info.cc and proofNumberTable.cc.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_KING_LIBERTY_H_INCLUDED
#define GPS_DFPN_KING_LIBERTY_H_INCLUDED

#include <array>
#include <cassert>
#include <cstdint>

#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

#if defined(GPS_PACKED_EFFECT_STUDY)
// OSLのEdgeTableと同様、端を除いた升に向かう方向を玉位置ごとに持つ。
// ビット順は攻方から見たUL,U,UR,L,R,DL,D,DR。
inline constexpr auto king_interior_direction_mask = [] {
    std::array<std::array<std::uint8_t, SQ_NB>, COLOR_NB> result{};
    constexpr std::array<int, 8> dx = {1, 0, -1, 1, -1, 1, 0, -1};
    constexpr std::array<int, 8> dy = {-1, -1, -1, 0, 0, 1, 1, 1};
    for (int color = BLACK; color < COLOR_NB; ++color)
        for (int sq = SQ_ZERO; sq < SQ_NB; ++sq) {
            const int sign = color == BLACK ? -1 : 1;
            for (unsigned i = 0; i < dx.size(); ++i) {
                const int file = int(file_of(Square(sq))) + sign * dx[i];
                const int rank = int(rank_of(Square(sq))) + sign * dy[i];
                if (file > 0 && file < 8 && rank > 0 && rank < 8)
                    result[color][sq] |= std::uint8_t(1u << i);
            }
        }
    return result;
}();
#endif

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
    std::uint8_t result = 0;
    for (unsigned i = 0; i < dx.size(); ++i)
    {
        const int file = int(file_of(king)) + sign * dx[i];
        const int rank = int(rank_of(king)) + sign * dy[i];
        if (file < 0 || file >= 9 || rank < 0 || rank >= 9)
            continue;
        if (exclude_edge && (file == 0 || file == 8 || rank == 0 || rank == 8))
            continue;
        const Square to = File(file) | Rank(rank);
        const Piece piece = pos.piece_on(to);
        if (piece != NO_PIECE && color_of(piece) == defense)
            continue;
        if (!pos.attackers_to(attack, to, occupied))
            result |= std::uint8_t(1u << i);
    }
#if defined(GPS_PACKED_EFFECT_STUDY) && defined(GPS_PACKED_EFFECT_VERIFY)
    if (pos.gps_effect_valid() && cached_liberty() != result) std::abort();
#endif
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_KING_LIBERTY_H_INCLUDED
