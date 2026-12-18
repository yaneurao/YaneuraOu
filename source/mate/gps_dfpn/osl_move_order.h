// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::sort.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_OSL_MOVE_ORDER_H_INCLUDED
#define GPS_DFPN_OSL_MOVE_ORDER_H_INCLUDED

#include <algorithm>
#include <array>
#include <cstdlib>
#include <tuple>
#include <vector>

#include "../../position.h"
#include "effect_count.h"

namespace YaneuraOu::Mate::GpsDfpn {

// OSLの区間内比較。入力の区間分けは指し手生成順に依存するため、
// やねうら王の生成順にそのまま適用してもOSL全体と同じ順序にはならない。
// OSLのmove_compare<Turn>と同様、比較中の手番をコンパイル時に確定する。
template<Color Turn>
inline void order_osl_segments_for(const Position& pos, std::vector<Move>& moves) {
    constexpr Color turn = Turn;
    std::array<std::array<int, SQ_NB>, COLOR_NB> effects;
#if defined(GPS_PACKED_EFFECT_STUDY)
    // 本家と同じく利き表を直接参照し、無効時だけ盤面からの計算をキャッシュする。
    const bool direct = pos.gps_effect_valid();
    if (!direct)
#endif
        for (auto& values : effects)
            values.fill(-1);
    const auto count = [&](Color color, Square square) {
#if defined(GPS_PACKED_EFFECT_STUDY)
        if (direct)
            return int(effect_count(pos, color, square));
#endif
        int& cached = effects[color][square];
        if (cached < 0)
            cached = effect_count(pos, color, square);
        return cached;
    };
    const auto before_type = [](Move move) {
        return move.is_promote() ? raw_type_of(move.moved_after_piece()) : type_of(move.moved_after_piece());
    };
    constexpr std::array<int, 16> osl_piece = {0, 10, 11, 12, 13, 14, 15, 9, 8, 2, 3, 4, 5, 6, 7, 0};
    const auto key = [&](Move move) {
        const Square to = move.to_sq();
        const int file = int(file_of(to)) + 1;
        const int rank = (turn == BLACK ? 1 : -1) * (int(rank_of(to)) + 1);
        const int x = (5 - std::abs(5 - file)) * 2 + (file > 5);
        const int origin = move.is_drop() ? osl_piece[before_type(move)]
                                         : (int(file_of(move.from_sq())) + 1) * 16
                                             + int(rank_of(move.from_sq())) + 2;
        return std::make_tuple(count(turn, to) + int(move.is_drop()) > count(~turn, to),
                               (rank * 16 + x) * 256 + origin, move.is_promote());
    };
    const auto sort_range = [&](std::size_t first, std::size_t last) {
        std::sort(moves.begin() + first, moves.begin() + last,
                  [&](Move left, Move right) { return key(left) > key(right); });
    };
    PieceType previous = NO_PIECE_TYPE;
    std::size_t first = 0;
    for (std::size_t i = 0; i < moves.size(); ++i)
    {
        if (moves[i].is_drop() || before_type(moves[i]) == previous)
            continue;
        sort_range(first, i);
        first = i;
        previous = before_type(moves[i]);
    }
    sort_range(first, moves.size());
}

inline void order_osl_segments(const Position& pos, std::vector<Move>& moves) {
    if (pos.side_to_move() == BLACK)
        order_osl_segments_for<BLACK>(pos, moves);
    else
        order_osl_segments_for<WHITE>(pos, moves);
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_OSL_MOVE_ORDER_H_INCLUDED
