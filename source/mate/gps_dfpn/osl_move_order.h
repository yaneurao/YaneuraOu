// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::sort.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_OSL_MOVE_ORDER_H_INCLUDED
#define GPS_DFPN_OSL_MOVE_ORDER_H_INCLUDED

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <tuple>
#include <vector>

#include "../../position.h"
#include "effect_count.h"

namespace YaneuraOu::Mate::GpsDfpn {

// OSLの区間内比較。入力の区間分けは指し手生成順に依存するため、
// やねうら王の生成順にそのまま適用してもOSL全体と同じ順序にはならない。
// OSLのmove_compare<Turn>と同様、比較中の手番をコンパイル時に確定する。
template<Color Turn, bool LegalEscapes = false>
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
        // 合法な玉の逃げ先には、移動前も自玉の利きがあり、相手の利きはない。
        // 玉をどけて相手の遠方駒の利きが伸びる手は合法手生成で既に除かれる。
        // 合駒と同じ区間でも比較キーの第１要素だけが確定し、残りの比較は必要。
        const bool favorable = (LegalEscapes && type_of(move.moved_after_piece()) == KING)
                            || count(turn, to) + int(move.is_drop()) > count(~turn, to);
        return std::make_tuple(favorable,
                               (rank * 16 + x) * 256 + origin, move.is_promote());
    };
#if defined(GPS_SEGMENT_KEY_CACHE_STUDY)
    // キーを比較ごとではなく手ごとに計算する研究用経路。
    // 単一局面の整列中に限る一時領域で、同値キーの比較結果も従来と揃える。
    struct KeyedMove { std::uint64_t order; Move move; };
    // 長い区間は従来の比較に戻し、再帰探索のスタック使用量を抑える。
    std::array<KeyedMove, 64> keyed;
#endif
    const auto sort_range = [&](std::size_t first, std::size_t last) {
#if defined(GPS_SEGMENT_KEY_CACHE_STUDY)
        const auto size = last - first;
        if (size <= 1) return;
        if (size <= keyed.size()) {
            for (std::size_t i = 0; i < size; ++i) {
                const Move move = moves[first + i];
                const auto k = key(move);
                // signedの第２要素を符号反転でunsignedの昇順へ写す。
                const auto middle = std::uint32_t(std::get<1>(k)) ^ 0x80000000u;
                keyed[i] = { (std::uint64_t(std::get<0>(k)) << 33)
                           | (std::uint64_t(middle) << 1) | std::uint64_t(std::get<2>(k)), move };
            }
            std::sort(keyed.begin(), keyed.begin() + size,
                      [](const KeyedMove& left, const KeyedMove& right) { return left.order > right.order; });
            for (std::size_t i = 0; i < size; ++i) moves[first + i] = keyed[i].move;
            return;
        }
#endif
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

template<bool LegalEscapes = false>
inline void order_osl_segments(const Position& pos, std::vector<Move>& moves) {
    if (pos.side_to_move() == BLACK)
        order_osl_segments_for<BLACK, LegalEscapes>(pos, moves);
    else
        order_osl_segments_for<WHITE, LegalEscapes>(pos, moves);
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_OSL_MOVE_ORDER_H_INCLUDED
