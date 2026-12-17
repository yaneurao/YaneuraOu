// Based on OpenShogiLib std/osl/checkmate/proofNumberTable.h, countLiberty.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_LIBERTY_ESTIMATE_H_INCLUDED
#define GPS_DFPN_LIBERTY_ESTIMATE_H_INCLUDED

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <optional>

#include "../../position.h"
#include "effect_count.h"
#include "liberty_pattern.h"
#include "additional_effect.h"

namespace YaneuraOu::Mate::GpsDfpn {

// OSLのcountLiberty。玉周辺のマスクと追加の遠方利きは呼び出し側が渡す。
// additional_effectは着手先を直接守る駒の背後から同じ升へ利く攻方の駒の有無。
// この明示的な引数を受け取る版は、個別の判定やテストに使う。
inline std::optional<std::uint32_t> liberty_proof_estimate(
  const Position& pos, Move move, std::uint8_t liberty_mask, bool additional_effect) {
    assert(move.is_ok() && move.moved_after_piece() != NO_PIECE);
    const Color attack = pos.side_to_move();
    const Square king = pos.square<KING>(~attack);
    if (king == SQ_NB)
        return std::nullopt;
    const Square to = move.to_sq();
    const PieceType type = type_of(move.moved_after_piece());
    const int defense_support = effect_count(pos, ~attack, to);
    int liberty_count = 0;
    for (unsigned bit = 0; bit < 8; ++bit)
        liberty_count += (liberty_mask >> bit) & 1u;
    if (type == KNIGHT)
        return std::uint32_t(std::max(1, liberty_count + defense_support));

    const int sign = attack == BLACK ? 1 : -1;
    const int dx = (int(file_of(king)) - int(file_of(to))) * sign;
    const int dy = (int(rank_of(king)) - int(rank_of(to))) * sign;
    const int distance = std::max(std::abs(dx), std::abs(dy));
    const bool neighboring = distance == 1;
    if (distance == 0 || (dx != 0 && dy != 0 && std::abs(dx) != std::abs(dy)))
        return std::uint32_t(std::max(1, liberty_count - 1));
    constexpr std::array<int, 8> dirs_x = {1, 0, -1, 1, -1, 1, 0, -1};
    constexpr std::array<int, 8> dirs_y = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int norm_x = (dx > 0) - (dx < 0);
    const int norm_y = (dy > 0) - (dy < 0);
    unsigned direction = 0;
    while (direction < dirs_x.size()
           && (dirs_x[direction] != norm_x || dirs_y[direction] != norm_y))
        ++direction;
    assert(direction < dirs_x.size());

    PieceType pattern_type = type;
    if (distance > 2)
    {
        const PieceType raw = raw_type_of(move.moved_after_piece());
        if (raw == ROOK || raw == BISHOP)
            pattern_type = raw;
        else if (type != LANCE)
            return std::uint32_t(std::max(1, liberty_count - 1));
    }
    const auto pattern = liberty_pattern(pattern_type, direction, !neighboring, liberty_mask);
    if (!pattern.liberty)
        return std::uint32_t(std::max(1, liberty_count - 1));
    int result = pattern.liberty + int(!neighboring && pattern.has_effect) + defense_support;
    if (neighboring)
    {
        const int support = effect_count(pos, attack, to);
        if ((move.is_drop() && support > 0)
            || (!move.is_drop() && (support >= 2 || additional_effect)))
            --result;
    }
    assert(result > 0);
    return std::uint32_t(result);
}

// 王手の駒が移動の場合に限り、必要な背後の利きを局面から調べる。
inline std::optional<std::uint32_t> liberty_proof_estimate(
  const Position& pos, Move move, std::uint8_t liberty_mask) {
    assert(move.is_ok() && move.moved_after_piece() != NO_PIECE);
    bool additional_effect = false;
    const Square king = pos.square<KING>(~pos.side_to_move());
    if (!move.is_drop() && king != SQ_NB && dist(move.to_sq(), king) == 1)
        additional_effect = has_additional_attack(pos, move.to_sq(), pos.side_to_move());
    return liberty_proof_estimate(pos, move, liberty_mask, additional_effect);
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_LIBERTY_ESTIMATE_H_INCLUDED
