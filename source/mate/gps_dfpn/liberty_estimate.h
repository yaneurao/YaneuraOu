// Based on OpenShogiLib std/osl/checkmate/proofNumberTable.h, countLiberty.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_LIBERTY_ESTIMATE_H_INCLUDED
#define GPS_DFPN_LIBERTY_ESTIMATE_H_INCLUDED

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <optional>

#include "../../position.h"
#include "effect_count.h"
#include "liberty_pattern.h"
#include "additional_effect.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 背後の利きは、候補の結果に必要な場合だけ呼び出し側から得る。
template<typename AdditionalEffect, typename CountEffect>
FORCE_INLINE std::optional<std::uint32_t> liberty_proof_estimate_impl(
  const Position& pos, Move move, std::uint8_t liberty_mask, AdditionalEffect additional_effect,
  CountEffect count_effect) {
    assert(move.is_ok() && move.moved_after_piece() != NO_PIECE);
    const Color attack = pos.side_to_move();
    const Square king = pos.square<KING>(~attack);
    if (king == SQ_NB)
        return std::nullopt;
    const Square to = move.to_sq();
    const PieceType type = type_of(move.moved_after_piece());
    const int liberty_count = POPCNT32(liberty_mask);
    if (type == KNIGHT)
        return std::uint32_t(std::max(1, liberty_count + count_effect(~attack)));

    // OSL の Board_Table と同様に着手先から玉への方向を表引きする。
    // 開き王手では着手先が玉と同じ筋・段・斜線上にないこともある。
    auto directions = Effect8::directions_of(to, king);
    if (!directions)
        return std::uint32_t(std::max(1, liberty_count - 1));
    const auto dir = Effect8::pop_directions(directions);
    constexpr std::array<int, 8> steps = {SQ_RU, SQ_R, SQ_RD, SQ_U, SQ_D, SQ_LU, SQ_L, SQ_LD};
    const int delta = int(king) - int(to);
    const bool neighboring = delta == steps[dir];
    // Effect8 の RU,R,RD,U,D,LU,L,LD を攻方から見た OSL の方向番号に変換。
    constexpr std::array<unsigned, 8> osl_direction = {2, 4, 7, 1, 6, 0, 3, 5};
    const unsigned direction = osl_direction[attack == BLACK ? dir : ~dir];

    PieceType pattern_type = type;
    if (!neighboring && delta != 2 * steps[dir])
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
    int result = pattern.liberty + int(!neighboring && pattern.has_effect)
               + count_effect(~attack);
    if (neighboring)
    {
        const int support = count_effect(attack);
        if ((move.is_drop() && support > 0)
            || (!move.is_drop() && (support >= 2 || additional_effect())))
            --result;
    }
    assert(result > 0);
    return std::uint32_t(result);
}

// 自由度だけを調べる場合は必要な側の利きだけを取得する。
template<typename AdditionalEffect>
inline std::optional<std::uint32_t> liberty_proof_estimate_only(
  const Position& pos, Move move, std::uint8_t liberty_mask, AdditionalEffect additional_effect,
  EffectCountCache* effect_cache) {
    return liberty_proof_estimate_impl(pos, move, liberty_mask, additional_effect, [&](Color side) {
        return int(effect_count_cached(pos, side, move.to_sq(), effect_cache));
    });
}

// OSLのcountLiberty。追加の遠方利きを明示する版は個別の判定やテストにも使う。
inline std::optional<std::uint32_t> liberty_proof_estimate(
  const Position& pos, Move move, std::uint8_t liberty_mask, bool additional_effect,
  EffectCountCache* effect_cache = nullptr) {
    return liberty_proof_estimate_only(pos, move, liberty_mask, [additional_effect] { return additional_effect; }, effect_cache);
}

// 王手の駒が移動の場合に限り、必要な背後の利きを局面から調べる。
inline std::optional<std::uint32_t> liberty_proof_estimate(
  const Position& pos, Move move, std::uint8_t liberty_mask, EffectCountCache* effect_cache = nullptr) {
    assert(move.is_ok() && move.moved_after_piece() != NO_PIECE);
    return liberty_proof_estimate_only(pos, move, liberty_mask, [&] {
        return has_additional_attack(pos, move.to_sq(), pos.side_to_move());
    }, effect_cache);
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_LIBERTY_ESTIMATE_H_INCLUDED
