// Experimental direct check-drop generation, following OSL AddEffectWithEffect.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_OSL_CHECK_DROPS_STUDY_H_INCLUDED
#define GPS_DFPN_OSL_CHECK_DROPS_STUDY_H_INCLUDED

#include <array>
#include <cstddef>
#include <optional>

#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 金・銀打ちの王手だけを本家の生成順で返す。探索には未接続。
// 王手回避中は別の生成器が必要なので未対応として返す。
struct OslGoldSilverCheckDrops {
    std::array<Move, 11> moves{};
    std::size_t size = 0;
};

inline std::optional<OslGoldSilverCheckDrops> osl_gold_silver_check_drops(const Position& pos) {
    const Color us = pos.side_to_move();
    const Square king = pos.square<KING>(~us);
    if (king == SQ_NB || pos.checkers())
        return std::nullopt;

    // df, drは攻方から見た「打ち升から玉への方向」。
    constexpr int gold[][2] = {{0,-1}, {1,-1}, {-1,-1}, {1,0}, {-1,0}, {0,1}};
    constexpr int silver[][2] = {{1,1}, {-1,1}, {0,-1}, {1,-1}, {-1,-1}};
    OslGoldSilverCheckDrops result;
    const int sign = us == BLACK ? 1 : -1;
    const auto append = [&](PieceType type, const auto& directions) {
        if (!hand_exists(pos.hand_of(us), type)) return;
        for (const auto& direction : directions) {
            const int file = int(file_of(king)) - sign * direction[0];
            const int rank = int(rank_of(king)) - sign * direction[1];
            if (file < 0 || file >= 9 || rank < 0 || rank >= 9) continue;
            const Square to = Square(file * 9 + rank);
            if (pos.piece_on(to) == NO_PIECE)
                result.moves[result.size++] = make_move_drop(type, to, us);
        }
    };
    append(GOLD, gold);
    append(SILVER, silver);
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
