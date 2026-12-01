// Based on OpenShogiLib std/osl/checkmate/proofNumberTable.cc.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_LIBERTY_PATTERN_H_INCLUDED
#define GPS_DFPN_LIBERTY_PATTERN_H_INCLUDED

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>

#include "../../attacks.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct LibertyPattern {
    std::uint8_t liberty;
    bool has_effect;
};

// OSLの方向順 UL,U,UR,L,R,DL,D,DR。攻方から見た黒向きの正規化座標。
// liberty_maskは、玉から見た対応する8近傍のうち元々動ける升。
// long_checkは玉から2升離れた位置に駒を置いた表に対応する。
// 盤の端や局面の駒は表には含めず、呼び出し側でマスクに反映する。
inline LibertyPattern liberty_pattern(PieceType type, unsigned direction, bool long_check,
                                      std::uint8_t liberty_mask) {
    assert(type >= PAWN && type <= DRAGON && direction < 8);
    if (!long_check && type == KING)
        return {0, false};
    constexpr std::array<int, 8> offsets = {8, -1, -10, 9, -9, 10, 1, -8};
    const Square king = SQ_55;
    const Square from = Square(int(king) - offsets[direction] * (long_check ? 2 : 1));
    const Bitboard effects = Attacks::attacks_bb(make_piece(BLACK, type), from);
    unsigned count = 0;
    for (unsigned i = 0; i < offsets.size(); ++i)
        if (liberty_mask & (1u << i))
        {
            const Square escape = Square(int(king) - offsets[i]);
            if (escape != from && !(effects & escape))
                ++count;
        }
    return {static_cast<std::uint8_t>(std::max(count, 1u)), bool(effects & king)};
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_LIBERTY_PATTERN_H_INCLUDED
