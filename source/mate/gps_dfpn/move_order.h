// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::sort and attack.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_MOVE_ORDER_H_INCLUDED
#define GPS_DFPN_MOVE_ORDER_H_INCLUDED

#include <cstddef>
#include <vector>

#include "../../types.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 同じ移動の成り・不成を隣接させ、成りを先に置く。OSLの指し手選択は
// この並びを前提とする。その他の指し手は元の順序を可能な限り保つ。
// OSLの利き・駒番号を用いた並べ替え自体は移植していない。
inline void order_promotion_pairs(std::vector<Move>& moves) {
    std::vector<Move> ordered;
    ordered.reserve(moves.size());
    std::vector<bool> used(moves.size(), false);
    for (std::size_t i = 0; i < moves.size(); ++i)
    {
        if (used[i])
            continue;
        const Move move = moves[i];
        std::size_t pair = moves.size();
        if (!move.is_drop())
            for (std::size_t j = i + 1; j < moves.size(); ++j)
                if (!used[j] && !moves[j].is_drop() && move.from_sq() == moves[j].from_sq()
                    && move.to_sq() == moves[j].to_sq() && move.is_promote() != moves[j].is_promote())
                {
                    pair = j;
                    break;
                }
        if (pair == moves.size())
            ordered.push_back(move);
        else
        {
            const Move other = moves[pair];
            ordered.push_back(move.is_promote() ? move : other);
            ordered.push_back(move.is_promote() ? other : move);
            used[pair] = true;
        }
    }
    moves.swap(ordered);
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_MOVE_ORDER_H_INCLUDED
