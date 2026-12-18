// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::sort and attack.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_MOVE_ORDER_H_INCLUDED
#define GPS_DFPN_MOVE_ORDER_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <vector>

#include "../../types.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 同じ移動の成り・不成を隣接させ、成りを先に置く。OSLの指し手選択は
// この並びを前提とする。その他の指し手は元の順序を可能な限り保つ。
// OSLの区間内の並べ替えはosl_move_order.hにあり、探索での利用は試験設定のみ。
template<typename Moves>
inline void order_promotion_pairs_view(Moves& moves) {
    // 成りと不成の両方がなければ、対応する組は存在しない。
    // 駒打ちは組にならないため、この判定に含めない。
    unsigned kinds = 0;
    for (Move move : moves)
        if (!move.is_drop()) {
            kinds |= move.is_promote() ? 2u : 1u;
            if (kinds == 3) break;
        }
    if (kinds != 3)
        return;
    for (std::size_t i = 0; i < moves.size(); ++i)
    {
        if (moves[i].is_drop())
            continue;
        std::size_t pair = i + 1;
        for (; pair < moves.size(); ++pair)
            if (!moves[pair].is_drop() && moves[i].from_sq() == moves[pair].from_sq()
                && moves[i].to_sq() == moves[pair].to_sq()
                && moves[i].is_promote() != moves[pair].is_promote())
                break;
        if (pair == moves.size())
            continue;
        // 間の手の順序を変えず、対応する手を直後に移す。
        std::rotate(moves.begin() + i + 1, moves.begin() + pair, moves.begin() + pair + 1);
        if (!moves[i].is_promote())
            std::swap(moves[i], moves[i + 1]);
        ++i;
    }
}

inline void order_promotion_pairs(std::vector<Move>& moves) {
    order_promotion_pairs_view(moves);
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_MOVE_ORDER_H_INCLUDED
