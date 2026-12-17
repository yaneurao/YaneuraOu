// The experimental GPS-style effect table is optional. Normal builds keep
// using Position's existing bitboard calculation.
#ifndef GPS_DFPN_EFFECT_COUNT_H_INCLUDED
#define GPS_DFPN_EFFECT_COUNT_H_INCLUDED

#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

inline unsigned effect_count(const Position& pos, Color color, Square square) {
#if defined(GPS_PACKED_EFFECT_STUDY)
    return pos.gps_effect_count(color, square);
#else
    return pos.attackers_to(color, square).popcount();
#endif
}

}  // namespace YaneuraOu::Mate::GpsDfpn

#endif  // GPS_DFPN_EFFECT_COUNT_H_INCLUDED
