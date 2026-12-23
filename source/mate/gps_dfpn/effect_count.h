// The experimental GPS-style effect table is optional. Normal builds keep
// using Position's existing bitboard calculation.
#ifndef GPS_DFPN_EFFECT_COUNT_H_INCLUDED
#define GPS_DFPN_EFFECT_COUNT_H_INCLUDED

#include <array>
#include <cassert>
#include <cstdint>
#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

inline unsigned effect_count(const Position& pos, Color color, Square square) {
#if defined(GPS_PACKED_EFFECT_STUDY)
    return pos.gps_effect_count(color, square);
#else
    return pos.attackers_to(color, square).popcount();
#endif
}

// 着手前の利き数。打った駒自身は含まない。
struct CheckSupport {
    int attack, defense;
};

// 親局面を変更しない１ノードの準備中に限り共有する。
class EffectCountCache {
   public:
    EffectCountCache() { values_.fill(Empty); }
    unsigned count(const Position& pos, Color color, Square square) {
        return unpack(pair(pos, square), color);
    }
    CheckSupport support(const Position& pos, Color attack, Square to) {
        const auto both = pair(pos, to);
        return {unpack(both, attack), unpack(both, ~attack)};
    }
   private:
    // 利き元は8方向で最も近い駒と各色2か所の桂に限られ、片側最大10枚。
    // 各升の下位4ビットが先手、上位4ビットが後手。0xffは未計算。
    static constexpr std::uint8_t Empty = 255;
    std::array<std::uint8_t, SQ_NB> values_;
    static int unpack(std::uint8_t both, Color color) {
        return (both >> (4 * int(color))) & 15;
    }
    std::uint8_t pair(const Position& pos, Square square) {
        auto& value = values_[square];
        if (value == Empty) {
#if defined(GPS_PACKED_EFFECT_STUDY)
            const auto black = effect_count(pos, BLACK, square);
            const auto white = effect_count(pos, WHITE, square);
#else
            const Bitboard all = pos.attackers_to(square, pos.pieces());
            const auto black = (all & pos.pieces(BLACK)).popcount();
            const auto white = (all & pos.pieces(WHITE)).popcount();
#endif
            ASSERT_LV3(black <= 10 && white <= 10);
            value = std::uint8_t(black | (white << 4));
        }
        return value;
    }
};

inline unsigned effect_count_cached(const Position& pos, Color color, Square square, EffectCountCache* cache) {
    return cache ? cache->count(pos, color, square) : effect_count(pos, color, square);
}

}  // namespace YaneuraOu::Mate::GpsDfpn

#endif  // GPS_DFPN_EFFECT_COUNT_H_INCLUDED
