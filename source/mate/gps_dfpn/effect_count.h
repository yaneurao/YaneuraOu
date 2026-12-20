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

// 親局面を変更しない１ノードの準備中に限り共有する。
class EffectCountCache {
   public:
    EffectCountCache() { for (auto& by_color : values_) by_color.fill(Empty); }
    // 玉を除いた占有で調べた利きのうち、玉を戻しても変わらないものだけ使う。
    void remember_king_neighbor(Color attack, Square king, Square to, Bitboard attackers) {
        // 玉を通る長い利きが増え得る。直線上に利く駒があれば保守的に保存を見送る。
        if (attackers && (attackers & Attacks::line_bb(king, to)))
            return;
        values_[attack][to] = std::uint8_t(attackers.popcount());
    }
    unsigned count(const Position& pos, Color color, Square square) {
        auto& value = values_[color][square];
        if (value == Empty) {
            const auto count = effect_count(pos, color, square);
            assert(count < Empty);
            value = std::uint8_t(count);
        }
        return value;
    }
   private:
    static constexpr std::uint8_t Empty = 255;
    std::array<std::array<std::uint8_t, SQ_NB>, COLOR_NB> values_;
};

inline unsigned effect_count_cached(const Position& pos, Color color, Square square, EffectCountCache* cache) {
    return cache ? cache->count(pos, color, square) : effect_count(pos, color, square);
}

}  // namespace YaneuraOu::Mate::GpsDfpn

#endif  // GPS_DFPN_EFFECT_COUNT_H_INCLUDED
