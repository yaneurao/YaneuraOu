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
    EffectCountCache() { for (auto& by_color : values_) by_color.fill(Empty); }
    // 玉を除いた占有で逃げ道を調べる。玉を戻すと消え得るのは、移動先と
    // 玉を結ぶ直線上の利きだけ。玉自身の利きは親局面にもあるので数に含める。
    bool king_neighbor_attacked(const Position& pos, Color attack, Square king, Square to,
                                const Bitboard& occupied) {
        const Bitboard all = pos.attackers_to(to, occupied);
        const Bitboard direct = all & pos.pieces(attack);
        if (!(square_bb(king).andnot(all) & Attacks::line_bb(king, to)))
        {
            values_[attack][to] = std::uint8_t(direct.popcount());
            values_[~attack][to] = std::uint8_t((all & pos.pieces(~attack)).popcount());
        }
        return bool(direct);
    }
    unsigned count(const Position& pos, Color color, Square square) {
        auto& value = values_[color][square];
        if (value == Empty) {
#if defined(GPS_PACKED_EFFECT_STUDY)
            const auto count = effect_count(pos, color, square);
            assert(count < Empty);
            value = std::uint8_t(count);
#else
            // 利き表なしでは玉の逃げ道判定も先後を必ず一緒に保存する。
            // 片側が未計算なら両方とも未計算なので、飛角の利きを一度だけ求める。
            ASSERT_LV3(values_[~color][square] == Empty);
            const Bitboard all = pos.attackers_to(square, pos.pieces());
            for (Color side : {BLACK, WHITE})
                values_[side][square] = std::uint8_t((all & pos.pieces(side)).popcount());
#endif
        }
        return value;
    }
    CheckSupport support(const Position& pos, Color attack, Square to) {
        const int attackers = count(pos, attack, to);
#if defined(GPS_PACKED_EFFECT_STUDY)
        return {attackers, int(count(pos, ~attack, to))};
#else
        // 利き表なしでは count() が先後をまとめて保存する。受方の再判定は不要。
        ASSERT_LV3(values_[~attack][to] != Empty);
        return {attackers, values_[~attack][to]};
#endif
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
