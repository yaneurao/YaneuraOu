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
inline LibertyPattern calculate_liberty_pattern(PieceType type, unsigned direction, bool long_check,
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

// 本家の ProofNumberTable と同じく、逃げ道・駒種・方向ごとに事前計算する。
// Attacks::init() 後の最初の問い合わせ時に初期化し、以降は全スレッドで共有する。
inline LibertyPattern liberty_pattern(PieceType type, unsigned direction, bool long_check,
                                      std::uint8_t liberty_mask) {
    assert(type >= PAWN && type <= DRAGON && direction < 8);
    using DirectionTable = std::array<LibertyPattern, 16>;
    using PieceTable = std::array<DirectionTable, PIECE_TYPE_NB>;
    static const auto table = [] {
        std::array<PieceTable, 256> result{};
        for (unsigned mask = 0; mask < result.size(); ++mask)
            for (int piece = PAWN; piece <= DRAGON; ++piece)
                for (unsigned dir = 0; dir < 16; ++dir)
                    result[mask][piece][dir] = calculate_liberty_pattern(
                      PieceType(piece), dir & 7, dir >= 8, std::uint8_t(mask));
        return result;
    }();
    return table[liberty_mask][type][direction + (long_check ? 8 : 0)];
}

struct MoveLibertyPatterns {
    std::uint8_t major;
    std::uint8_t promoted;
    std::uint8_t other;
};

// 本家の pmajor_liberty / promote_liberty / other_move_liberty に対応する。
// 候補升と逃げ道が重なった場合も、従来の見積もりと同じ計算をする。
inline MoveLibertyPatterns calculate_move_liberty_patterns(std::uint8_t liberty, std::uint8_t moves) {
    int count = 0;
    for (unsigned i = 0; i < 8; ++i)
        count += (liberty >> i) & 1u;
    int major = std::max(2, count) - 1;
    int promoted = major, other = major;
    if (major > 1)
        for (unsigned i = 0; i < 8; ++i)
            if (moves & (1u << i)) {
                major = std::min(major, int(liberty_pattern(DRAGON, i, false, liberty).liberty));
                major = std::min(major, int(liberty_pattern(HORSE, i, false, liberty).liberty));
                for (PieceType type : {PAWN, LANCE, KNIGHT, SILVER, BISHOP, ROOK, GOLD,
                                       PRO_PAWN, PRO_LANCE, PRO_KNIGHT, PRO_SILVER}) {
                    const auto pattern = liberty_pattern(type, i, false, liberty);
                    if (!pattern.has_effect)
                        continue;
                    promoted = std::min(promoted, int(pattern.liberty));
                    if (i != 1 || (type != GOLD && type != PRO_PAWN && type != PRO_LANCE
                                   && type != PRO_KNIGHT && type != PRO_SILVER))
                        other = std::min(other, int(pattern.liberty));
                }
            }
    return {std::uint8_t(major), std::uint8_t(promoted), std::uint8_t(other)};
}

inline MoveLibertyPatterns move_liberty_patterns(std::uint8_t liberty, std::uint8_t moves) {
    using MoveTable = std::array<MoveLibertyPatterns, 256>;
    static const auto table = [] {
        std::array<MoveTable, 256> result{};
        for (unsigned liberty = 0; liberty < 256; ++liberty)
            for (unsigned moves = 0; moves < 256; ++moves)
                result[liberty][moves] = calculate_move_liberty_patterns(
                  std::uint8_t(liberty), std::uint8_t(moves));
        return result;
    }();
    return table[liberty][moves];
}

// 本家の駒種順 GOLD, PAWN, LANCE, KNIGHT, SILVER, BISHOP, ROOK。
inline constexpr std::array<PieceType, 7> drop_liberty_piece_types = {
  GOLD, PAWN, LANCE, KNIGHT, SILVER, BISHOP, ROOK};

// drop_liberty[逃げ道と打ち場所][残り逃げ道数] は、その数以下に
// 抑えられる駒種のビット集合。本家 ProofNumberTable の表と同じ並び。
inline const std::array<std::uint8_t, 8>& drop_liberty_patterns(std::uint8_t liberty,
                                                               std::uint8_t drops) {
    using Patterns = std::array<std::uint8_t, 8>;
    struct Table {
      std::array<Patterns, 65536> values{};
      Table() {
        for (unsigned mask = 0; mask < values.size(); ++mask) {
            const auto liberty = std::uint8_t(mask >> 8);
            const auto drops = std::uint8_t(mask);
            int count = 0;
            for (unsigned i = 0; i < 8; ++i)
                count += (liberty >> i) & 1u;
            if (count <= 2)
                continue;
            for (unsigned p = 0; p < drop_liberty_piece_types.size(); ++p) {
                int minimum = count;
                for (unsigned dir = 0; dir < 8; ++dir)
                    if ((drops & (1u << dir)) && !(liberty & (1u << dir))) {
                        const auto pattern = liberty_pattern(drop_liberty_piece_types[p], dir, false, liberty);
                        if (pattern.has_effect)
                            minimum = std::min(minimum, int(pattern.liberty));
                    }
                for (int remaining = minimum; remaining < count; ++remaining)
                    values[mask][remaining] |= std::uint8_t(1u << p);
            }
        }
      }
    };
    // 512 KiBの表を一時的にスタックへ置かず、静的領域で初期化する。
    static const Table table;
    return table.values[(unsigned(liberty) << 8) | drops];
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_LIBERTY_PATTERN_H_INCLUDED
