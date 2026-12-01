// Based on cshogi's OSL escape generator (src/generateMoves.cpp, 5e9e03d8), GPL-3.0.
#ifndef GPS_DFPN_OSL_ESCAPE_PHASE_H_INCLUDED
#define GPS_DFPN_OSL_ESCAPE_PHASE_H_INCLUDED

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <utility>

#include "../../attacks.h"
#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class OslEscapePhase { Capture = 0, King = 1, BlockMove = 2, BlockDrop = 3 };

// 合法な応手を、王手駒の捕獲・玉の移動・合駒に分類する。
// 合駒の距離は玉に近い升から1。生成順や合駒の省略は決めない。
inline std::optional<std::pair<OslEscapePhase, int>> osl_escape_phase(const Position& pos, Move move) {
    if (!move.is_ok() || !pos.checkers())
        return std::nullopt;
    const Square king = pos.square<KING>(pos.side_to_move());
    if (king == SQ_NB || move.to_sq() < SQ_ZERO || move.to_sq() >= SQ_NB)
        return std::nullopt;
    if (!move.is_drop() && move.from_sq() == king)
        return std::make_pair(OslEscapePhase::King, 0);
    auto checkers = pos.checkers();
    const Square checker = checkers.pop_lsb();
    if (checkers)
        return std::nullopt; // 両王手では玉以外の応手は扱わない。
    if (!move.is_drop() && move.to_sq() == checker)
        return std::make_pair(OslEscapePhase::Capture, 0);
    if (!Attacks::between_exclusive_bb(king, checker).test(move.to_sq()))
        return std::nullopt;
    const int distance = std::max(std::abs(int(file_of(king)) - int(file_of(move.to_sq()))),
                                  std::abs(int(rank_of(king)) - int(rank_of(move.to_sq()))));
    return std::make_pair(move.is_drop() ? OslEscapePhase::BlockDrop : OslEscapePhase::BlockMove, distance);
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_OSL_ESCAPE_PHASE_H_INCLUDED
