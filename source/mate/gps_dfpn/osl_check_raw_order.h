// Based on cshogi's OSL check generation ordering (src/osl_dfpn.cpp, 5e9e03d8), GPL-3.0.
#ifndef GPS_DFPN_OSL_CHECK_RAW_ORDER_H_INCLUDED
#define GPS_DFPN_OSL_CHECK_RAW_ORDER_H_INCLUDED

#include <optional>
#include <tuple>

#include "osl_check_phase.h"
#include "osl_piece_numbers.h"

namespace YaneuraOu::Mate::GpsDfpn {

using OslCheckRawKey = std::tuple<int, int, int, int, int, int>;

// 既に合法と確認された32bit王手を分類する。番号状態は同じ局面に同期していること。
// 段階・駒番号を特定できない場合は失敗する。手の順序は変更しない。
inline std::optional<OslCheckRawKey> osl_check_raw_key(const Position& pos, Move move,
                                                       const OslPieceNumbers& numbers) {
    if (numbers.turn() != pos.side_to_move())
        return std::nullopt;
    const auto phase = move.is_drop() ? osl_check_drop_phase(move) : osl_check_board_phase(pos, move);
    if (!phase)
        return std::nullopt;
    const auto subphase = osl_check_subphase(pos, move, *phase);
    if (!subphase)
        return std::nullopt;
    int origin = 0;
    if (!move.is_drop())
    {
        origin = numbers.number_at(move.from_sq());
        if (origin < 0)
            return std::nullopt;
    }
    const bool long_phase = *phase == OslCheckPhase::RookLong || *phase == OslCheckPhase::BishopLong;
    if (long_phase)
        if (const auto generator = osl_check_long_generator(pos, move, *phase))
        {
            const int number = numbers.number_at(*generator);
            if (number >= 0)
                origin = number;
        }
    const int to = (int(file_of(move.to_sq())) + 1) * 16 + int(rank_of(move.to_sq())) + 2;
    return OslCheckRawKey{int(*phase), *subphase, long_phase ? origin : to, int(move.is_drop()),
                          long_phase ? to : origin, move.is_promote() ? 0 : 1};
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_OSL_CHECK_RAW_ORDER_H_INCLUDED
