// Based on cshogi's OSL check generation ordering (src/osl_dfpn.cpp, 5e9e03d8), GPL-3.0.
#ifndef GPS_DFPN_OSL_CHECK_RAW_ORDER_H_INCLUDED
#define GPS_DFPN_OSL_CHECK_RAW_ORDER_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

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

// OSLの王手生成で後から追加される不成手。合法な盤上王手を前提とする。
inline bool osl_ignored_unpromotion(Move move, Color attack) {
    if (!move.is_ok() || move.is_drop() || move.is_promote())
        return false;
    const auto in_zone = [attack](Square square) {
        return attack == BLACK ? rank_of(square) <= RANK_3 : rank_of(square) >= RANK_7;
    };
    switch (type_of(move.moved_after_piece()))
    {
    case PAWN: return in_zone(move.to_sq());
    case LANCE: return rank_of(move.to_sq()) == (attack == BLACK ? RANK_2 : RANK_8);
    case BISHOP:
    case ROOK: return in_zone(move.from_sq()) || in_zone(move.to_sq());
    default: return false;
    }
}

// 指し手生成順の試験用。未対応の局面・手があれば入力を変更せずfalseを返す。
// 最後の不成手の並びは入力順に依存し、OSLの生成順を完全には再現しない。
inline bool order_osl_raw_checks(const Position& pos, const OslPieceNumbers& numbers, std::vector<Move>& moves) {
    if (pos.checkers() || numbers.turn() != pos.side_to_move())
        return false;
    std::vector<std::pair<OslCheckRawKey, Move>> ordered;
    std::vector<Move> unpromoted;
    ordered.reserve(moves.size());
    unpromoted.reserve(moves.size());
    for (Move move : moves)
    {
        if (osl_ignored_unpromotion(move, pos.side_to_move()))
        {
            unpromoted.push_back(move);
            continue;
        }
        const auto key = osl_check_raw_key(pos, move, numbers);
        if (!key)
            return false;
        ordered.emplace_back(*key, move);
    }
    std::sort(ordered.begin(), ordered.end(), [](const auto& left, const auto& right) {
        return left.first < right.first;
    });
    std::size_t index = 0;
    for (const auto& item : ordered)
        moves[index++] = item.second;
    for (Move move : unpromoted)
        moves[index++] = move;
    return true;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_OSL_CHECK_RAW_ORDER_H_INCLUDED
