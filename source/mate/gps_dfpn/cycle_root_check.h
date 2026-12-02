// Necessary structural checks for experimental GPS cycle analysis roots.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CYCLE_ROOT_CHECK_H_INCLUDED
#define GPS_DFPN_CYCLE_ROOT_CHECK_H_INCLUDED

#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class CycleRootStatus {
    Unchecked, Plausible, MissingKing, ExtraKing, UnsupportedPiece,
    TooManyPieces, DoublePawn, DeadPiece, OpponentInCheck
};

// 必要条件だけを確認する。局面への到達可能性・過去の反則・詰将棋の作意は判定しない。
// 駒落ちや盤上・持駒の不足は許す。戻り値だけで根の合法性を保証してはならない。
inline CycleRootStatus check_cycle_root_structure(const Position& pos) {
    int kings[2] = {}, counts[PIECE_HAND_NB] = {};
    unsigned pawns[2] = {};
    for (auto sq : SQ)
    {
        const auto piece = pos.piece_on(sq);
        if (piece == NO_PIECE) continue;
        if (piece >= PIECE_NB) return CycleRootStatus::UnsupportedPiece;
        const auto type = type_of(piece);
        const auto color = color_of(piece);
        if (type == KING) { ++kings[color]; continue; }
        if (type < PAWN || type > DRAGON) return CycleRootStatus::UnsupportedPiece;
        ++counts[raw_type_of(piece)];
        if (type == PAWN)
        {
            const unsigned file = 1u << static_cast<unsigned>(file_of(sq));
            if (pawns[color] & file) return CycleRootStatus::DoublePawn;
            pawns[color] |= file;
        }
        const auto rank = relative_rank(color, rank_of(sq));
        if (((type == PAWN || type == LANCE) && rank == RANK_1)
            || (type == KNIGHT && rank <= RANK_2))
            return CycleRootStatus::DeadPiece;
    }
    if (!kings[BLACK] || !kings[WHITE]) return CycleRootStatus::MissingKing;
    if (kings[BLACK] != 1 || kings[WHITE] != 1) return CycleRootStatus::ExtraKing;
    constexpr int maximum[PIECE_HAND_NB] = {0, 18, 4, 4, 4, 2, 2, 4};
    for (auto color : COLOR)
        for (PieceType type = PIECE_HAND_ZERO; type < PIECE_HAND_NB; ++type)
            counts[type] += hand_count(pos.hand_of(color), type);
    for (PieceType type = PIECE_HAND_ZERO; type < PIECE_HAND_NB; ++type)
        if (counts[type] > maximum[type]) return CycleRootStatus::TooManyPieces;
    if (pos.effected_to(pos.side_to_move(), pos.square<KING>(~pos.side_to_move())))
        return CycleRootStatus::OpponentInCheck;
    return CycleRootStatus::Plausible;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_CYCLE_ROOT_CHECK_H_INCLUDED
