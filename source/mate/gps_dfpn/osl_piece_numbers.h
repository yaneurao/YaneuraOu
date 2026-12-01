// Piece-number initialization for GPS df-pn move ordering.
// Based on cshogi's OslPieceNumberState (src/osl_dfpn.cpp, 5e9e03d8),
// a port of OpenShogiLib. cshogi is GPL-3.0; this project is GPL-3.0.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_OSL_PIECE_NUMBERS_H_INCLUDED
#define GPS_DFPN_OSL_PIECE_NUMBERS_H_INCLUDED

#include <array>
#include <optional>
#include <utility>

#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 根局面から固定の駒番号を割り当てる。駒落ち・片玉を許し、
// 各駒種の総数が通常の将棋の枚数を超える場合は失敗する。
// 現時点では着手・巻き戻しには未対応。探索本体では使わない。
class OslPieceNumbers {
   public:
    struct Info {
        Piece piece = NO_PIECE;
        Square square = SQ_NB; // 持ち駒はSQ_NB。
    };

    static std::optional<OslPieceNumbers> from_position(const Position& pos) {
        OslPieceNumbers result;
        result.board_.fill(-1);
        for (int rank = RANK_1; rank < RANK_NB; ++rank)
            for (int file = FILE_9; file >= FILE_1; --file)
            {
                const Square square = File(file) | Rank(rank);
                const Piece piece = pos.piece_on(square);
                if (piece != NO_PIECE && !result.add(piece, square))
                    return std::nullopt;
            }
        constexpr std::array<PieceType, 7> hand_types = {ROOK, BISHOP, GOLD, SILVER, KNIGHT, LANCE, PAWN};
        for (Color color : {BLACK, WHITE})
            for (PieceType type : hand_types)
                for (int i = 0; i < hand_count(pos.hand_of(color), type); ++i)
                    if (!result.add(make_piece(color, type), SQ_NB))
                        return std::nullopt;
        return result;
    }

    int number_at(Square square) const { return on_board(square) ? board_[square] : -1; }
    const Info* piece(int number) const {
        return number >= 0 && number < int(pieces_.size()) && pieces_[number].piece != NO_PIECE
             ? &pieces_[number] : nullptr;
    }

   private:
    OslPieceNumbers() = default;
    static bool on_board(Square square) { return square >= SQ_ZERO && square < SQ_NB; }
    static std::pair<int, int> range(Piece piece) {
        const PieceType type = type_of(piece) == KING ? KING : raw_type_of(piece);
        switch (type)
        {
        case PAWN: return {0, 18};
        case KNIGHT: return {18, 22};
        case SILVER: return {22, 26};
        case GOLD: return {26, 30};
        case KING: return {30, 32};
        case LANCE: return {32, 36};
        case BISHOP: return {36, 38};
        case ROOK: return {38, 40};
        default: return {0, 0};
        }
    }

    bool add(Piece piece, Square square) {
        const auto [first, last] = range(piece);
        for (int number = first; number < last; ++number)
        {
            if (pieces_[number].piece != NO_PIECE
                || (type_of(piece) == KING && number != 30 + int(color_of(piece))))
                continue;
            pieces_[number] = {piece, square};
            if (on_board(square))
                board_[square] = number;
            return true;
        }
        return false;
    }

    std::array<Info, 40> pieces_{};
    std::array<int, SQ_NB> board_{};
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_OSL_PIECE_NUMBERS_H_INCLUDED
