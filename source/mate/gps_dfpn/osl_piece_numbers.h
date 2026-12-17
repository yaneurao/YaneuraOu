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

#if defined(GPS_PACKED_EFFECT_STUDY)
// 差分更新済みの利き表にある本家互換の駒番号を読み取る。
// 利き表が一時保留中の場合は番号を返さない。
class OslEffectPieceNumbers {
   public:
    explicit OslEffectPieceNumbers(const Position& pos) : pos_(pos) {}
    Color turn() const { return pos_.side_to_move(); }
    int number_at(Square square) const {
        if (square < SQ_ZERO || square >= SQ_NB || !pos_.gps_effect_valid()) return -1;
        return pos_.gps_piece_number(square);
    }
   private:
    const Position& pos_;
};
#endif

// 根局面から固定の駒番号を割り当てる。駒落ち・片玉を許し、
// 各駒種の総数が通常の将棋の枚数を超える場合は失敗する。
// 着手時は局面と手順の整合を呼び出し側が保つ。試験用探索でのみ使う。
class OslPieceNumbers {
   public:
    struct Info {
        Piece piece = NO_PIECE;
        Square square = SQ_NB; // 持ち駒はSQ_NB。
    };
    struct Undo {
        Color turn = BLACK;
        int moving = -1, captured = -1;
        Info moving_before, captured_before;
    };

    static std::optional<OslPieceNumbers> from_position(const Position& pos) {
        OslPieceNumbers result;
        result.board_.fill(-1);
        result.turn_ = pos.side_to_move();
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
    Color turn() const { return turn_; }

    // Moveは着手前の局面で生成した通常の32bit指し手。失敗時は状態を変更しない。
    std::optional<Undo> apply(Move move) {
        if (!move.is_ok() || !on_board(move.to_sq()))
            return std::nullopt;
        const Square to = move.to_sq();
        Undo saved;
        saved.turn = turn_;
        if (move.is_drop())
        {
            const PieceType type = move.move_dropped_piece();
            if (type < PAWN || type > GOLD || move.is_promote() || board_[to] != -1
                || move.moved_after_piece() != make_piece(turn_, type))
                return std::nullopt;
            const auto [first, last] = range(make_piece(turn_, type));
            for (int n = first; n < last; ++n)
                if (pieces_[n].piece == make_piece(turn_, type) && pieces_[n].square == SQ_NB)
                {
                    saved.moving = n;
                    break;
                }
            if (saved.moving < 0)
                return std::nullopt;
        }
        else
        {
            const Square from = move.from_sq();
            if (!on_board(from) || from == to || board_[from] < 0)
                return std::nullopt;
            saved.moving = board_[from];
            const Piece moving = pieces_[saved.moving].piece;
            if (color_of(moving) != turn_)
                return std::nullopt;
            const PieceType type = type_of(moving);
            if (move.is_promote() && (type == GOLD || type >= KING))
                return std::nullopt;
            const Piece after = move.is_promote() ? Piece(moving | PIECE_PROMOTE) : moving;
            if (move.moved_after_piece() != after)
                return std::nullopt;
            saved.captured = board_[to];
            if (saved.captured >= 0)
            {
                const Piece captured = pieces_[saved.captured].piece;
                if (color_of(captured) == turn_ || type_of(captured) == KING)
                    return std::nullopt;
            }
        }
        saved.moving_before = pieces_[saved.moving];
        if (saved.captured >= 0)
        {
            saved.captured_before = pieces_[saved.captured];
            pieces_[saved.captured] = {make_piece(turn_, raw_type_of(saved.captured_before.piece)), SQ_NB};
        }
        if (on_board(saved.moving_before.square))
            board_[saved.moving_before.square] = -1;
        pieces_[saved.moving] = {move.moved_after_piece(), to};
        board_[to] = saved.moving;
        turn_ = ~turn_;
        return saved;
    }

    // 対応するapplyの逆順に呼ぶ。Undoはその番号状態から得たものを使う。
    void undo(const Undo& saved) {
        board_[pieces_[saved.moving].square] = -1;
        pieces_[saved.moving] = saved.moving_before;
        if (on_board(saved.moving_before.square))
            board_[saved.moving_before.square] = saved.moving;
        if (saved.captured >= 0)
        {
            pieces_[saved.captured] = saved.captured_before;
            board_[saved.captured_before.square] = saved.captured;
        }
        turn_ = saved.turn;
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
    Color turn_ = BLACK;
};

#if defined(GPS_PACKED_EFFECT_STUDY)
// 探索根で振り直した番号と、履歴から引き継いだ利き表の番号を比較する。
// 同種駒の入れ替えや捕獲があるため、盤上だけでなく持駒も照合する。
inline bool osl_effect_piece_numbers_match(const Position& pos, const OslPieceNumbers& numbers) {
    if (!pos.gps_effect_valid() || numbers.turn() != pos.side_to_move()) return false;
    for (Square sq = SQ_ZERO; sq < SQ_NB; ++sq)
        if (pos.gps_piece_number(sq) != numbers.number_at(sq)) return false;
    std::uint64_t hands[COLOR_NB][PIECE_HAND_NB]{};
    for (int id = 0; id < 40; ++id) {
        const auto* piece = numbers.piece(id);
        if (piece && piece->square == SQ_NB) {
            const auto type = type_of(piece->piece);
            if (type < PAWN || type >= PIECE_HAND_NB) return false;
            hands[color_of(piece->piece)][type] |= std::uint64_t(1) << id;
        }
    }
    for (Color c : {BLACK, WHITE})
        for (PieceType pt : {PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP, ROOK})
            if (hands[c][pt] != pos.gps_hand_piece_numbers(c, pt)) return false;
    return true;
}
#endif

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_OSL_PIECE_NUMBERS_H_INCLUDED
