// Predecessor keys for the experimental GPS df-pn DAG tracing.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PREDECESSOR_H_INCLUDED
#define GPS_DFPN_PREDECESSOR_H_INCLUDED

#include <array>
#include <optional>

#include "oracle_adjust.h"
#include "record.h"

// 将棋版Positionが使う盤面キーと同じ乱数表。Position::init()後に使用する。
namespace YaneuraOu::Zobrist {
extern HASH_KEY side;
extern HASH_KEY psq[PIECE_NB][SQ_NB_PLUS1];
}

namespace YaneuraOu::Mate::GpsDfpn {

struct PredecessorKey {
    HASH_KEY board;
    std::array<Hand, COLOR_NB> stands;
    Color turn;
};

#if defined(GPS_DFPN_TRACE_COMPARE)
// XORでは同じ駒を同じ升に２回加えると消える。本家の加算式キーでは
// 消えないので、実在しない捕獲などで生じる合成盤面を別途追跡する。
// 不正な盤面でも後続の着手で復元され得るため、各駒の個数を保持する。
class SyntheticOracleBoard {
   public:
    void reset(const Position& pos) {
        counts_ = {};
        invalid_ = 0;
        for (int s = 0; s < SQ_NB; ++s)
            if (Piece pc = pos.piece_on(Square(s)); pc != NO_PIECE)
                counts_[s][pc] = 1;
    }

    bool representable() const { return invalid_ == 0; }

    void apply(Move move, Piece captured, int direction) {
        const Piece after = move.moved_after_piece();
        if (!move.is_drop())
            change(move.from_sq(), move.is_promote() ? raw_of(after) : after, -direction);
        if (captured != NO_PIECE)
            change(move.to_sq(), captured, -direction);
        change(move.to_sq(), after, direction);
    }

   private:
    bool valid_square(Square sq) const {
        int total = 0;
        for (int pc = 0; pc < PIECE_NB; ++pc) {
            if (counts_[sq][pc] < 0)
                return false;
            total += counts_[sq][pc];
        }
        return total <= 1;
    }
    void change(Square sq, Piece pc, int delta) {
        const bool before = valid_square(sq);
        counts_[sq][pc] += delta;
        const bool after = valid_square(sq);
        invalid_ += int(before) - int(after);
    }
    std::array<std::array<int, PIECE_NB>, SQ_NB> counts_{};
    int invalid_ = 0;
};
#endif

// 本家のProofOracle::newOracleに合わせ、記録した指し手の捕獲駒を使って
// 盤面キーと手駒を進める。盤面自体は持たないため、指定された捕獲駒が
// 合成元の盤面に実在するかどうかは検査しない。手駒不足等は失敗とする。
inline std::optional<PredecessorKey> successor_key(const HASH_KEY& board,
                                                    std::array<Hand, COLOR_NB> stands,
                                                    Color turn, Move move, Piece captured) {
    if ((turn != BLACK && turn != WHITE) || !well_formed_oracle_move(move)
        || captured == PIECE_NB || !is_ok(captured))
        return std::nullopt;
    const Piece after = move.moved_after_piece();
    if (color_of(after) != turn || (move.is_promote() && !is_promoted(after)))
        return std::nullopt;
    PredecessorKey result{board ^ Zobrist::side, stands, ~turn};
    result.board ^= Zobrist::psq[after][move.to_sq()];
    if (move.is_drop())
    {
        const PieceType piece = move.move_dropped_piece();
        if (captured != NO_PIECE || move.is_promote() || !hand_exists(result.stands[turn], piece))
            return std::nullopt;
        sub_hand(result.stands[turn], piece);
    }
    else
    {
        const Piece before = move.is_promote() ? raw_of(after) : after;
        result.board ^= Zobrist::psq[before][move.from_sq()];
        if (captured != NO_PIECE)
        {
            const PieceType raw = raw_type_of(captured);
            if (color_of(captured) == turn || type_of(captured) == KING
                || type_of(captured) > DRAGON || raw < PAWN || raw >= PIECE_HAND_NB
                || hand_count(result.stands[turn], raw) >= PIECE_BIT_MASK[raw])
                return std::nullopt;
            result.board ^= Zobrist::psq[captured][move.to_sq()];
            add_hand(result.stands[turn], raw);
        }
    }
    return result;
}

// 記録した直前手を、盤面キーと手駒だけで一手戻す。
// 盤面の整合性・合法性は検査できないため、正しい局面から保存された記録に使う。
// 捕獲情報の欠落、不正な駒種や手駒の不足などは復元不能として返す。
inline std::optional<PredecessorKey> predecessor_key(const HASH_KEY& board,
                                                      std::array<Hand, COLOR_NB> stands,
                                                      Color turn, const Record& record) {
    const Move move = record.last_move;
    const Piece captured = record.last_captured;
    if ((turn != BLACK && turn != WHITE) || !well_formed_oracle_move(move)
        || captured == PIECE_NB || !is_ok(captured))
        return std::nullopt;
    const Color mover = ~turn;
    const Piece after = move.moved_after_piece();
    if (color_of(after) != mover || (move.is_promote() && !is_promoted(after)))
        return std::nullopt;
    PredecessorKey result{board ^ Zobrist::side, stands, mover};
    result.board ^= Zobrist::psq[after][move.to_sq()];
    if (move.is_drop())
    {
        const PieceType piece = move.move_dropped_piece();
        if (captured != NO_PIECE || move.is_promote()
            || hand_count(result.stands[mover], piece) >= PIECE_BIT_MASK[piece])
            return std::nullopt;
        add_hand(result.stands[mover], piece);
    }
    else
    {
        const Piece before = move.is_promote() ? raw_of(after) : after;
        result.board ^= Zobrist::psq[before][move.from_sq()];
        if (captured != NO_PIECE)
        {
            const PieceType raw = raw_type_of(captured);
            if (color_of(captured) == mover || type_of(captured) == KING
                || type_of(captured) > DRAGON || raw < PAWN || raw >= PIECE_HAND_NB
                || !hand_exists(result.stands[mover], raw))
                return std::nullopt;
            result.board ^= Zobrist::psq[captured][move.to_sq()];
            sub_hand(result.stands[mover], raw);
        }
    }
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PREDECESSOR_H_INCLUDED
