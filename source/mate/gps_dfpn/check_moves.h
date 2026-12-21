// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::generateCheck.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CHECK_MOVES_H_INCLUDED
#define GPS_DFPN_CHECK_MOVES_H_INCLUDED

#include <array>
#include <cstddef>
#include <utility>
#include <vector>

#include "../../movegen.h"
#include "pawn_drop_check.h"
#include "move_order.h"
#include "osl_move_order.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct CheckMoves {
    std::vector<Move> moves;
    bool has_pawn_checkmate = false;
};

// 指し手の合法性と生成順を両方の格納形式で共有する。
template<typename Append>
inline void for_each_legal_check(const Position& pos, Append&& append) {
    if (pos.square<KING>(~pos.side_to_move()) == SQ_NB) return;
    if (pos.checkers()) {
        for (Move move : MoveList<LEGAL_ALL>(pos))
            if (pos.gives_check(move)) append(move);
    } else {
        for (Move move : MoveList<CHECKS_ALL>(pos))
            if (pos.legal(move)) append(move);
    }
}

// 攻方ノードの準備では、合法王手がないときだけ打歩詰めと通常の不詰を区別する。
// それ以外の呼び出し元には、他の王手があっても従来どおり候補の有無を返す。
enum class PawnMateCheck { Always, LeafOnly };

// 攻方の合法な王手を生成する。自玉に王手がある場合も回避王手を含む。
template<PawnMateCheck pawn_mate = PawnMateCheck::Always>
inline CheckMoves generate_check_moves(const Position& pos, bool osl_order = false,
                                       std::vector<Move>* reusable_moves = nullptr) {
    CheckMoves result;
    if (reusable_moves)
    {
        result.moves = std::move(*reusable_moves);
        result.moves.clear();
    }
    if (pos.square<KING>(~pos.side_to_move()) == SQ_NB) return result;
    for_each_legal_check(pos, [&](Move move) { result.moves.push_back(move); });
    if (pawn_mate == PawnMateCheck::Always || result.moves.empty())
        result.has_pawn_checkmate = has_pawn_drop_mate_candidate(pos);
    order_promotion_pairs(result.moves);
    if (osl_order) order_osl_segments(pos, result.moves);
    return result;
}

// 指し手だけが必要な履歴付き試験探索用。打歩詰め候補の有無は調べない。
// 固定バッファは呼出側のスタックに置かれる。収容できない場合は呼出側に通知する。
struct FixedCheckMoves {
    std::array<Move, MAX_MOVES> storage{};
    std::size_t count = 0;
    bool overflow = false;
    void push_back(Move move) {
        if (count == storage.size()) { overflow = true; return; }
        storage[count++] = move;
    }
    std::size_t size() const { return count; }
    Move* begin() { return storage.data(); }
    const Move* begin() const { return storage.data(); }
    Move* end() { return storage.data() + count; }
    const Move* end() const { return storage.data() + count; }
    Move& operator[](std::size_t index) { return storage[index]; }
    const Move& operator[](std::size_t index) const { return storage[index]; }
};
inline FixedCheckMoves generate_fixed_check_moves(const Position& pos) {
    FixedCheckMoves result;
    for_each_legal_check(pos, [&](Move move) { result.push_back(move); });
    if (!result.overflow) order_promotion_pairs_view(result);
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_CHECK_MOVES_H_INCLUDED
