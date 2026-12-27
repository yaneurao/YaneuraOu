// Based on OpenShogiLib std/osl/checkmate/dfpn.cc and proofPieces.h.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_TERMINAL_H_INCLUDED
#define GPS_DFPN_TERMINAL_H_INCLUDED

#include <cassert>

#include "check_moves.h"
#include "escape_moves.h"
#include "proof_pieces.h"
#include "record.h"

namespace YaneuraOu::Mate::GpsDfpn {

// OSLのinUnblockableCheck。両王手、駒を挟めない隣接王手や桂馬の王手。
// 王手がない場合はfalse。手番側の玉について呼ぶ。
inline bool unblockable_check(const Position& pos) {
    const Bitboard checkers = pos.checkers();
    if (!checkers)
        return false;
    if (checkers.more_than_one())
        return true;
    const Square king = pos.square<KING>(pos.side_to_move());
    assert(king != SQ_NB);
    return !Attacks::between_exclusive_bb(king, checkers.lsb());
}

// 王手がない攻方の終端では、受方の独占する駒を反証駒に含める。
// 相手玉のない局面は探索対象外として、終端結果を確定しない。
inline bool set_attack_leaf(const Position& pos, const CheckMoves& checks, Record& record) {
    const Color attack = pos.side_to_move();
    assert(record.stands[attack] == pos.hand_of(attack)
           && record.stands[~attack] == pos.hand_of(~attack));
    if (pos.square<KING>(~attack) == SQ_NB || !checks.moves.empty())
        return false;
    const Hand pieces = add_monopolized_pieces(HAND_ZERO, record.stands[~attack],
                                               record.stands[attack]);
    record.set_disproof_pieces(pieces);
    record.proof_disproof = checks.has_pawn_checkmate ? ProofDisproof::pawn_checkmate()
                                                     : ProofDisproof::no_checkmate();
    return true;
}

// 受方の玉に王手があり、全応手がない場合だけNoEscapeを確定する。
// 直前の歩打ちによる打歩詰めへの変換は呼び出し側が行う。
inline void set_no_escape(const Position& pos, Record& record) {
    ASSERT_LV3(pos.checkers());
    const Color defense = pos.side_to_move();
    assert(record.stands[defense] == pos.hand_of(defense)
           && record.stands[~defense] == pos.hand_of(~defense));
    Hand pieces = HAND_ZERO;
    if (!unblockable_check(pos))
        pieces = add_monopolized_pieces(pieces, record.stands[~defense], record.stands[defense]);
    record.set_proof_pieces(pieces);
    record.proof_disproof = ProofDisproof::no_escape();
}

inline bool set_defense_leaf(const Position& pos, const EscapeMoves& escapes, Record& record) {
    if (!escapes.in_check || !escapes.moves.empty())
        return false;
    set_no_escape(pos, record);
    return true;
}

// rshogi の checked_mate_1ply と同様、応手の有無だけを調べる。
// LEGAL_ALL と同じく不成も生成し、最初の合法手で検査を打ち切る。
inline bool verify_no_escape(const Position& pos, Record& record) {
    if (!pos.checkers())
        return false;
    for (Move move : MoveList<EVASIONS_ALL>(pos))
        if (pos.legal(move))
            return false;
    set_no_escape(pos, record);
    return true;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_TERMINAL_H_INCLUDED
