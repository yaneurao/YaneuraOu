// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::Node result handling.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_NODE_RESULT_H_INCLUDED
#define GPS_DFPN_NODE_RESULT_H_INCLUDED

#include <cassert>

#include "proof_pieces.h"
#include "record.h"

namespace YaneuraOu::Mate::GpsDfpn {

// NoEscapeは直前の歩打ち次第で打歩詰めになる。局面表に保存された
// 子の結果を変更せず、手順に対応する結果へ変換する。
inline ProofDisproof result_after_move(ProofDisproof result, Move move) {
    return result.is_pawn_drop_foul(move) ? ProofDisproof::pawn_checkmate() : result;
}

// 攻方の一手で詰みが確定した場合、子の証明駒を着手前に戻す。
inline void set_checkmate_attack(Record& parent, Color attack, const Record& child,
                                 Move move, Piece captured) {
    assert((attack == BLACK || attack == WHITE) && move.is_ok());
    assert(result_after_move(child.proof_disproof, move).is_checkmate_success());
    parent.proof_disproof = child.proof_disproof;
    parent.best_move = move;
    parent.set_proof_pieces(backward_pieces(child.proof_pieces(), move, captured,
                                           parent.stands[attack]));
}

// 受方の一手で不詰が確定した場合、子の反証駒を着手前に戻す。
inline void set_no_checkmate_defense(Record& parent, Color attack, const Record& child,
                                    Move move, Piece captured) {
    assert((attack == BLACK || attack == WHITE) && move.is_ok());
    assert(child.proof_disproof.is_checkmate_fail() && !child.proof_disproof.is_loop_detection());
    parent.proof_disproof = child.proof_disproof;
    parent.best_move = move;
    parent.set_disproof_pieces(backward_pieces(child.disproof_pieces(), move, captured,
                                              parent.stands[~attack]));
}

// 受方の全応手の証明駒を集約する。合駒不能な王手の判定は呼び出し側が行う。
inline void set_checkmate_defense(Record& parent, Color attack, bool unblockable_check) {
    assert((attack == BLACK || attack == WHITE) && parent.proof_disproof.is_checkmate_success());
    Hand pieces = parent.pieces_candidate;
    if (!unblockable_check)
        pieces = add_monopolized_pieces(pieces, parent.stands[attack], parent.stands[~attack]);
    parent.proof_disproof = ProofDisproof::checkmate(); // NoEscapeを親へ伝播させない。
    parent.set_proof_pieces(pieces);
}

// 攻方の全王手の反証駒を集約する。
inline void set_no_checkmate_attack(Record& parent, Color attack) {
    assert((attack == BLACK || attack == WHITE) && parent.proof_disproof.is_checkmate_fail()
           && !parent.proof_disproof.is_loop_detection());
    const Hand pieces = add_monopolized_pieces(parent.pieces_candidate, parent.stands[~attack],
                                               parent.stands[attack]);
    parent.set_disproof_pieces(pieces);
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_NODE_RESULT_H_INCLUDED
