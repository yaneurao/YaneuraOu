#include "mate/gps_dfpn/proof_disproof.h"
#include "mate/gps_dfpn/proof_pieces.h"
#include "mate/gps_dfpn/record.h"

#include <cassert>
#include <cstdint>

using namespace YaneuraOu;
using YaneuraOu::Mate::GpsDfpn::ProofDisproof;
using YaneuraOu::Mate::GpsDfpn::backward_pieces;
using YaneuraOu::Mate::GpsDfpn::max_pieces;
using YaneuraOu::Mate::GpsDfpn::add_monopolized_pieces;
using YaneuraOu::Mate::GpsDfpn::Record;
using YaneuraOu::Mate::GpsDfpn::RecordBase;

int main() {
    const auto unknown = ProofDisproof::unknown();
    const auto mate = ProofDisproof::checkmate();
    const auto escape = ProofDisproof::no_escape();
    const auto nomate = ProofDisproof::no_checkmate();
    const auto foul = ProofDisproof::pawn_checkmate();
    const auto loop = ProofDisproof::loop_detection();
    const auto bottom = ProofDisproof::bottom();

    assert(unknown.is_unknown() && !unknown.is_final());
    assert(mate.is_final() && mate.is_checkmate_success());
    assert(nomate.is_final() && nomate.is_checkmate_fail());
    assert(foul.proof() > 0 && foul.disproof() == 0);
    assert(loop.is_loop_detection() && !nomate.is_loop_detection());
    assert(ProofDisproof::from_raw(loop.raw()) == loop);
    assert(ProofDisproof(3, 4).raw() == ((std::uint64_t(3) << 32) | 4));

    // OpenShogiLibのproofDisproof.t.ccと同じ攻方・受方の順序。
    assert(foul.better_for_attack(nomate));
    assert(loop.better_for_attack(foul));
    assert(unknown.better_for_attack(loop));
    assert(escape.better_for_attack(unknown));
    assert(nomate.better_for_defense(foul));
    assert(foul.better_for_defense(loop));
    assert(loop.better_for_defense(unknown));
    assert(unknown.better_for_defense(mate));
    assert(mate.better_for_defense(escape));
    assert(nomate.better_for_attack(bottom) && mate.better_for_attack(bottom));
    assert(nomate.better_for_defense(bottom) && mate.better_for_defense(bottom));

    const Move pawn = make_move_drop(PAWN, SQ_52, BLACK);
    const Move gold = make_move_drop(GOLD, SQ_52, BLACK);
    assert(escape.is_pawn_drop_foul(pawn));
    assert(!escape.is_pawn_drop_foul(gold));
    assert(!escape.is_pawn_drop_foul(Move::none()));
    assert(!mate.is_pawn_drop_foul(pawn));

    // 打った駒は必要手駒に戻す。ただし、その局面の手駒の枚数を超えない。
    Hand max = HAND_ZERO;
    add_hand(max, GOLD);
    assert(backward_pieces(HAND_ZERO, gold, NO_PIECE, max) == max);
    assert(backward_pieces(max, gold, NO_PIECE, max) == max);
    assert(backward_pieces(HAND_ZERO, pawn, NO_PIECE, max) == HAND_ZERO);

    // 捕獲駒が必要手駒にあれば1枚減らす。成駒は元の駒種に戻す。
    Hand pieces = HAND_ZERO;
    add_hand(pieces, PAWN);
    add_hand(pieces, GOLD);
    const Move capture = make_move(SQ_53, SQ_52, BLACK, GOLD);
    assert(backward_pieces(pieces, capture, W_PRO_PAWN, max) == max);
    assert(backward_pieces(max, capture, W_PRO_PAWN, max) == max);
    assert(backward_pieces(pieces, capture, NO_PIECE, max) == pieces);

    Hand other = HAND_ZERO;
    add_hand(other, PAWN);
    add_hand(other, PAWN);
    assert(max_pieces(pieces, other) == Hand(pieces + PIECE_TO_HAND[PAWN]));
    assert(max_pieces(other, pieces) == max_pieces(pieces, other));
    assert(max_pieces(HAND_ZERO, pieces) == pieces);
    // 相手の持つ歩は追加せず、相手の持たない金だけ追加する。
    assert(add_monopolized_pieces(HAND_ZERO, pieces, other) == max);
    assert(add_monopolized_pieces(HAND_ZERO, pieces, HAND_ZERO) == pieces);
    assert(add_monopolized_pieces(pieces, pieces, HAND_ZERO) == pieces);

    // 局面固有情報を初期化しつつ、証明済みの結果を別の手駒構成に移す。
    Record source(pieces, HAND_ZERO);
    assert(source.proof_disproof == unknown && source.min_pdp == ProofDisproof::PROOF_MAX);
    source.proof_disproof = mate;
    source.set_proof_pieces(max);
    source.solved = 7;
    source.dag_moves = 4;
    source.node_count = 99;
    source.last_move = gold;
    source.last_to = SQ_52;
    source.need_full_width = 2;
    source.false_branch = source.dag_terminal = true;
    Record target(HAND_ZERO, pieces);
    target.set_from(source);
    assert(target.stands[WHITE] == pieces && target.stands[BLACK] == HAND_ZERO);
    assert(target.proof_disproof == mate && target.proof_pieces() == max);
    assert(target.pieces_type == RecordBase::PiecesType::Proof && target.node_count == 1);
    assert(target.solved == 0 && target.dag_moves == 0 && target.last_move == Move::none());
    assert(target.last_to == SQ_NB && !target.need_full_width && !target.false_branch
           && !target.dag_terminal);
    Record noMate(HAND_ZERO, pieces);
    noMate.proof_disproof = nomate;
    noMate.set_disproof_pieces(max);
    assert(noMate.disproof_pieces() == max);
}
