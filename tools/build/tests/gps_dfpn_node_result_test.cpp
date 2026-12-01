#include "mate/gps_dfpn/node_result.h"
#include <cassert>

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

int main() {
    Hand pawn = HAND_ZERO, gold = HAND_ZERO;
    add_hand(pawn, PAWN);
    add_hand(gold, GOLD);
    const Move pawn_drop = make_move_drop(PAWN, SQ_52, BLACK);
    const Move gold_drop = make_move_drop(GOLD, SQ_52, BLACK);
    assert(result_after_move(ProofDisproof::no_escape(), pawn_drop) == ProofDisproof::pawn_checkmate());
    assert(result_after_move(ProofDisproof::no_escape(), gold_drop) == ProofDisproof::no_escape());
    assert(result_after_move(ProofDisproof::checkmate(), pawn_drop) == ProofDisproof::checkmate());

    Record child(HAND_ZERO, HAND_ZERO);
    child.proof_disproof = ProofDisproof::no_escape();
    child.set_proof_pieces(HAND_ZERO);
    Record attack(gold, HAND_ZERO);
    set_checkmate_attack(attack, BLACK, child, gold_drop, NO_PIECE);
    assert(attack.proof_disproof == ProofDisproof::no_escape());
    assert(attack.best_move == gold_drop && attack.proof_pieces() == gold);

    Record disproof_child(HAND_ZERO, HAND_ZERO);
    disproof_child.proof_disproof = ProofDisproof::no_checkmate();
    disproof_child.set_disproof_pieces(HAND_ZERO);
    Record defense(HAND_ZERO, gold);
    const Move white_drop = make_move_drop(GOLD, SQ_52, WHITE);
    set_no_checkmate_defense(defense, BLACK, disproof_child, white_drop, NO_PIECE);
    assert(defense.disproof_pieces() == gold && defense.best_move == white_drop);

    Record blocked(gold, HAND_ZERO);
    blocked.proof_disproof = ProofDisproof::no_escape();
    set_checkmate_defense(blocked, BLACK, false);
    assert(blocked.proof_disproof == ProofDisproof::checkmate() && blocked.proof_pieces() == gold);
    Record unblockable(gold, HAND_ZERO);
    unblockable.proof_disproof = ProofDisproof::no_escape();
    set_checkmate_defense(unblockable, BLACK, true);
    assert(unblockable.proof_pieces() == HAND_ZERO);
    Record no_mate(HAND_ZERO, pawn);
    no_mate.proof_disproof = ProofDisproof::no_checkmate();
    set_no_checkmate_attack(no_mate, BLACK);
    assert(no_mate.disproof_pieces() == pawn);
}
