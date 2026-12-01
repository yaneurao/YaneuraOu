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

    Record aggregate;
    Record mate(HAND_ZERO, HAND_ZERO);
    mate.proof_disproof = ProofDisproof::checkmate();
    mate.set_proof_pieces(pawn);
    assert(add_checkmate_child_in_defense(aggregate, mate, 63));
    assert(aggregate.solved.count() == 1 && aggregate.solved.test(63));
    assert(aggregate.pieces_candidate == pawn && aggregate.min_pdp == ProofDisproof::CHECK_MATE_DISPROOF);
    assert(add_checkmate_child_in_defense(aggregate, mate, 64));
    assert(add_checkmate_child_in_defense(aggregate, mate, MAX_MOVES - 1));
    assert(!add_checkmate_child_in_defense(aggregate, mate, MAX_MOVES));
    assert(aggregate.solved.count() == 3 && aggregate.solved.test(63) && aggregate.solved.test(64)
           && aggregate.solved.test(MAX_MOVES - 1) && aggregate.pieces_candidate == pawn);
    Record fail(HAND_ZERO, HAND_ZERO);
    fail.proof_disproof = ProofDisproof::no_checkmate();
    fail.set_disproof_pieces(gold);
    assert(add_no_checkmate_child_in_attack(aggregate, fail, 2));
    assert(aggregate.pieces_candidate == Hand(pawn + gold));
    assert(aggregate.min_pdp == ProofDisproof::CHECK_MATE_DISPROOF);
    Record loop;
    loop.proof_disproof = ProofDisproof::loop_detection();
    assert(!add_no_checkmate_child_in_attack(aggregate, loop, 3));
    const Hand before_foul = aggregate.pieces_candidate;
    assert(add_pawn_foul_child_in_attack(aggregate, ProofDisproof::no_escape(), pawn_drop, 4));
    assert(aggregate.pieces_candidate == before_foul && aggregate.min_pdp == ProofDisproof::PAWN_CHECK_MATE_PROOF);
    assert(!add_pawn_foul_child_in_attack(aggregate, ProofDisproof::no_escape(), gold_drop, 5));
    assert(!add_pawn_foul_child_in_attack(aggregate, ProofDisproof::no_escape(), pawn_drop, MAX_MOVES));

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
