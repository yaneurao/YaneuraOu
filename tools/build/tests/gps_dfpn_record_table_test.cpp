#include "mate/gps_dfpn/record_table.h"
#include <cassert>
#include <vector>

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

int main() {
    RecordTable table(BLACK);
    const HASH_KEY board1(20), board2(21);
    Hand one = HAND_ZERO;
    add_hand(one, GOLD);
    Hand two = one;
    add_hand(two, GOLD);
    auto empty = table.probe(board1, one, one);
    assert(empty.node_count == 0 && empty.proof_disproof == ProofDisproof::unknown());
    Record loop(one, one);
    loop.proof_disproof = ProofDisproof::loop_detection();
    assert(!table.store(board1, loop) && table.size() == 0);
    Record proof(one, one);
    proof.proof_disproof = ProofDisproof::checkmate();
    proof.set_proof_pieces(one);
    proof.node_count = 12;
    assert(table.store(board1, proof) && table.size() == 1);
    assert(table.probe(board1, two, HAND_ZERO).proof_disproof.is_checkmate_success());
    // 優越した詰みを取得できても、異なる手駒の記録は存在しない。
    assert(table.contains(board1, one) && !table.contains(board1, two));
    assert(!table.contains(board2, one));
    assert(!table.probe(board2, two, HAND_ZERO).proof_disproof.is_final());
    const auto oracle = table.find_proof_oracle(board1, two, HAND_ZERO, Move::none());
    assert(oracle.proof_disproof.is_checkmate_success() && oracle.proof_pieces() == one);
    assert(!table.find_proof_oracle(board2, two, HAND_ZERO, Move::none()).proof_disproof.is_final());
    Record unknown(two, HAND_ZERO);
    unknown.node_count = 20;
    assert(table.store(board1, unknown) && table.size() == 2);
    assert(table.contains(board1, two));
    assert(table.estimate_node_count(board1, two) == 20);
    assert(table.estimate_node_count(board1, HAND_ZERO) == 0);
    assert(table.estimate_node_count(board1, HAND_ZERO, true) == 20);
    unknown.node_count = 3;
    assert(table.store(board1, unknown) && table.size() == 2);
    unknown.working_threads = 1;
    assert(table.store(board2, unknown) && table.size() == 3);
    assert(table.collect(10) == 1 && table.size() == 2);
    assert(table.probe(board1, one, one).proof_disproof.is_final());
    assert(table.probe(board2, two, HAND_ZERO).working_threads == 1);
#if HASH_KEY_BITS > 64
    HASH_KEY high1, high2;
#if HASH_KEY_BITS <= 128
    high1.set(123, 1); high2.set(123, 2);
#else
    high1.set(123, 1, 0, 0); high2.set(123, 2, 0, 0);
#endif
    assert(table.store(high1, proof));
    assert(table.probe(high1, one, one).proof_disproof.is_final());
    assert(!table.probe(high2, one, one).proof_disproof.is_final());
#endif
    table.clear();
    assert(table.size() == 0 && table.probe(board1, one, one).node_count == 0);

    BoundedArena tooSmall(1);
    RecordTable exhausted(BLACK, &tooSmall);
    assert(!exhausted.store(board1, proof));
    assert(exhausted.size() == 0 && !exhausted.contains(board1, one));
    BoundedArena recordArena(1024);
    RecordTable bounded(BLACK, &recordArena);
    Record pending(one, one);
    std::size_t count = 0;
    for (std::size_t i = 0; i < 100; ++i)
    {
        if (!bounded.store(HASH_KEY(100 + i), pending))
            break;
        ++count;
    }
    assert(count > 0 && count < 100 && bounded.size() == count);
    pending.node_count = 2;
    assert(bounded.store(HASH_KEY(100), pending) && bounded.size() == count);
    assert(bounded.estimate_node_count(HASH_KEY(100), one) == 2);
    assert(bounded.collect(10) == count && bounded.size() == 0);
    assert(bounded.store(board1, pending));
    bounded.clear();
    assert(bounded.size() == 0);
    BoundedArena maskArena(4096);
    RecordTable maskTable(BLACK, &maskArena);
    Record masks(one, one);
    masks.proof_disproof = ProofDisproof(4, 5);
    masks.node_count = 27;
    masks.working_threads = 1;
    masks.last_move = make_move_drop(GOLD, SQ_55, BLACK);
    masks.best_move = make_move_drop(GOLD, SQ_54, BLACK);
    masks.need_full_width = 2;
    masks.false_branch = masks.dag_terminal = true;
    masks.solved.set(2);
    assert(maskTable.store(board1, masks));
    std::vector<void*> blockers;
    while (void* ptr = maskArena.allocate(1))
        blockers.push_back(ptr);
    masks.solved.set(64);
    masks.dag_moves.set(MAX_MOVES - 1);
    assert(!maskTable.store(board1, masks));
    const auto unchanged = maskTable.probe(board1, one, one);
    assert(!unchanged.solved.test(64) && unchanged.solved.test(2) && unchanged.node_count == 27);
    for (void* ptr : blockers)
        maskArena.release(ptr);
    assert(maskTable.store(board1, masks));
    const auto restored = maskTable.probe(board1, one, one);
    assert(restored.solved.test(2) && restored.solved.test(64) && restored.dag_moves.test(MAX_MOVES - 1)
           && restored.node_count == 27 && restored.working_threads == 1
           && restored.last_move == masks.last_move && restored.best_move == masks.best_move
           && restored.need_full_width == 2 && restored.false_branch && restored.dag_terminal);
    masks.solved = 1;
    masks.dag_moves = 0;
    assert(maskTable.store(board1, masks));
    const auto cleared = maskTable.probe(board1, one, one);
    assert(cleared.solved == 1 && cleared.dag_moves == 0);
    maskTable.clear();
    assert(maskTable.size() == 0);
    for (bool useArena : {false, true})
    {
        BoundedArena predecessorArena(4096);
        RecordTable predecessorTable(BLACK, useArena ? &predecessorArena : nullptr);
        Record current(one, one);
        current.proof_disproof = ProofDisproof(2, 3);
        current.node_count = 77;
        current.solved.set(65);
        current.dag_moves.set(66);
        assert(predecessorTable.store(board1, current));
        const Move last = make_move(SQ_55, SQ_54, B_ROOK);
        assert(predecessorTable.update_predecessor(board1, one, last, W_PAWN, true));
        const auto updated = predecessorTable.probe(board1, one, one);
        assert(updated.proof_disproof == ProofDisproof(2, 3) && updated.node_count == 77
               && updated.solved.test(65) && updated.dag_moves.test(66) && updated.dag_terminal
               && updated.last_move == last && updated.last_captured == W_PAWN);
        assert(!predecessorTable.update_predecessor(board2, one, last, NO_PIECE, false));
        current.proof_disproof = ProofDisproof::checkmate();
        current.set_proof_pieces(HAND_ZERO);
        assert(predecessorTable.store(board1, current));
        assert(!predecessorTable.update_predecessor(board1, one, last, W_PAWN, true));
        assert(predecessorTable.probe(board1, one, one).proof_disproof == ProofDisproof::checkmate());
    }
#if HASH_KEY_BITS > 64
    assert(bounded.store(high1, proof));
    assert(bounded.probe(high1, one, one).proof_disproof.is_final());
    assert(!bounded.contains(high2, one));
    assert(bounded.store(high2, pending));
    assert(bounded.contains(high2, one) && bounded.size() == 2);
#endif
}
