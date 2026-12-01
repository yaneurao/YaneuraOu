#include "mate/gps_dfpn/record_table.h"
#include <cassert>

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
#if HASH_KEY_BITS > 64
    assert(bounded.store(high1, proof));
    assert(bounded.probe(high1, one, one).proof_disproof.is_final());
    assert(!bounded.contains(high2, one));
    assert(bounded.store(high2, pending));
    assert(bounded.contains(high2, one) && bounded.size() == 2);
#endif
}
