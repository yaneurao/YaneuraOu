#include "mate/gps_dfpn/record_list.h"

#include <cassert>
#include <limits>

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

int main() {
    Hand one = HAND_ZERO;
    add_hand(one, GOLD);
    Hand two = one;
    add_hand(two, GOLD);

    RecordList widthList;
    Record fullWidth(one, one);
    fullWidth.need_full_width = 2;
    fullWidth.solved.set(64);
    fullWidth.dag_moves.set(MAX_MOVES - 1);
    assert(widthList.store(fullWidth));
    const auto restoredWidth = widthList.probe(BLACK, one, one);
    assert(restoredWidth.need_full_width == 2 && restoredWidth.solved.test(64)
           && restoredWidth.dag_moves.test(MAX_MOVES - 1));

    RecordList empty;
    auto unknown = empty.probe(BLACK, one, one);
    assert(unknown.proof_disproof == ProofDisproof::unknown() && unknown.node_count == 0);
    Record pathLoop(one, one);
    pathLoop.proof_disproof = ProofDisproof::loop_detection();
    assert(!empty.store(pathLoop));
    assert(empty.probe(BLACK, one, one).proof_disproof == ProofDisproof::unknown());

    // 攻方の必要駒を満たす別の手駒構成でも、詰みの証明を使える。
    Record proof(two, HAND_ZERO);
    proof.proof_disproof = ProofDisproof::checkmate();
    proof.set_proof_pieces(one);
    proof.node_count = 123;
    proof.solved = 3;
    RecordList proofList;
    assert(proofList.store(proof));
    auto exact = proofList.probe(BLACK, two, HAND_ZERO);
    assert(exact.proof_disproof == proof.proof_disproof && exact.node_count == 123);
    auto dominated = proofList.probe(BLACK, one, one);
    assert(dominated.proof_disproof == proof.proof_disproof && dominated.proof_pieces() == one);
    assert(dominated.stands[BLACK] == one && dominated.stands[WHITE] == one);
    assert(dominated.node_count == 1 && dominated.solved == 0);
    assert(!proofList.probe(BLACK, HAND_ZERO, two).proof_disproof.is_final());

    // 証明オラクルは同じ盤面の候補のうち、直前手が一致するものを優先する。
    const Move lastA = make_move_drop(GOLD, SQ_55, BLACK);
    const Move lastB = make_move_drop(GOLD, SQ_54, BLACK);
    Record oracleA(two, HAND_ZERO);
    oracleA.proof_disproof = ProofDisproof::checkmate();
    oracleA.set_proof_pieces(one);
    oracleA.last_move = lastA;
    oracleA.best_move = lastA;
    oracleA.node_count = 5;
    Record oracleB(one, one);
    oracleB.proof_disproof = ProofDisproof::checkmate();
    oracleB.set_proof_pieces(one);
    oracleB.last_move = lastB;
    oracleB.best_move = lastB;
    oracleB.node_count = 10;
    RecordList oracles;
    assert(oracles.store(oracleA) && oracles.store(oracleB));
    const auto matchingOracle = oracles.find_proof_oracle(BLACK, one, one, lastA);
    assert(matchingOracle.proof_disproof.is_checkmate_success() && matchingOracle.best_move == lastA);
    assert(matchingOracle.stands[BLACK] == one && matchingOracle.stands[WHITE] == one);
    assert(matchingOracle.last_move == Move::none() && matchingOracle.node_count == 1);
    assert(oracles.estimate_node_count(two, false) == 6 && oracles.estimate_node_count(one, false) == 11);
    const auto fallbackOracle = oracles.find_proof_oracle(BLACK, one, one, Move::none());
    assert(fallbackOracle.best_move == lastA);
    assert(oracles.estimate_node_count(two, false) == 7 && oracles.estimate_node_count(one, false) == 12);
    const auto noOracle = oracles.find_proof_oracle(BLACK, HAND_ZERO, two, lastA);
    assert(!noOracle.proof_disproof.is_final() && noOracle.stands[WHITE] == two);
    assert(oracles.estimate_node_count(two, false) == 7 && oracles.estimate_node_count(one, false) == 12);
    oracleA.node_count = std::numeric_limits<std::uint32_t>::max();
    assert(oracles.store(oracleA));
    assert(oracles.find_proof_oracle(BLACK, one, one, lastA).best_move == lastA);
    assert(oracles.estimate_node_count(two, false) == std::numeric_limits<std::uint32_t>::max());

    // 受方の必要駒を満たすなら不詰の証明を使える。
    Record disproof(one, one);
    disproof.proof_disproof = ProofDisproof::no_checkmate();
    disproof.set_disproof_pieces(one);
    RecordList disproofList;
    disproofList.store(disproof);
    auto noMate = disproofList.probe(BLACK, HAND_ZERO, two);
    assert(noMate.proof_disproof.is_checkmate_fail() && noMate.disproof_pieces() == one);
    assert(!disproofList.probe(BLACK, two, HAND_ZERO).proof_disproof.is_final());

    // 後手が攻方の場合も、攻方・受方の手駒を取り違えない。
    Record whiteProof(HAND_ZERO, two);
    whiteProof.proof_disproof = ProofDisproof::checkmate();
    whiteProof.set_proof_pieces(one);
    RecordList whiteList;
    whiteList.store(whiteProof);
    assert(whiteList.probe(WHITE, one, one).proof_disproof.is_checkmate_success());
    assert(!whiteList.probe(WHITE, two, HAND_ZERO).proof_disproof.is_final());
    assert(whiteList.find_proof_oracle(WHITE, one, one, Move::none()).proof_disproof.is_checkmate_success());
    assert(!whiteList.find_proof_oracle(WHITE, two, HAND_ZERO, Move::none()).proof_disproof.is_final());

    // 未解決の優越情報は元実装の上限35、110で初期化する。
    Record harder(two, HAND_ZERO);
    harder.proof_disproof = ProofDisproof(70, 5);
    RecordList hints;
    hints.store(harder);
    auto proofHint = hints.probe(BLACK, one, one);
    assert(proofHint.proof_disproof == ProofDisproof(35, 1));
    assert(proofHint.node_count == 1);
    Record easier(HAND_ZERO, two);
    easier.proof_disproof = ProofDisproof(5, 150);
    hints.store(easier);
    auto bothHints = hints.probe(BLACK, one, one);
    assert(bothHints.proof_disproof == ProofDisproof(35, 110));

    // 同じ手駒の再保存は新たな記録を追加せず、その値を使う。
    harder.proof_disproof = ProofDisproof(8, 9);
    harder.node_count = 42;
    hints.store(harder);
    auto replaced = hints.probe(BLACK, two, HAND_ZERO);
    assert(replaced.proof_disproof == ProofDisproof(8, 9) && replaced.node_count == 42);
}
