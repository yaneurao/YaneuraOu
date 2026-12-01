#include "mate/gps_dfpn/node_visit.h"
#include <cassert>
#include <iterator>

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

int main() {
    PathTable table(BLACK);
    Hand gold = HAND_ZERO;
    add_hand(gold, GOLD);
    const HASH_KEY board(42);
    const PathEncoding path(BLACK), other(WHITE);
    Record record(gold, HAND_ZERO);
    record.proof_disproof = ProofDisproof(4, 5);
    {
        NodeVisit parent(table, board, gold, 4);
        assert(parent.status() == NodeVisitStatus::Ready && parent.path_record().visiting);
        {
            NodeVisit same(table, board, gold, 5);
            assert(same.status() == NodeVisitStatus::AlreadyVisiting);
            assert(!same.remember_loop(path, record));
        }
        assert(parent.path_record().visiting);
        {
            NodeVisit lesser(table, board, HAND_ZERO, 5);
            assert(lesser.status() == NodeVisitStatus::DominanceLoop);
            Record loop_record(HAND_ZERO, gold);
            assert(lesser.remember_loop(path, loop_record));
            assert(table.twin_count() == 1);
            assert(loop_record.proof_disproof == ProofDisproof::unknown());
            assert(lesser.path_record().is_loop(path, false));
        }
        assert(!table.probe(board, HAND_ZERO)->visiting);
        assert(parent.remember_loop(path, record));
        assert(table.twin_count() == 2);
        assert(record.proof_disproof == ProofDisproof::unknown());
        assert(parent.has_room_for_loop(path, 1, 2));
        assert(!parent.has_room_for_loop(other, 0, 2));
        assert(parent.has_room_for_loop(other, 0, 3));
        assert(!parent.has_room_for_loop(other, 1));
        assert(parent.has_room_for_loop(other, 0));
        assert(parent.has_room_for_loop(other, 2));
        assert(parent.remember_loop(path, record));
        assert(std::distance(parent.path_record().twins.begin(), parent.path_record().twins.end()) == 1);
        assert(!parent.has_room_for_loop(other, 1));
        record.proof_disproof = ProofDisproof::checkmate();
        assert(!parent.remember_loop(other, record));
        assert(record.proof_disproof == ProofDisproof::checkmate());
        parent.set_node_count(40);
        assert(parent.path_record().node_count == 40);
        table.collect(); // 訪問中の記録は保持され、他の循環手順は回収される。
        assert(table.twin_count() == 1);
        assert(parent.has_room_for_loop(other, 0, 2));
        assert(parent.path_record().visiting);
    }
    assert(!table.probe(board, gold)->visiting);
    assert(table.probe(board, gold)->is_loop(path, false));
    assert(!table.probe(board, gold)->is_loop(other, false));
    assert(!table.probe(board, gold)->is_loop(path, true));
    table.collect(); // 訪問終了後も探索量が多い記録は保持される。
    assert(table.probe(board, gold) && table.probe(board, gold)->node_count == 40);
    table.clear();
    assert(table.twin_count() == 0);
}
