#include "mate/gps_dfpn/path_table.h"
#include <cassert>
#include <vector>

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

int main() {
    PathTable table(BLACK);
    LoopToDominance loop;
    Hand one = HAND_ZERO;
    add_hand(one, GOLD);
    Hand two = one;
    add_hand(two, GOLD);
    const HASH_KEY board1(20), board2(21);
    auto& root = table.allocate(board1, one, 3, loop);
    assert(table.size() == 1 && table.probe(board1, one) == &root);
    assert(!table.probe(board1, HAND_ZERO) && !table.probe(board2, one));
    assert(table.attack() == BLACK && !table.may_repeat(board1, one));
    struct Child { struct { const PathRecord* path; } state; };
    std::vector<Child> children{{{&root}}};
    const auto before_collection = table.generation();
    invalidate_collected_paths(children, before_collection, table);
    assert(children[0].state.path == &root);
    {
        VisitLock lock(root);
        assert(table.may_repeat(board1, one) && table.may_repeat(board1, HAND_ZERO));
        assert(!table.may_repeat(board1, two) && !table.may_repeat(board2, one));
        table.allocate(board1, HAND_ZERO, 4, loop);
        assert(loop == LoopToDominance::BadAttackLoop);
        table.allocate(board2, HAND_ZERO, 4, loop);
        assert(loop == LoopToDominance::None);
        table.reserve(2000); // 再配置後も訪問中の参照は有効。
        assert(table.probe(board1, one) == &root);
        assert(table.size() == 3 && table.collect() == 2);
        assert(table.size() == 1 && table.gc_threshold() == 25 && root.visiting);
        assert(table.generation() != before_collection);
        invalidate_collected_paths(children, before_collection, table);
        assert(!children[0].state.path);
        children[0].state.path = &root;
        const auto after_collection = table.generation();
        assert(table.collect() == 0 && table.generation() == after_collection);
        invalidate_collected_paths(children, after_collection, table);
        assert(children[0].state.path == &root);
    }
    assert(!table.may_repeat(board1, one));
    assert(table.add_twin(root, PathEncoding(BLACK)));
    assert(table.may_repeat(board1, one) && !table.may_repeat(board1, two));
    PathTable whiteTable(WHITE);
    auto& whiteRoot = whiteTable.allocate(board1, one, 3, loop);
    {
        VisitLock lock(whiteRoot);
        assert(whiteTable.attack() == WHITE && whiteTable.may_repeat(board1, one));
        assert(whiteTable.may_repeat(board1, two) && !whiteTable.may_repeat(board1, HAND_ZERO));
    }
#if HASH_KEY_BITS > 64
    HASH_KEY high1, high2;
#if HASH_KEY_BITS <= 128
    high1.set(123, 1); high2.set(123, 2);
#else
    high1.set(123, 1, 0, 0); high2.set(123, 2, 0, 0);
#endif
    auto& a = table.allocate(high1, one, 1, loop);
    auto& b = table.allocate(high2, one, 2, loop);
    assert(&a != &b && table.probe(high1, one) == &a && table.probe(high2, one) == &b);
#endif
    const auto before_clear = table.generation();
    table.clear();
    assert(table.generation() != before_clear);
    assert(table.size() == 0 && table.gc_threshold() == 10 && !table.probe(board1, one));
    table.allocate(board1, one, 1, loop);
    assert(table.size() == 1 && table.collect() == 1 && table.size() == 0);

    BoundedArena tooSmall(1);
    PathTable exhausted(BLACK, nullptr, &tooSmall);
    assert(!exhausted.try_allocate(board1, one, 1, loop));
    assert(exhausted.size() == 0 && !exhausted.probe(board1, one));
    BoundedArena recordArena(1024);
    PathTable bounded(BLACK, nullptr, &recordArena);
    std::size_t count = 0;
    for (std::size_t i = 0; i < 100; ++i)
    {
        if (!bounded.try_allocate(HASH_KEY(100 + i), one, 1, loop))
            break;
        ++count;
    }
    assert(count > 0 && count < 100 && bounded.size() == count);
    assert(bounded.collect() == count && bounded.size() == 0);
    auto* kept = bounded.try_allocate(board1, one, 1, loop);
    auto* discarded = bounded.try_allocate(board2, one, 1, loop);
    assert(kept && discarded && bounded.add_twin(*kept, PathEncoding(BLACK)));
    const auto boundedGeneration = bounded.generation();
    {
        VisitLock lock(*kept);
        assert(bounded.collect() == 1);
        assert(bounded.probe(board1, one) == kept && !bounded.probe(board2, one));
        assert(kept->visiting && bounded.twin_count() == 1 && bounded.generation() != boundedGeneration);
    }
    bounded.clear();
    assert(bounded.size() == 0);
#if HASH_KEY_BITS > 64
    auto* boundedHigh1 = bounded.try_allocate(high1, one, 1, loop);
    assert(boundedHigh1 && bounded.probe(high1, one) == boundedHigh1 && !bounded.probe(high2, one));
    auto* boundedHigh2 = bounded.try_allocate(high2, one, 2, loop);
    assert(boundedHigh2 && boundedHigh1 != boundedHigh2 && bounded.probe(high2, one) == boundedHigh2);
#endif
}
