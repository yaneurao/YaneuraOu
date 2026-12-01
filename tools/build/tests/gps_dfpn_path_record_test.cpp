#include "mate/gps_dfpn/path_record.h"
#include <cassert>

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

int main() {
    Hand one = HAND_ZERO;
    add_hand(one, GOLD);
    Hand two = one;
    add_hand(two, GOLD);
    PathEncoding path(BLACK), other(WHITE);
    PathList list;
    LoopToDominance loop;
    auto& first = list.allocate(BLACK, one, 5, loop);
    assert(loop == LoopToDominance::None && first.distance == 5 && list.size() == 1);
    assert(!first.is_loop(path, false));
    assert(first.twins.push_front(path));
    assert(first.is_loop(path, false) && !first.is_loop(other, false));
    assert(!first.is_loop(path, true));
    {
        VisitLock lock(first);
        assert(first.is_loop(other, false) && !first.is_loop(other, true));
        auto& same = list.allocate(BLACK, one, 8, loop);
        assert(&same == &first && same.distance == 5);
        list.allocate(BLACK, HAND_ZERO, 7, loop);
        assert(loop == LoopToDominance::BadAttackLoop);
        list.allocate(WHITE, two, 7, loop);
        assert(loop == LoopToDominance::BadAttackLoop);
        list.allocate(BLACK, two, 7, loop);
        assert(loop == LoopToDominance::None);
        assert(list.collect(10) == 2);
        assert(first.visiting && list.probe(one) == &first);
    }
    assert(!first.visiting);
    assert(&list.allocate(BLACK, one, 3, loop) == &first && first.distance == 3);
    first.node_count = 1;
    assert(list.collect(10) == 0); // twins and node_count > threshold - 10
    first.node_count = 0;
    assert(list.collect(10) == 1 && list.size() == 0 && !list.probe(one));

    // 直前の手駒と現在の手駒の優越方向を攻方ごとに確認する。
    // 金のみと銀のみは互いに優劣をつけられない。
    Hand gold = HAND_ZERO, silver = HAND_ZERO, both = HAND_ZERO;
    add_hand(gold, GOLD);
    add_hand(silver, SILVER);
    add_hand(both, GOLD);
    add_hand(both, SILVER);
    const Hand hands[] = {HAND_ZERO, gold, silver, both};
    const bool black_bad[4][4] = {
        {false, false, false, false},
        {true,  false, false, false},
        {true,  false, false, false},
        {true,  true,  true,  false},
    };
    for (Color attack : {BLACK, WHITE})
        for (int previous = 0; previous < 4; ++previous)
            for (int current = 0; current < 4; ++current)
            {
                PathList paths;
                auto& ancestor = paths.allocate(attack, hands[previous], 2, loop);
                assert(loop == LoopToDominance::None);
                {
                    VisitLock lock(ancestor);
                    const bool expected = attack == BLACK ? black_bad[previous][current]
                                                          : black_bad[current][previous];
                    assert(paths.may_repeat(attack, hands[current]) == (expected || previous == current));
                    auto& found = paths.allocate(attack, hands[current], 4, loop);
                    assert((loop == LoopToDominance::BadAttackLoop) == expected);
                    assert((&found == &ancestor) == (previous == current));
                }
            }
}
