#include "mate/gps_dfpn/move_order.h"
#include <algorithm>
#include <cassert>
#include <vector>

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

int main() {
    const Move plain = make_move(SQ_54, SQ_53, BLACK, ROOK);
    const Move promote = make_move_promote(SQ_54, SQ_53, BLACK, ROOK);
    const Move other = make_move_drop(GOLD, SQ_52, BLACK);
    const Move alone = make_move(SQ_74, SQ_73, BLACK, PAWN);
    const Move plain2 = make_move(SQ_64, SQ_63, BLACK, BISHOP);
    const Move promote2 = make_move_promote(SQ_64, SQ_63, BLACK, BISHOP);
    std::vector<Move> moves{plain, other, promote, promote2, alone, plain2};
    order_promotion_pairs(moves);
    assert((moves == std::vector<Move>{promote, plain, other, promote2, plain2, alone}));
    order_promotion_pairs(moves);
    assert((moves == std::vector<Move>{promote, plain, other, promote2, plain2, alone}));
    // 旧実装と全720通りの入力順で一致し、既存手の相対順も維持する。
    const std::vector<Move> input{plain, other, promote, promote2, alone, plain2};
    std::vector<int> permutation{0, 1, 2, 3, 4, 5};
    do {
        std::vector<Move> before;
        for (int index : permutation)
            before.push_back(input[index]);
        std::vector<Move> expected;
        std::vector<bool> used(before.size(), false);
        for (std::size_t i = 0; i < before.size(); ++i)
        {
            if (used[i])
                continue;
            const Move move = before[i];
            std::size_t pair = before.size();
            if (!move.is_drop())
                for (std::size_t j = i + 1; j < before.size(); ++j)
                    if (!used[j] && !before[j].is_drop() && move.from_sq() == before[j].from_sq()
                        && move.to_sq() == before[j].to_sq() && move.is_promote() != before[j].is_promote())
                    {
                        pair = j;
                        break;
                    }
            if (pair == before.size())
                expected.push_back(move);
            else
            {
                expected.push_back(move.is_promote() ? move : before[pair]);
                expected.push_back(move.is_promote() ? before[pair] : move);
                used[pair] = true;
            }
        }
        order_promotion_pairs(before);
        assert(before == expected);
    } while (std::next_permutation(permutation.begin(), permutation.end()));
    std::vector<Move> empty;
    order_promotion_pairs(empty);
    assert(empty.empty());
}
