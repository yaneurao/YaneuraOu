#include "mate/gps_dfpn/move_order.h"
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
    std::vector<Move> empty;
    order_promotion_pairs(empty);
    assert(empty.empty());
}
