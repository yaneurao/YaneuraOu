#include "mate/gps_dfpn/predecessor.h"
#include <cassert>

namespace YaneuraOu::Zobrist {
HASH_KEY side;
HASH_KEY psq[PIECE_NB][SQ_NB_PLUS1];
}

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

int main() {
    SET_HASH(Zobrist::side, 1, 0, 0, 0);
    SET_HASH(Zobrist::psq[B_ROOK][SQ_55], 4, 11, 19, 23);
    SET_HASH(Zobrist::psq[B_DRAGON][SQ_54], 8, 13, 29, 31);
    SET_HASH(Zobrist::psq[W_PRO_PAWN][SQ_54], 16, 17, 37, 41);
    SET_HASH(Zobrist::psq[W_GOLD][SQ_45], 32, 43, 47, 53);
    HASH_KEY original;
    SET_HASH(original, 64, 59, 61, 67);

    const Move promotedCapture = make_move_promote(SQ_55, SQ_54, B_ROOK);
    Record capture;
    capture.set_last_move(promotedCapture, W_PRO_PAWN);
    Hand black = HAND_ZERO;
    add_hand(black, PAWN);
    const auto afterCapture = original ^ Zobrist::side ^ Zobrist::psq[B_ROOK][SQ_55]
                            ^ Zobrist::psq[B_DRAGON][SQ_54] ^ Zobrist::psq[W_PRO_PAWN][SQ_54];
    const auto previousCapture = predecessor_key(afterCapture, {black, HAND_ZERO}, WHITE, capture);
    assert(previousCapture && previousCapture->board == original && previousCapture->turn == BLACK);
    assert(previousCapture->stands[BLACK] == HAND_ZERO && previousCapture->stands[WHITE] == HAND_ZERO);

    Record drop;
    drop.set_last_move(make_move_drop(GOLD, SQ_45, WHITE), NO_PIECE);
    const auto afterDrop = original ^ Zobrist::side ^ Zobrist::psq[W_GOLD][SQ_45];
    const auto previousDrop = predecessor_key(afterDrop, {HAND_ZERO, HAND_ZERO}, BLACK, drop);
    assert(previousDrop && previousDrop->board == original && previousDrop->turn == WHITE);
    assert(hand_count(previousDrop->stands[WHITE], GOLD) == 1);
    capture.last_captured = PIECE_NB;
    assert(!predecessor_key(afterCapture, {black, HAND_ZERO}, WHITE, capture));
}
