#include "mate/gps_dfpn/osl_check_phase.h"
#include <cassert>

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

int main() {
    struct Case { PieceType piece; OslCheckPhase phase; };
    const Case cases[] = {
        {PAWN, OslCheckPhase::Up}, {LANCE, OslCheckPhase::Up},
        {KNIGHT, OslCheckPhase::Knight}, {GOLD, OslCheckPhase::DropGold},
        {SILVER, OslCheckPhase::DropSilver}, {BISHOP, OslCheckPhase::DropBishop},
        {ROOK, OslCheckPhase::DropRook},
    };
    for (Color color : {BLACK, WHITE})
        for (const auto& c : cases)
            assert(osl_check_drop_phase(make_move_drop(c.piece, SQ_55, color)) == c.phase);
    assert(!osl_check_drop_phase(make_move(SQ_55, SQ_54, BLACK, PAWN)));
    assert(!osl_check_drop_phase(Move::none()) && !osl_check_drop_phase(Move::null()));
}
