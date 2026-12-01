#include "mate/gps_dfpn/child_selection.h"
#include "mate/gps_dfpn/grouped_contribution.h"
#include "mate/gps_dfpn/proof_disproof.h"
#include <cassert>

using namespace YaneuraOu::Mate::GpsDfpn;

int main() {
    LongCheckContributions long_checks;
    assert(long_checks.adjustment() == 0);
    ChildSelection attack(ProofDisproof::PROOF_MAX);
    attack.add(0, 3, 7, 7); // 通常の子
    attack.add(1, 4, long_checks.add(LongCheckGroup::Rook, 10), 10);
    attack.add(2, 5, long_checks.add(LongCheckGroup::Rook, 4), 4);
    attack.add(3, 6, long_checks.add(LongCheckGroup::Bishop, 6), 6);
    attack.add(4, 7, long_checks.add(LongCheckGroup::Other, 1), 1);
    assert(attack.sum() == 11 && long_checks.adjustment() == 14);
    assert(attack.sum() + long_checks.adjustment() == 25); // 7 + 10 + 1 + 6 + 1
    assert(attack.selected() && *attack.selected() == 0);

    SacrificeBlockContributions blocks;
    assert(blocks.adjustment() == 0);
    ChildSelection defense(ProofDisproof::DISPROOF_MAX);
    defense.add(0, 5, 3, 3);
    defense.add(1, 4, blocks.add(20), 20);
    defense.add(2, 2, blocks.add(8), 8);
    assert(defense.sum() == 3 && blocks.adjustment() == 20);
    assert(defense.sum() + blocks.adjustment() == 23);
    assert(defense.selected() && *defense.selected() == 2);
}
