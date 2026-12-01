#include "mate/gps_dfpn/child_selection.h"
#include "mate/gps_dfpn/proof_disproof.h"
#include <cassert>

using namespace YaneuraOu::Mate::GpsDfpn;

int main() {
    ChildSelection empty(ProofDisproof::PROOF_MAX);
    assert(!empty.selected() && empty.sum() == 0);
    assert(empty.minimum() == ProofDisproof::PROOF_MAX && empty.second() == ProofDisproof::PROOF_MAX);

    // 攻方: 最小証明数を選び、同値なら小さい反証数を選ぶ。
    ChildSelection attack(ProofDisproof::PROOF_MAX);
    attack.add(0, 8, 6, 6);
    attack.add(1, 4, 9, 9);
    attack.add(2, 4, 3, 3);
    attack.add(3, 7, 4, 4);
    assert(attack.selected() && *attack.selected() == 2);
    assert(attack.minimum() == 4 && attack.second() == 4 && attack.sum() == 22);

    // 補正した値で比較し、選択中の子は補正前の値を比較対象とする。
    ChildSelection adjusted(ProofDisproof::PROOF_MAX);
    adjusted.add(0, 5, 1, 100);
    adjusted.add(1, 5, 2, 50);
    assert(adjusted.selected() && *adjusted.selected() == 1);
    adjusted.add(2, 5, 0, 1); // 0は同値選択に使わない。
    assert(*adjusted.selected() == 1 && adjusted.sum() == 3);

    // seedは解決済みの子から来る上限。これを下回る子だけを選ぶ。
    ChildSelection solved(3);
    solved.add(0, 7, 4, 4);
    solved.add(1, 5, 2, 2);
    assert(!solved.selected() && solved.minimum() == 3 && solved.second() == 3);
    solved.add(3, 2, 5, 5);
    assert(solved.selected() && *solved.selected() == 3 && solved.second() == 3);

    // 受方は反証数をprimary、証明数をcontributionとして同じ処理を使う。
    ChildSelection defense(ProofDisproof::DISPROOF_MAX);
    defense.add(0, 5, 9, 9);
    defense.add(1, 2, 8, 8);
    defense.add(2, 3, 1, 1);
    assert(defense.selected() && *defense.selected() == 1);
    assert(defense.minimum() == 2 && defense.second() == 3 && defense.sum() == 18);
}
