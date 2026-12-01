#include "mate/gps_dfpn/threshold.h"
#include <cassert>

using namespace YaneuraOu::Mate::GpsDfpn;

int main() {
    assert(slow_increase(0) == 1 && slow_increase(1) == 1);
    assert(slow_increase(2) == 2 && slow_increase(3) == 2 && slow_increase(4) == 3);
    assert(slow_increase(0xffffffffu) == 32);
    assert(restrict_sum(128, 1, RootProofThreshold) == 128);
    assert(restrict_sum(129, 1, RootProofThreshold) == 129);
    assert(restrict_sum(132, 1, RootProofThreshold) == 131);
    assert(restrict_sum(1000, 0, RootProofThreshold) == 1000);
    assert(restrict_sum(RootProofThreshold, 1, RootProofThreshold) == RootProofThreshold);
    const ProofDisproof parent(100, 200);
    auto a = attack_child_threshold(parent, 12, 2, 3, 50, 20);
    assert(a && a->proof() == 11 && a->disproof() == 170);
    auto d = defense_child_threshold(parent, 12, 2, 50, 20);
    assert(d && d->proof() == 70 && d->disproof() == 14);
    // 和の圧縮後は選択した子の値より合計が小さい場合もある。
    a = attack_child_threshold(parent, 120, 2, 0, 10, 30);
    assert(a && a->proof() == 100 && a->disproof() == 220);
    d = defense_child_threshold(parent, 300, 1, 10, 30);
    assert(d && d->proof() == 120 && d->disproof() == 200);
    assert(!attack_child_threshold(parent, 10, 1, 11, 20, 1));
    assert(!attack_child_threshold(parent, 10, 1, 0, 200, 1));
    assert(!defense_child_threshold(parent, 10, 1, 100, 1));
    assert(!attack_child_threshold(ProofDisproof::checkmate(), 10, 1, 0, 0, 1));
    assert(!defense_child_threshold(ProofDisproof::no_checkmate(), 10, 1, 0, 1));
    assert(!attack_child_threshold(parent, 10, 1, 0, 1, ProofDisproof::DISPROOF_LIMIT));
    assert(!defense_child_threshold(parent, 10, 1, 1, ProofDisproof::PROOF_LIMIT));
}
