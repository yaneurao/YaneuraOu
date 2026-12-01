#include "mate/gps_dfpn/child_mask.h"
#include <cassert>
#include <utility>

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

int main() {
    ChildMask flags;
    assert(flags == 0 && !flags.has_extended_words());
    flags.set(0);
    flags.set(63);
    assert(flags.test(0) && flags.test(63) && !flags.test(64));
    assert(flags.count() == 2 && !flags.has_extended_words());
    flags.set(64);
    flags.set(MAX_MOVES - 1);
    assert(flags.has_extended_words() && flags.test(64) && flags.test(MAX_MOVES - 1));
    assert(flags.count() == 4 && flags != 0);
    ChildMask copied = flags;
    copied.set(65);
    assert(copied.test(65) && !flags.test(65));
    ChildMask assigned;
    assigned = flags;
    flags.reset();
    assert(flags == 0 && !flags.has_extended_words() && assigned.test(64));
    assigned = 7;
    assert(assigned == 7 && !assigned.has_extended_words());
    assigned = std::move(copied);
    assert(assigned.test(65) && assigned.test(MAX_MOVES - 1));
    assigned = assigned;
    assert(assigned.test(65));
    assigned.reset();
    assert(assigned == 0 && !assigned.has_extended_words());
}
