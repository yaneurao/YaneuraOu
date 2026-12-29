// Depth-local child buffers for the GPS df-pn search.
#ifndef GPS_DFPN_CHILD_BUFFERS_H_INCLUDED
#define GPS_DFPN_CHILD_BUFFERS_H_INCLUDED

#include <cassert>
#include <utility>

#include "attack_node.h"
#include "defense_node.h"
#include "move_success_history.h"

namespace YaneuraOu::Mate::GpsDfpn {

// OSL has one set of child arrays per depth, shared by attack and defense.
// Keep the separate overflow vectors needed by this implementation, while
// transferring the empty fixed arrays between the two views when possible.
class ChildBuffers {
   public:
    MoveSuccessHistory::Ratings ratings;
    AttackChildren& attack() {
        assert(attack_.empty());
        if (!attack_.fixed_ && defense_.empty())
            attack_.fixed_ = std::move(defense_.fixed_);
        return attack_;
    }
    DefenseChildren& defense() {
        assert(defense_.empty());
        if (!defense_.fixed_ && attack_.empty())
            defense_.fixed_ = std::move(attack_.fixed_);
        return defense_;
    }

   private:
    AttackChildren attack_;
    DefenseChildren defense_;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
