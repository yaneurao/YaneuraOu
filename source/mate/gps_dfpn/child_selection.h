// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::attack and defense.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CHILD_SELECTION_H_INCLUDED
#define GPS_DFPN_CHILD_SELECTION_H_INCLUDED

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace YaneuraOu::Mate::GpsDfpn {

// OSLの攻方・受方に共通する最小値と次点の更新。
// 攻方は primary=証明数、contribution=反証数、受方はその逆を渡す。
// 循環、解決済みの子、成・不成、長い合駒、DAGなどの扱いは呼び出し側が行う。
// 同値時の比較は補正後の contribution と、選択中の子の補正前の値を使う。
class ChildSelection {
   public:
    explicit ChildSelection(std::uint32_t minimum_seed) :
        minimum_(minimum_seed), second_(minimum_seed) {}

    void add(std::size_t index, std::uint32_t primary, std::uint32_t contribution,
             std::uint32_t original_contribution) {
        const bool better_tie = primary == minimum_ && selected_.has_value() && contribution
                             && contribution < selected_original_contribution_;
        if (primary < minimum_ || better_tie)
        {
            second_ = minimum_;
            minimum_ = primary;
            selected_ = index;
            selected_original_contribution_ = original_contribution;
        }
        else if (primary < second_)
            second_ = primary;
        assert(sum_ <= std::numeric_limits<std::uint64_t>::max() - contribution);
        sum_ += contribution;
    }

    std::optional<std::size_t> selected() const { return selected_; }
    std::uint32_t minimum() const { return minimum_; }
    std::uint32_t second() const { return second_; }
    std::uint64_t sum() const { return sum_; }

   private:
    std::optional<std::size_t> selected_;
    std::uint32_t minimum_;
    std::uint32_t second_;
    std::uint32_t selected_original_contribution_ = 0;
    std::uint64_t sum_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_CHILD_SELECTION_H_INCLUDED
