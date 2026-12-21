// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::attack and defense.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_GROUPED_CONTRIBUTION_H_INCLUDED
#define GPS_DFPN_GROUPED_CONTRIBUTION_H_INCLUDED

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>

namespace YaneuraOu::Mate::GpsDfpn {

// 長い王手の反証数は飛・角・その他の3組に分け、各組で最大値を1回だけ
// 加える。個々の子は探索順の判定と合計に1を寄与する（OSL LongDropCount）。
// 判定対象が長い王手に該当するかは、局面・指し手を見て呼び出し側が判断する。
enum class LongCheckGroup { Rook, Bishop, Other };

class LongCheckContributions {
   public:
    std::uint32_t add(LongCheckGroup group, std::uint32_t disproof) {
        assert(disproof > 0);
        auto& maximum = maxima_[static_cast<std::size_t>(group)];
        maximum = std::max(maximum, disproof);
        return 1;
    }

    // 選択処理が返す各子の合計に加える補正。
    std::uint64_t adjustment() const {
        return std::uint64_t(maxima_[0]) + maxima_[1] + maxima_[2] - maxima_.size();
    }

   private:
    // 反証数は必ず1以上。空の組も最大値を1としておけば、各組から
    // LongDropCount (1) を一律に引いても空の組の寄与は0になる。
    std::array<std::uint32_t, 3> maxima_{1, 1, 1};
};

// 利きのない升への合駒について、証明数を最大値1回分として加える。
// 各子の寄与は0（OSL SacrificeBlockCount）。
class SacrificeBlockContributions {
   public:
    std::uint32_t add(std::uint32_t proof) {
        assert(proof > 0);
        maximum_ = std::max(maximum_, proof);
        return 0;
    }
    std::uint32_t adjustment() const { return maximum_; }

   private:
    std::uint32_t maximum_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_GROUPED_CONTRIBUTION_H_INCLUDED
