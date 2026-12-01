// Thread-safe sampled search path for the experimental GPS df-pn solver.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PV_PROGRESS_H_INCLUDED
#define GPS_DFPN_PV_PROGRESS_H_INCLUDED

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <vector>

#include "../../types.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 探索中の経路の標本。詰みの証明や最善手を表すものではない。
class PvProgress {
   public:
    explicit PvProgress(std::uint64_t interval = 1024) : interval_(std::max<std::uint64_t>(1, interval)) {}
    std::uint64_t interval() const { return interval_; }
    void publish(const std::vector<Move>& path) {
        std::lock_guard<std::mutex> lock(mutex_);
        path_ = path;
    }
    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        path_.clear();
    }
    std::vector<Move> snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return path_;
    }
   private:
    const std::uint64_t interval_;
    mutable std::mutex mutex_;
    std::vector<Move> path_;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_PV_PROGRESS_H_INCLUDED
