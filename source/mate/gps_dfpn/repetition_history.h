// Experimental position-key repetition tracking for future precise proof reconstruction.
#ifndef GPS_DFPN_REPETITION_HISTORY_H_INCLUDED
#define GPS_DFPN_REPETITION_HISTORY_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <vector>

#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class HistoryStatus { Ready, Fourfold, HistoryLimit, PathLimit, InvalidHistory };

// 4回目の同一キーを検出するだけで、勝敗や手駒の優劣は判定しない。
// 復元探索への接続と、ハッシュ衝突・履歴切り詰めの扱いは未実装。
class RepetitionHistory {
   public:
    HistoryStatus start(const Position& root, std::size_t history_limit, std::size_t path_limit) {
        keys_.clear();
        initial_size_ = 0;
        path_limit_ = path_limit;
        const int history = root.rep_window();
        if (history < 0 || static_cast<std::size_t>(history) > history_limit)
            return HistoryStatus::HistoryLimit;
        for (int distance = history; distance >= 0; --distance)
        {
            HASH_KEY key;
            if (!root.mate_history_key(distance, key))
            {
                keys_.clear();
                return HistoryStatus::InvalidHistory;
            }
            if (std::count(keys_.begin(), keys_.end(), key) >= 3)
            {
                keys_.clear();
                return HistoryStatus::Fourfold;
            }
            keys_.push_back(key);
        }
        initial_size_ = keys_.size();
        return HistoryStatus::Ready;
    }

    // 現局面への着手後に呼ぶ。失敗時は保存せず、呼び出し側が着手を戻す。
    HistoryStatus enter(const Position& pos) {
        if (!initial_size_) return HistoryStatus::InvalidHistory;
        if (keys_.size() - initial_size_ >= path_limit_) return HistoryStatus::PathLimit;
        const auto key = pos.key();
        if (std::count(keys_.begin(), keys_.end(), key) >= 3) return HistoryStatus::Fourfold;
        keys_.push_back(key);
        return HistoryStatus::Ready;
    }

    bool leave() {
        if (keys_.size() <= initial_size_) return false;
        keys_.pop_back();
        return true;
    }

    std::size_t size() const { return keys_.size(); }

   private:
    std::vector<HASH_KEY> keys_;
    std::size_t initial_size_ = 0;
    std::size_t path_limit_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_REPETITION_HISTORY_H_INCLUDED
