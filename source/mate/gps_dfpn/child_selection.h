// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::attack and defense.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CHILD_SELECTION_H_INCLUDED
#define GPS_DFPN_CHILD_SELECTION_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace YaneuraOu::Mate::GpsDfpn {

// rshogiのdf-pnを参考に、次点の値に比例して探索に余裕を持たせる。
// 主ワーカーは1/3、補助ワーカーは比率と同点時の順位をずらす。
// 既定構築した場合はOSL照合用に従来の平均値と同点処理を維持する。
struct ChildSearchPolicy {
    std::uint32_t worker = 0;
    std::uint32_t slack = 0;

    bool split_moves = false;
    int preferred = -1;
    const std::int8_t* scores = nullptr;
    const std::int8_t* costs = nullptr;
    const std::int8_t* bonuses = nullptr; // 同点時だけ使い、証明数・反証数には加えない。

    static ChildSearchPolicy native(unsigned id) {
        constexpr std::uint32_t unit = 1u << 16;
        constexpr std::uint32_t helpers[] = {
          unit / 4, 2 * unit / 5, unit / 5, 3 * unit / 10, 3 * unit / 8, 2 * unit / 7, 9 * unit / 20};
        return {id, id ? helpers[(id - 1) % 7] : unit / 3};
    }

    // 深い王手の連続では、補助ワーカーだけ次点との差に余裕を持たせる。
    // 浅い分岐と受方の探索は従来の閾値で切り替える。
    ChildSearchPolicy for_attack(int depth) const {
        const bool deep = worker && depth >= 128;
        return {worker, deep ? 2 * slack : slack, deep && slack != 0};
    }

    ChildSearchPolicy for_defense(int depth) const {
        return {worker, slack, worker && depth >= 128 && slack != 0};
    }

    // 最有力手を他のワーカーが担当中なら、4人に1人は浅い分岐でも
    // 僅差の未担当手を先に読む。相対履歴と探索閾値の深さ条件は維持する。
    bool consider_unclaimed_moves() const {
        return split_moves || (slack && worker % 4 == 1);
    }

    // OSL互換探索は担当人数を加算する。通常探索は閾値と同点順位で分散済み。
    // 人数まで足すと一時的な混雑が親の証明数・反証数として表に残り、
    // 長い一本道で有望な手を避けてしまう。担当ビット自体は再開通知とGCに必要。
    bool use_worker_cost() const { return slack == 0; }

    std::uint32_t margin(std::uint32_t second, std::uint32_t average) const {
        return slack ? std::max(1u, std::uint32_t((std::uint64_t(second) * slack) >> 16)) : average;
    }
};

// OSLの攻方・受方に共通する最小値と次点の更新。
// 攻方は primary=証明数、contribution=反証数、受方はその逆を渡す。
// 循環、解決済みの子、成・不成、長い合駒、DAGなどの扱いは呼び出し側が行う。
// 同値時の比較は補正後の contribution と、選択中の子の補正前の値を使う。
class ChildSelection {
   public:
    ChildSelection(std::uint32_t minimum_seed, std::size_t child_count, std::uint32_t worker = 0) :
        selected_(child_count), child_count_(child_count),
        minimum_(minimum_seed), second_(minimum_seed), worker_(worker) {}

    bool prefer_worker_index(std::size_t index, std::size_t current) const {
        const auto rank = [this](std::size_t i) { return (std::uint32_t(i) ^ worker_) * 0x9e3779b1u; };
        return rank(index) < rank(current);
    }

    void add(std::size_t index, std::uint32_t primary, std::uint32_t contribution,
             std::uint32_t original_contribution, int score = 0) {
        assert(index < child_count_);
        // 未選択時の番兵を同点で選ばない。補助ワーカーでは添字を異なる順に並べる。
        const auto prefer = [&] {
            if (selected_ == child_count_) return false;
            if (score != best_score_) return score > best_score_;
            return worker_ ? prefer_worker_index(index, selected_)
                           : contribution && contribution < selected_original_contribution_;
        };
        if (primary < minimum_ || (primary == minimum_ && prefer()))
        {
            second_ = minimum_;
            minimum_ = primary;
            selected_ = index;
            best_score_ = score;
            selected_original_contribution_ = original_contribution;
        }
        else if (primary < second_)
            second_ = primary;
        assert(sum_ <= std::numeric_limits<std::uint64_t>::max() - contribution);
        sum_ += contribution;
    }

    std::size_t next_index() const { return selected_; }
    std::uint32_t minimum() const { return minimum_; }
    std::uint32_t second() const { return second_; }
    std::uint64_t sum() const { return sum_; }

   private:
    // 本家の next_i と同じく未選択は子の総数。未選択時は比較先の寄与が
    // 0 なので、初期値と同点の手を選ぶことも範囲外の子を読むこともない。
    std::size_t selected_;
    std::size_t child_count_;
    std::uint32_t minimum_;
    std::uint32_t second_;
    int best_score_ = 0;
    std::uint32_t worker_;
    std::uint32_t selected_original_contribution_ = 0;
    std::uint64_t sum_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_CHILD_SELECTION_H_INCLUDED
