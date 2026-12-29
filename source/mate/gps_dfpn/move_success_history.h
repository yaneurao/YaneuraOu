// Toki v0.2.0 (CC0), src/dfpn_search.hpp の CheckHints::family を参考にした成功率。
// 各探索器が専有し、再帰中に子が解決した場合だけ更新する。
#pragma once

#include <array>
#include <cstdlib>
#include <memory>
#include <new>

#include "child_selection.h"
#include "child_storage.h"

namespace YaneuraOu::Mate::GpsDfpn {

class MoveSuccessHistory {
    struct Sample {
        std::uint16_t wins, visits;
        std::int8_t rating;
        void add(bool win) {
            if (visits >= 1024) { visits >>= 1; wins >>= 1; }
            wins += win;
            ++visits;
            // 成功8回、失敗8回から開始するのと同じ平滑化を行う。
            rating = std::int8_t((32 * wins + 256) / (visits + 16) - 16);
        }
    };
    // 攻守、候補数のビット幅、逃げ道数、駒取り、駒打ち、着手後の駒種。
    static_assert(ChildFixedCapacity < 128);
    using Samples = std::array<Sample, 16384>;
    std::unique_ptr<Samples> samples_;
    bool initialized_ = false;

   public:
    // 短い探索では確保もクリアも不要。ワーカーの再利用時は別問題の履歴を参照しない。
    void reset() { initialized_ = false; }

    struct Ratings {
        std::int8_t scores[ChildFixedCapacity];
        std::uint16_t keys[ChildFixedCapacity];
    };
    template<bool Attack, class Children>
    void rate(const Position& pos, const Children& children, ChildSearchPolicy& policy, Ratings& r) {
        const auto n = children.size();
        policy.scores = nullptr;
        if (n < 2 || n > ChildFixedCapacity) return;
        if (!initialized_) {
            if (!samples_) samples_.reset(new (std::nothrow) Samples);
            if (!samples_) return;
            samples_->fill({});
            initialized_ = true;
        }
        const Color def = Attack ? ~pos.side_to_move() : pos.side_to_move();
        const auto king = pos.square<KING>(def);
        if (king == SQ_NB) return;
        const auto occ = pos.pieces() ^ king;
        const auto flights_at = [&](Square sq, Bitboard ignore) {
            Bitboard result(ZERO);
            auto targets = Attacks::kingEffect(sq) & ~pos.pieces(def);
            while (targets) {
                auto dst = targets.pop_lsb();
                if (!(pos.attackers_to(~def, dst, occ) & ~ignore)) result |= dst;
            }
            return result;
        };
        Bitboard flights(ZERO);
        if constexpr (Attack) flights = flights_at(king, Bitboard(ZERO));
        unsigned volume = 0;
        for (auto v = n; v; v >>= 1) ++volume;
        for (std::size_t i = 0; i < n; ++i) {
            const auto move = children.move_at(i);
            const auto to = move.to_sq();
            const auto piece = move.moved_after_piece();
            int open;
            if constexpr (Attack) {
                // 王手駒の射程と、移動元が空いて利きが通り得る筋を逃げ道から除く。
                auto left = flights & ~Attacks::attacks_bb(piece, to);
                if (left && !move.is_drop())
                    left &= ~(Attacks::rookStepEffect(move.from_sq()) | Attacks::bishopStepEffect(move.from_sq()));
                open = left.popcount();
            } else if (type_of(piece) == KING)
                open = flights_at(to, square_bb(to)).popcount();
            else
                open = std::max(std::abs(int(file_of(to)) - int(file_of(king))),
                                std::abs(int(rank_of(to)) - int(rank_of(king))));
            const auto flags = int(type_of(piece)) + 16 * move.is_drop() + 32 * !pos.empty(to);
            r.keys[i] = std::uint16_t((Attack ? 0 : 8192) + 512 * volume + 64 * std::min(open, 7) + flags);
            r.scores[i] = (*samples_)[r.keys[i]].rating;
        }
        policy.scores = r.scores;
    }

    void update(const Ratings& ratings, std::size_t index, ProofDisproof value, bool attack) {
        if (value.is_final() && !value.is_loop_detection())
            (*samples_)[ratings.keys[index]].add(attack ? value.is_checkmate_success() : value.is_checkmate_fail());
    }
};

} // namespace YaneuraOu::Mate::GpsDfpn
