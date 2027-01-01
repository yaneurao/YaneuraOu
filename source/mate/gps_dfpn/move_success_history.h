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
    // 守備玉から見た着手先の相対位置。攻守、着手後の駒種、駒打ちを区別する。
    // 1組を512要素に揃え、筋・段の差（各 -8..8）を下位9ビットに収める。
    struct Samples {
        std::array<Sample, 16384> family;
        std::array<std::int16_t, 2 * 32 * 512> history;
    };
    std::unique_ptr<Samples> samples_;
    // 上半分を駒取り、下半分を非捕獲手の継続履歴に割り当てる。
    using Ordering = std::array<std::int16_t, 65536>;
    std::unique_ptr<Ordering> ordering_;
    bool ordering_ready_ = false;
    using Local = std::array<std::uint64_t, 1 << 17>;
    std::unique_ptr<Local> local_;
    // 深い受方で不詰めを証明した応手。ワーカーごとに確保し、問題間で共有しない。
    using Replies = std::array<std::uint64_t, 4096>;
    std::unique_ptr<Replies> replies_;
    bool replies_ready_ = false;
    bool local_ready_ = false;
    bool initialized_ = false;

   public:
    // 短い探索では確保もクリアも不要。ワーカーの再利用時は別問題の履歴を参照しない。
    void reset() { ordering_ready_ = initialized_ = local_ready_ = replies_ready_ = false; }

    struct Ratings {
        std::uint64_t context;
        bool relative;
        std::uint16_t indices[ChildFixedCapacity];
        std::int8_t bonuses[ChildFixedCapacity];
        bool ordered;
        std::int8_t scores[ChildFixedCapacity], costs[ChildFixedCapacity];
        std::uint16_t history_keys[ChildFixedCapacity];
        std::uint16_t keys[ChildFixedCapacity];
    };
   private:
    static unsigned relative_move(Square king, Move move) {
        auto rel = [king](Square sq) {
            return 17u * (8 + int(file_of(sq)) - int(file_of(king)))
                   + (8 + int(rank_of(sq)) - int(rank_of(king)));
        };
        const auto from = move.is_drop() ? 289u : rel(move.from_sq());
        return (((unsigned(move.moved_after_piece()) * 2 + move.is_promote()) * 290 + from) * 289
                + rel(move.to_sq()));
    }

   public:
    template<bool Attack, class Children>
    void rate(const Position& pos, const Children& children, ChildSearchPolicy& policy, Ratings& r, Move last = Move::none()) {
        const auto n = children.size();
        policy.scores = nullptr;
        policy.costs = nullptr;
        policy.bonuses = nullptr;
        if (n < 2 || n > ChildFixedCapacity) return;
        if (!initialized_) {
            if (!samples_) samples_.reset(new (std::nothrow) Samples);
            if (!samples_) return;
            samples_->family.fill({});
            samples_->history.fill(0);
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
        // 深い分岐を分担する補助ワーカーだけが相対位置の履歴を使う。
        r.relative = policy.split_moves;
        r.ordered = false;
        if (r.relative && last.is_ok()) {
            if (!ordering_ready_) {
                if (!ordering_) ordering_.reset(new (std::nothrow) Ordering);
                if (ordering_) {
                    ordering_->fill(0);
                    ordering_ready_ = true;
                }
            }
            if (ordering_ready_) {
                // 玉が移動した場合も、各着手の直前の守備玉からの相対座標を使う。
                const auto priorKing = Attack && type_of(last.moved_after_piece()) == KING
                                     ? last.from_sq() : king;
                const auto previous = relative_move(priorKing, last) * 0x85ebca6bu;
                for (std::size_t i = 0; i < n; ++i) {
                    const auto move = children.move_at(i);
                    const auto to = move.to_sq();
                    const auto current = relative_move(king, move);
                    const auto victim = pos.piece_on(to);
                    const bool capture = victim != NO_PIECE;
                    const unsigned key = capture
                      ? (current * 2 + pos.effected_to(~pos.side_to_move(), to)) * 16 + type_of(victim)
                      : previous ^ current;
                    r.indices[i] = std::uint16_t((key * 0x9e3779b1u >> 17) + (capture ? 32768 : 0));
                    prefetch(&(*ordering_)[r.indices[i]]);
                }
                r.ordered = true;
                policy.bonuses = r.bonuses;
            }
        }
        r.context = 0;
        std::uint16_t suggestion = 0;
        if constexpr (Attack) {
            if (!local_ready_) {
                if (!local_) local_.reset(new (std::nothrow) Local);
                if (local_) { local_->fill(0); local_ready_ = true; }
            }
            if (local_ready_) {
                static const auto vicinity = [] {
                    std::array<Bitboard, SQ_NB> table;
                    for (int i = 0; i < SQ_NB; ++i) {
                        auto adjacent = Attacks::kingEffect(Square(i));
                        auto zone = adjacent;
                        while (adjacent) zone |= Attacks::kingEffect(adjacent.pop_lsb());
                        table[i] = zone ^ Square(i);
                    }
                    return table;
                }();
                auto pieces = pos.pieces() & vicinity[king];
                auto k = std::uint64_t(king + 1) ^ flights.extract64<0>() ^ (flights.extract64<1>() * 0xc124bd34d8f95149ULL);
                while (pieces) {
                    const auto sq = pieces.pop_lsb();
                    k ^= std::uint64_t(Zobrist::psq[pos.piece_on(sq)][sq]);
                }
                r.context = (k ^ (k >> 31)) * 0x9745d6236f65b24fULL;
                auto entry = (*local_)[r.context >> 47];
                if ((entry >> 16) == (r.context & 0xffffffffffffULL)) suggestion = std::uint16_t(entry);
            }
        }
        else if (r.relative) {
            if (!replies_ready_) {
                if (!replies_) replies_.reset(new (std::nothrow) Replies);
                if (replies_) { replies_->fill(0); replies_ready_ = true; }
            }
            if (replies_ready_) {
                // 守備玉と周囲の駒、離れた王手駒を含める。持駒等が異なるので
                // 表の手は生成済みの応手と照合し、同点の順位付けだけに使う。
                auto pieces = (pos.pieces() & Attacks::kingEffect(king)) | pos.checkers();
                auto k = std::uint64_t(Zobrist::psq[pos.piece_on(king)][king]);
                while (pieces) {
                    const auto sq = pieces.pop_lsb();
                    k ^= std::uint64_t(Zobrist::psq[pos.piece_on(sq)][sq]);
                }
                r.context = (k ^ (k >> 31)) * 0x9745d6236f65b24fULL;
                auto entry = (*replies_)[r.context >> 52];
                if ((entry >> 16) == (r.context & 0xffffffffffffULL)) suggestion = std::uint16_t(entry);
            }
        }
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
            const int score = samples_->family[r.keys[i]].rating;
            r.scores[i] = std::int8_t(score);
            if (r.relative) {
                const int dx = int(file_of(to)) - int(file_of(king));
                const int dy = int(rank_of(to)) - int(rank_of(king));
                const int group = (Attack ? 0 : 32) + int(type_of(piece)) + 16 * move.is_drop();
                r.history_keys[i] = std::uint16_t(512 * group + 17 * (8 + dx) + 8 + dy);
                // 未展開の子のコストに反映し、受方の未担当手では同点比較にも使う。
                r.costs[i] = std::int8_t(score + samples_->history[r.history_keys[i]] / 1024);
                if (r.ordered) {
                    const auto idx = r.indices[i];
                    // Q8 の重みは継続履歴・駒取りともに512。
                    // 成功は初回から優先し、失敗1回分の履歴だけでは順位を下げない。
                    const int h = (*ordering_)[idx];
                    r.bonuses[i] = std::int8_t(h == -512 ? 0 : h / 512);
                }
            }
            if (suggestion && suggestion == std::uint16_t(move.raw())) policy.preferred = int(i);
        }
        policy.scores = r.scores;
        policy.costs = r.relative ? r.costs : r.scores;
    }

    void remember(const Ratings& r, Move move) {
        if (r.context) (*local_)[r.context >> 47] = (r.context << 16) | std::uint16_t(move.raw());
    }
    void remember_reply(const Ratings& r, Move move) {
        if (r.context) (*replies_)[r.context >> 52] = (r.context << 16) | std::uint16_t(move.raw());
    }
    void update(const Ratings& ratings, std::size_t index, ProofDisproof value, bool attack) {
        if (value.is_final() && !value.is_loop_detection()) {
            const bool win = attack ? value.is_checkmate_success() : value.is_checkmate_fail();
            samples_->family[ratings.keys[index]].add(win);
            if (!ratings.relative) return;
            // Stockfish の StatsEntry と同じ減衰式。上限 ±8192 で古い結果を徐々に忘れる。
            auto adjust = [win](std::int16_t& h) {
                h = std::int16_t(h + (win ? 512 : -512) - h / 16);
            };
            if (ratings.ordered) adjust((*ordering_)[ratings.indices[index]]);
            adjust(samples_->history[ratings.history_keys[index]]);
        }
    }
};

} // namespace YaneuraOu::Mate::GpsDfpn
