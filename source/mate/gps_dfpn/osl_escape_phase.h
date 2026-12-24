// Based on cshogi's OSL escape generator (src/generateMoves.cpp, 5e9e03d8), GPL-3.0.
#ifndef GPS_DFPN_OSL_ESCAPE_PHASE_H_INCLUDED
#define GPS_DFPN_OSL_ESCAPE_PHASE_H_INCLUDED

#include <algorithm>
#include <array>
#include <cstdlib>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../attacks.h"
#include "../../position.h"
#include "effect_count.h"
#include "osl_check_raw_order.h"
#include "osl_move_order.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class OslEscapePhase { Capture = 0, King = 1, BlockMove = 2, BlockDrop = 3 };

// 応手の並べ替え中だけ使う一時領域。局面や探索結果は保持しない。
struct OslEscapeOrderScratch {
    using Key = std::tuple<int, int, int, int, int, int>;
    std::vector<std::pair<Key, Move>> keyed;
    std::vector<Move> full_moves;
};

// 合法な応手を、王手駒の捕獲・玉の移動・合駒に分類する。
// 合駒の距離は玉に近い升から1。生成順や合駒の省略は決めない。
inline std::optional<std::pair<OslEscapePhase, int>> osl_escape_phase(const Position& pos, Move move) {
    if (!move.is_ok() || !pos.checkers())
        return std::nullopt;
    const Square king = pos.square<KING>(pos.side_to_move());
    if (king == SQ_NB || move.to_sq() < SQ_ZERO || move.to_sq() >= SQ_NB)
        return std::nullopt;
    if (!move.is_drop() && move.from_sq() == king)
        return std::make_pair(OslEscapePhase::King, 0);
    auto checkers = pos.checkers();
    const Square checker = checkers.pop_lsb();
    if (checkers)
        return std::nullopt; // 両王手では玉以外の応手は扱わない。
    if (!move.is_drop() && move.to_sq() == checker)
        return std::make_pair(OslEscapePhase::Capture, 0);
    if (!Attacks::between_exclusive_bb(king, checker).test(move.to_sq()))
        return std::nullopt;
    const int distance = std::max(std::abs(int(file_of(king)) - int(file_of(move.to_sq()))),
                                  std::abs(int(rank_of(king)) - int(rank_of(move.to_sq()))));
    return std::make_pair(move.is_drop() ? OslEscapePhase::BlockDrop : OslEscapePhase::BlockMove, distance);
}

// cshogi版の全幅応手生成器の初期順。後から追加する不成手は結果に含まない。
// 入力は合法応手で、入力自体は変更しない。並べ替え不能ならnulloptを返す。
inline std::optional<std::vector<Move>> osl_escape_generated_order(const Position& pos,
                                                                    const std::vector<Move>& moves,
                                                                    OslEscapeOrderScratch* scratch = nullptr,
                                                                    std::vector<Move>* reusable_result = nullptr) {
    if (!pos.checkers())
        return std::nullopt;
    using Key = OslEscapeOrderScratch::Key;
    std::vector<std::pair<Key, Move>> local;
    auto& keyed = scratch ? scratch->keyed : local;
    keyed.clear();
    keyed.reserve(moves.size());
    for (Move move : moves)
    {
        const auto phase = osl_escape_phase(pos, move);
        if (!phase)
            return std::nullopt;
        if (osl_ignored_unpromotion(move, pos.side_to_move()))
            continue;
        if (phase->first == OslEscapePhase::King)
        {
            const int sign = pos.side_to_move() == BLACK ? 1 : -1;
            const int df = sign * (int(file_of(move.to_sq())) - int(file_of(move.from_sq())));
            const int dr = sign * (int(rank_of(move.to_sq())) - int(rank_of(move.from_sq())));
            constexpr int dirs[8][2] = {{1,-1}, {-1,1}, {0,-1}, {0,1}, {-1,-1}, {1,1}, {1,0}, {-1,0}};
            int direction = 0;
            while (direction < 8 && (dirs[direction][0] != df || dirs[direction][1] != dr))
                ++direction;
            if (direction == 8) return std::nullopt;
            keyed.emplace_back(Key{1, 0, 0, direction, 0, 0}, move);
            continue;
        }
        int group = 0, origin = 0;
        const PieceType type = move.is_drop() ? move.move_dropped_piece() : raw_type_of(pos.piece_on(move.from_sq()));
        if (move.is_drop())
        {
            switch (type) {
            case PAWN: group = 0; break; case LANCE: group = 1; break; case KNIGHT: group = 2; break;
            case SILVER: group = 3; break; case GOLD: group = 4; break; case BISHOP: group = 5; break;
            case ROOK: group = 6; break; default: return std::nullopt;
            }
        }
        else
        {
            switch (type) {
            case PAWN: group = 0; break; case KNIGHT: group = 18; break; case SILVER: group = 22; break;
            case GOLD: group = 26; break; case LANCE: group = 32; break; case BISHOP: group = 36; break;
            case ROOK: group = 38; break; default: return std::nullopt;
            }
            origin = (int(file_of(move.from_sq())) + 1) * 16 + int(rank_of(move.from_sq())) + 2;
        }
        const bool block = phase->first == OslEscapePhase::BlockMove || phase->first == OslEscapePhase::BlockDrop;
        keyed.emplace_back(Key{block ? 2 : 0, phase->second, int(move.is_drop()), group, origin,
                               move.is_promote() ? 0 : 1}, move);
    }
    std::sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<Move> result;
    if (reusable_result) {
        result.swap(*reusable_result);
        result.clear();
    }
    result.reserve(keyed.size());
    for (const auto& item : keyed) result.push_back(item.second);
    return result;
}

// 生成済みの合法応手列から、各合駒升への駒打ちは先頭の一種類だけ残す。
inline void retain_osl_cheap_drops(std::vector<Move>& moves) {
    std::array<bool, SQ_NB> drop_seen{};
    moves.erase(std::remove_if(moves.begin(), moves.end(), [&](Move move) {
        if (!move.is_drop()) return false;
        if (drop_seen[move.to_sq()]) return true;
        drop_seen[move.to_sq()] = true;
        return false;
    }), moves.end());
}

inline std::optional<std::vector<Move>> osl_escape_cheap_order(const Position& pos,
                                                                const std::vector<Move>& moves) {
    auto result = osl_escape_generated_order(pos, moves);
    if (!result)
        return std::nullopt;
    retain_osl_cheap_drops(*result);
    return result;
}

// 生成順に関係なく、部分幅で各升に試す合駒は歩・香・桂・銀・金・角・飛の順で選ぶ。
// 部分幅を作ったときの選択条件を、全幅で後回しの応手を追加するときにも使う。
class PreferredDrops {
    static constexpr unsigned char priority[] = {0, 1, 2, 3, 4, 6, 7, 5};
    std::array<unsigned char, SQ_NB> best{};
  public:
    void consider(Move move) {
        auto& value = best[move.to_sq()];
        const auto rank = priority[move.move_dropped_piece()];
        if (!value || rank < value) value = rank;
    }
    bool includes(Move move) const {
        return !move.is_drop() || best[move.to_sq()] == priority[move.move_dropped_piece()];
    }
};

// 実戦用。合法応手を捕獲・玉移動・合駒に分け、各群内の生成順は維持する。
// OSLの駒番号・玉の移動方向は再現しない。後で区間内の優先順位を付ける。
inline std::vector<Move> defense_phase_order(const Position& pos, const std::vector<Move>& moves,
                                               std::vector<Move>* reusable_result, PreferredDrops& drops) {
    std::vector<Move> result;
    if (reusable_result) result.swap(*reusable_result);
    result.clear();
    result.reserve(moves.size());
    const Square king = pos.square<KING>(pos.side_to_move());
    for (Move move : moves)
        if (!move.is_drop() && move.from_sq() != king && pos.checkers().test(move.to_sq())
            && !osl_ignored_unpromotion(move, pos.side_to_move()))
            result.push_back(move);
    for (Move move : moves)
        if (!move.is_drop() && move.from_sq() == king)
            result.push_back(move);
    for (Move move : moves) {
        if (move.is_drop())
            drops.consider(move);
        else if (move.from_sq() == king || pos.checkers().test(move.to_sq())
                 || osl_ignored_unpromotion(move, pos.side_to_move()))
            continue;
        result.push_back(move);
    }
    return result;
}

// 区間ソート、安い応手と全幅応手の合成。照合時のみOSLの生成順も再現する。
// last_toは直前手の移動先。SQ_NBは未指定。入力は完全な合法応手列。
// full_width=falseでは初期の安い応手のみを返し、不成手の追加は行わない。
template<typename Numbers>
inline std::optional<std::vector<Move>> osl_escape_dfpn_order(const Position& pos, const Numbers& numbers,
                                                               const std::vector<Move>& moves, Square last_to = SQ_NB,
                                                               bool full_width = true,
                                                               std::vector<Move>* partial_order = nullptr,
                                                               OslEscapeOrderScratch* scratch = nullptr,
                                                               std::vector<Move>* reusable_result = nullptr) {
    // nullptr のときは駒番号を追跡しない。照合用の経路だけ駒番号表を受け取る。
    // number_and_sort 内の if constexpr でもキャプチャせずに参照できるようにする (MSVC C2131)。
    static constexpr bool Native = std::is_same_v<Numbers, std::nullptr_t>;
    if constexpr (!Native) {
        if (numbers.turn() != pos.side_to_move())
            return std::nullopt;
    }
    if (last_to != SQ_NB && (last_to < SQ_ZERO || last_to >= SQ_NB))
        return std::nullopt;
    // 全幅のときも、合成前の全応手と返却する探索順で別々の領域を再利用する。
    auto* buffer = full_width ? (scratch ? &scratch->full_moves : nullptr) : reusable_result;
    PreferredDrops drops;
    std::optional<std::vector<Move>> full;
    if constexpr (Native)
        full = defense_phase_order(pos, moves, buffer, drops);
    else
        full = osl_escape_generated_order(pos, moves, scratch, buffer);
    if (!full) return std::nullopt;
    struct RecycleFull {
        std::vector<Move>* buffer;
        std::vector<Move>& moves;
        ~RecycleFull() {
            if (buffer) {
                moves.clear();
                buffer->swap(moves);
            }
        }
    } recycle{full_width ? buffer : nullptr, *full};
    const Square king = pos.square<KING>(pos.side_to_move());
    if (king == SQ_NB)
        return std::nullopt;
    bool delay = false;
    if (last_to != SQ_NB)
    {
        // 本家と同じ利き数を使い、玉以外の利きの有無も判定する。
        const auto defenders = effect_count(pos, pos.side_to_move(), last_to);
        const bool king_defends = bool(Attacks::kingEffect(king) & last_to);
        const bool non_king = defenders > unsigned(king_defends);
        delay = defenders && (non_king || !effect_count(pos, ~pos.side_to_move(), last_to));
    }
    const auto in_partial = [&](Move move) {
        return (!delay || move.to_sq() == last_to) && drops.includes(move);
    };
    std::vector<Move> cheap;
    if (full_width) {
        if (reusable_result) cheap.swap(*reusable_result);
        cheap.clear();
        cheap.reserve(moves.size());
        if constexpr (Native) {
            for (Move move : *full)
                if (in_partial(move)) cheap.push_back(move);
        } else
            cheap.assign(full->begin(), full->end());
    } else {
        cheap = std::move(*full);
        if constexpr (Native)
            cheap.erase(std::remove_if(cheap.begin(), cheap.end(),
                                       [&](Move move) { return !in_partial(move); }), cheap.end());
    }
    if constexpr (!Native) {
        retain_osl_cheap_drops(cheap);
        if (delay)
            cheap.erase(std::remove_if(cheap.begin(), cheap.end(),
                                       [last_to](Move move) { return move.to_sq() != last_to; }), cheap.end());
    }
    const auto number_and_sort = [&](std::vector<Move>& list) {
        if constexpr (!Native) {
            for (std::size_t begin = 0; begin < list.size();)
            {
                if (list[begin].is_drop() || list[begin].from_sq() == king)
                {
                    ++begin;
                    continue;
                }
                const Square target = list[begin].to_sq();
                std::size_t end = begin;
                while (end < list.size() && !list[end].is_drop() && list[end].from_sq() != king
                       && list[end].to_sq() == target)
                {
                    if (numbers.number_at(list[end].from_sq()) < 0)
                        return false;
                    ++end;
                }
                // １手なら順序は変わらない。stable_sortは実装によっては
                // この場合も一時領域を確保する。
                if (end - begin == 2) {
                    if (numbers.number_at(list[begin + 1].from_sq()) < numbers.number_at(list[begin].from_sq()))
                        std::swap(list[begin], list[begin + 1]);
                } else if (end - begin > 2)
                    std::stable_sort(list.begin() + begin, list.begin() + end, [&](Move a, Move b) {
                        return numbers.number_at(a.from_sq()) < numbers.number_at(b.from_sq());
                    });
                begin = end;
            }
        }
        if (list.size() > 1)
            order_osl_segments<true>(pos, list);
        return true;
    };
    if (!number_and_sort(cheap))
        return std::nullopt;
    if (!full_width)
        return cheap;
    // 全幅と部分幅を両方使う呼び出し元に、合成前の部分応手を渡す。
    if (partial_order)
        *partial_order = cheap;
    // 部分応手は全応手から削除だけで作ったので、同数なら整列前の列は同一。
    // その場合も、後回しにした不成手は下で追加する。
    const auto partial_size = cheap.size();
    if (partial_size != full->size())
    {
        if (!number_and_sort(*full))
            return std::nullopt;
        // 整列しても部分幅の集合は変わらない。実戦用では全手ごとに
        // 部分応手を先頭から探さず、同じ選択条件で補集合を取り出す。
        for (Move move : *full) {
            if constexpr (Native) {
                if (!in_partial(move)) cheap.push_back(move);
            } else {
                const auto end = cheap.begin() + partial_size;
                if (std::find(cheap.begin(), end, move) == end) cheap.push_back(move);
            }
        }
    }
    const std::size_t base_size = cheap.size();
    for (std::size_t i = 0; i < base_size; ++i)
    {
        const Move move = cheap[i];
        if (move.is_drop() || !move.is_promote())
            continue;
        const Piece piece = pos.piece_on(move.from_sq());
        if (raw_type_of(piece) == PAWN
            && rank_of(move.to_sq()) == (pos.side_to_move() == BLACK ? RANK_1 : RANK_9))
            continue;
        const Move unpromoted = make_move(move.from_sq(), move.to_sq(), piece);
        if (!osl_ignored_unpromotion(unpromoted, pos.side_to_move()))
            continue;
        if (std::find(moves.begin(), moves.end(), unpromoted) == moves.end())
            return std::nullopt;
        cheap.push_back(unpromoted);
    }
    if (cheap.size() != moves.size())
        return std::nullopt;
    return cheap;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_OSL_ESCAPE_PHASE_H_INCLUDED
