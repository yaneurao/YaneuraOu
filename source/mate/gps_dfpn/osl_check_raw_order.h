// Based on cshogi's OSL check generation ordering (src/osl_dfpn.cpp, 5e9e03d8), GPL-3.0.
#ifndef GPS_DFPN_OSL_CHECK_RAW_ORDER_H_INCLUDED
#define GPS_DFPN_OSL_CHECK_RAW_ORDER_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "osl_check_phase.h"
#include "osl_piece_numbers.h"

namespace YaneuraOu::Mate::GpsDfpn {

using OslCheckRawKey = std::tuple<int, int, int, int, int, int>;

// 順序の決定に使う作業領域。呼び出し時に内容を消し、確保した容量を再利用する。
struct OslCheckRawScratch {
    std::vector<std::pair<OslCheckRawKey, Move>> ordered;
    std::vector<Move> unpromoted;
};

struct OslCheckGeneratedScratch {
    std::vector<std::pair<std::uint64_t, Move>> deferred;
    std::vector<Move> result;
    OslCheckRawScratch raw;
};

// sqに利く攻方の香だけを調べる。逆向きの香の利きは占有升で止まる。
inline bool osl_has_lance_effect(const Position& pos, Color attack, Square sq) {
    const Bitboard lances = pos.pieces(attack, LANCE);
    return lances && bool(lances & Attacks::lanceEffect(~attack, sq, pos.pieces()));
}

// 玉と同じ筋の角が香の利きを開く場合、OSLは移動先の王手方向ではなく
// PieceOnBoardの角移動方向・距離の順に生成する。
inline std::optional<int> osl_lance_open_bishop_order(const Position& pos, Move move) {
    if (!move.is_ok() || move.is_drop() || type_of(pos.piece_on(move.from_sq())) != BISHOP)
        return std::nullopt;
    const Color attack = pos.side_to_move();
    const Square king = pos.square<KING>(~attack);
    if (king == SQ_NB || !osl_has_lance_effect(pos, attack, move.from_sq()))
        return std::nullopt;
    const int sign = attack == BLACK ? 1 : -1;
    const int kf = sign * (int(file_of(king)) - int(file_of(move.from_sq())));
    const int kr = sign * (int(rank_of(king)) - int(rank_of(move.from_sq())));
    const int df = sign * (int(file_of(move.to_sq())) - int(file_of(move.from_sq())));
    const int dr = sign * (int(rank_of(move.to_sq())) - int(rank_of(move.from_sq())));
    if (kf != 0 || kr >= 0 || (Attacks::between_exclusive_bb(king, move.from_sq()) & pos.pieces())
        || !df || std::abs(df) != std::abs(dr))
        return std::nullopt;
    const int direction = df > 0 ? (dr < 0 ? 0 : 3) : (dr > 0 ? 1 : 2);
    return direction * 16 + std::abs(df);
}

// 玉への香の利きを遮る歩が、玉の直前へ進む王手。
// OSLはこの歩を通常の盤上駒の候補から除き、香の利きを調べる段階で生成する。
inline bool osl_lance_blocker_pawn_push(const Position& pos, Move move) {
    if (!move.is_ok() || move.is_drop()
        || type_of(pos.piece_on(move.from_sq())) != PAWN)
        return false;
    const Color attack = pos.side_to_move();
    const Square king = pos.square<KING>(~attack);
    if (king == SQ_NB || file_of(king) != file_of(move.from_sq()) || file_of(king) != file_of(move.to_sq())
        || std::abs(int(rank_of(king)) - int(rank_of(move.to_sq()))) != 1
        || !pos.blockers_for_king(~attack).test(move.from_sq())
        || (Attacks::between_exclusive_bb(king, move.from_sq()) & pos.pieces()))
        return false;
    return osl_has_lance_effect(pos, attack, move.from_sq());
}

// 桂が玉と香の間から動く開き王手は、香の段階で成・不成を組にして生成する。
inline bool osl_lance_blocker_knight_move(const Position& pos, Move move) {
    if (!move.is_ok() || move.is_drop() || type_of(pos.piece_on(move.from_sq())) != KNIGHT)
        return false;
    const Color attack = pos.side_to_move();
    const Square king = pos.square<KING>(~attack);
    if (king == SQ_NB || file_of(king) != file_of(move.from_sq())
        || !pos.blockers_for_king(~attack).test(move.from_sq())
        || (Attacks::between_exclusive_bb(king, move.from_sq()) & pos.pieces()))
        return false;
    return osl_has_lance_effect(pos, attack, move.from_sq());
}

// OSLは遠方駒の利きを開く桂と、桂の直接王手を別の生成段階で列挙する。
// 両方に該当する手は同一手でも２個の子として扱われる。
inline void append_osl_duplicate_open_knight_checks(const Position& pos, std::vector<Move>& moves) {
    const Square king = pos.square<KING>(~pos.side_to_move());
    if (king == SQ_NB)
        return;
    const auto count = moves.size();
    for (std::size_t i = 0; i < count; ++i)
    {
        const Move move = moves[i];
        if (move.is_drop() || move.is_promote() || type_of(move.moved_after_piece()) != KNIGHT
            || !Attacks::attacks_bb(move.moved_after_piece(), move.to_sq()).test(king))
            continue;
        const auto phase = osl_check_board_phase(pos, move);
        if (osl_lance_blocker_knight_move(pos, move)
            || phase == OslCheckPhase::RookLong || phase == OslCheckPhase::BishopLong)
            moves.push_back(move);
    }
}

// 香の利きを遮る馬の移動は、玉への直接王手も含めて香の段階で生成される。
inline bool osl_lance_blocker_horse_move(const Position& pos, Move move) {
    if (!move.is_ok() || move.is_drop() || type_of(pos.piece_on(move.from_sq())) != HORSE)
        return false;
    const Color attack = pos.side_to_move();
    const Square king = pos.square<KING>(~attack);
    if (king == SQ_NB || file_of(king) != file_of(move.from_sq())
        || !pos.blockers_for_king(~attack).test(move.from_sq())
        || (Attacks::between_exclusive_bb(king, move.from_sq()) & pos.pieces()))
        return false;
    return osl_has_lance_effect(pos, attack, move.from_sq());
}

// 玉と香の間の金・銀・金と同じ動きの成駒は、香の段階でまとめて生成する。
inline bool osl_lance_blocker_goldlike_or_silver_move(const Position& pos, Move move) {
    if (!move.is_ok() || move.is_drop())
        return false;
    const PieceType moving = type_of(pos.piece_on(move.from_sq()));
    if (moving != GOLD && moving != SILVER && moving != PRO_PAWN && moving != PRO_LANCE
        && moving != PRO_KNIGHT && moving != PRO_SILVER)
        return false;
    const Color attack = pos.side_to_move();
    const Square king = pos.square<KING>(~attack);
    if (king == SQ_NB || file_of(king) != file_of(move.from_sq())
        || !pos.blockers_for_king(~attack).test(move.from_sq())
        || (Attacks::between_exclusive_bb(king, move.from_sq()) & pos.pieces()))
        return false;
    return osl_has_lance_effect(pos, attack, move.from_sq());
}

// 既に合法と確認された32bit王手を分類する。番号状態は同じ局面に同期していること。
// 段階・駒番号を特定できない場合は失敗する。手の順序は変更しない。
template<typename Numbers>
inline std::optional<OslCheckRawKey> osl_check_raw_key(const Position& pos, Move move,
                                                       const Numbers& numbers) {
    if (numbers.turn() != pos.side_to_move())
        return std::nullopt;
    const auto phase = move.is_drop() ? osl_check_drop_phase(move) : osl_check_board_phase(pos, move);
    if (!phase)
        return std::nullopt;
    const auto subphase = osl_check_subphase(pos, move, *phase);
    if (!subphase)
        return std::nullopt;
    int origin = 0;
    if (!move.is_drop())
    {
        origin = numbers.number_at(move.from_sq());
        if (origin < 0)
            return std::nullopt;
    }
    if (const auto open_order = osl_lance_open_bishop_order(pos, move))
    {
        const Square king = pos.square<KING>(~pos.side_to_move());
        if (std::abs(int(rank_of(king)) - int(rank_of(move.from_sq()))) > 1)
        {
            const int front_rank = int(rank_of(king)) + (pos.side_to_move() == BLACK ? 1 : -1);
            const int front = (int(file_of(king)) + 1) * 16 + front_rank + 2;
            return OslCheckRawKey{int(OslCheckPhase::Up), 0, front, 0,
                                  origin * 64 + *open_order, move.is_promote() ? 0 : 1};
        }
        return OslCheckRawKey{int(OslCheckPhase::Up), 0, origin, 0, *open_order, move.is_promote() ? 0 : 1};
    }
    if (osl_lance_blocker_horse_move(pos, move))
    {
        const int sign = pos.side_to_move() == BLACK ? 1 : -1;
        const int df = sign * (int(file_of(move.to_sq())) - int(file_of(move.from_sq())));
        const int dr = sign * (int(rank_of(move.to_sq())) - int(rank_of(move.from_sq())));
        // PieceOnBoardは開き王手をUL, DR, UR, DL, L, Rの順に生成し、
        // 香の利き筋に残る直接王手を最後に追加する。
        int direction = 8;
        int distance = 0;
        if (df && dr)
        {
            direction = df > 0 ? (dr < 0 ? 0 : 3) : (dr > 0 ? 1 : 2);
            distance = std::abs(df);
        }
        else if (df)
            direction = df > 0 ? 6 : 7;
        return OslCheckRawKey{int(OslCheckPhase::Up), 1, origin, 0, direction * 16 + distance, 0};
    }
    if (osl_lance_blocker_goldlike_or_silver_move(pos, move))
    {
        const int sign = pos.side_to_move() == BLACK ? 1 : -1;
        const int df = sign * (int(file_of(move.to_sq())) - int(file_of(move.from_sq())));
        const int dr = sign * (int(rank_of(move.to_sq())) - int(rank_of(move.from_sq())));
        // 先に開き王手を方向順で生成し、香の利きの線上に残る直接王手は最後。
        int direction = 8;
        if (df && dr)
            direction = df > 0 ? (dr < 0 ? 0 : 3) : (dr > 0 ? 1 : 2);
        else if (df)
            direction = df > 0 ? 6 : 7;
        return OslCheckRawKey{int(OslCheckPhase::Up), 1, origin, 0, direction,
                              move.is_promote() ? 0 : 1};
    }
    if (osl_lance_blocker_knight_move(pos, move))
    {
        const int direction = (int(file_of(move.to_sq())) - int(file_of(move.from_sq())))
                            * (pos.side_to_move() == BLACK ? 1 : -1);
        return OslCheckRawKey{int(OslCheckPhase::Up), 1, origin, 0, direction > 0 ? 0 : 1,
                              move.is_promote() ? 0 : 1};
    }
    // 玉の前が空き、その奥の敵駒を香で取る直接王手は、玉の前への
    // 盤上駒の移動を列挙した後、歩・香打ちより前に生成する。
    if (*phase == OslCheckPhase::Up && !move.is_drop()
        && type_of(move.moved_after_piece()) == LANCE && pos.piece_on(move.to_sq()) != NO_PIECE
        && std::abs(int(rank_of(pos.square<KING>(~pos.side_to_move()))) - int(rank_of(move.to_sq()))) > 1)
        return OslCheckRawKey{int(OslCheckPhase::Up), 1, origin, 0, 0, 1};
    // 通常の盤上駒 → 香の遮り駒 → 歩・香打ちの順。
    const int ordered_subphase = *phase == OslCheckPhase::Up
      ? (osl_lance_blocker_pawn_push(pos, move) ? 1 : *subphase + int(move.is_drop())) : *subphase;
    const bool long_phase = *phase == OslCheckPhase::RookLong || *phase == OslCheckPhase::BishopLong;
    if (long_phase)
        if (const auto generator = osl_check_long_generator(pos, move, *phase))
        {
            const int number = numbers.number_at(*generator);
            if (number >= 0)
                origin = number;
            // 遠方駒の利きを開く桂は、PieceOnBoardの左桂・右桂の順。
            if (*generator != move.from_sq() && type_of(pos.piece_on(move.from_sq())) == KNIGHT)
            {
                const int direction = (int(file_of(move.to_sq())) - int(file_of(move.from_sq())))
                                    * (pos.side_to_move() == BLACK ? 1 : -1);
                return OslCheckRawKey{int(*phase), ordered_subphase, origin, 0,
                                      direction > 0 ? 0 : 1, move.is_promote() ? 0 : 1};
            }
            // 玉から筋・段ともに離れた飛車・龍は、縦移動の王手を先に生成する。
            if (*phase == OslCheckPhase::RookLong && *generator == move.from_sq())
            {
                const Square king = pos.square<KING>(~pos.side_to_move());
                if (std::abs(int(file_of(king)) - int(file_of(move.from_sq()))) > 1
                    && std::abs(int(rank_of(king)) - int(rank_of(move.from_sq()))) > 1)
                {
                    const int direction = file_of(move.from_sq()) == file_of(move.to_sq()) ? 0 : 1;
                    return OslCheckRawKey{int(*phase), ordered_subphase, origin, 0,
                                          direction, move.is_promote() ? 0 : 1};
                }
            }
            // 遠方利きを遮る金の動きは、移動先の升順ではなく、OSLの
            // PieceOnBoardが生成する方向順（UL, UR, U, D, L, R）になる。
            const PieceType moving = type_of(pos.piece_on(move.from_sq()));
            if (*phase == OslCheckPhase::BishopLong && *generator != move.from_sq() && moving == SILVER)
            {
                const Square king = pos.square<KING>(~pos.side_to_move());
                // 角の利き筋上へ移動する直接王手は、開き王手の後に生成する。
                if (Attacks::between_exclusive_bb(*generator, king).test(move.to_sq()))
                    return OslCheckRawKey{int(*phase), ordered_subphase, origin, 0, 8,
                                          move.is_promote() ? 0 : 1};
                const int sign = pos.side_to_move() == BLACK ? 1 : -1;
                const int df = sign * (int(file_of(move.to_sq())) - int(file_of(move.from_sq())));
                const int dr = sign * (int(rank_of(move.to_sq())) - int(rank_of(move.from_sq())));
                // PieceOnBoardのUL, DR, UR, DL, Uの順。
                constexpr int dirs[5][2] = {{1,-1}, {-1,1}, {-1,-1}, {1,1}, {0,-1}};
                for (int i = 0; i < 5; ++i)
                    if (df == dirs[i][0] && dr == dirs[i][1])
                        return OslCheckRawKey{int(*phase), ordered_subphase, origin, 0, i,
                                              move.is_promote() ? 0 : 1};
            }
            if (*phase == OslCheckPhase::BishopLong && *generator != move.from_sq()
                && (moving == GOLD || moving == PRO_PAWN
                || moving == PRO_LANCE || moving == PRO_KNIGHT || moving == PRO_SILVER))
            {
                const int sign = pos.side_to_move() == BLACK ? 1 : -1;
                const int df = sign * (int(file_of(move.to_sq())) - int(file_of(move.from_sq())));
                const int dr = sign * (int(rank_of(move.to_sq())) - int(rank_of(move.from_sq())));
                const Square king = pos.square<KING>(~pos.side_to_move());
                if (Attacks::between_exclusive_bb(*generator, king).test(move.to_sq()))
                    return OslCheckRawKey{int(*phase), ordered_subphase, origin, 0, 8, 0};
                constexpr int dirs[6][2] = {{1,-1}, {-1,-1}, {0,-1}, {0,1}, {1,0}, {-1,0}};
                for (int i = 0; i < 6; ++i)
                    if (df == dirs[i][0] && dr == dirs[i][1])
                        return OslCheckRawKey{int(*phase), ordered_subphase, origin, 0, i, 0};
            }
            // 角の利きを開く飛車・龍は、PieceOnBoardの移動方向・距離順。
            // 移動先でも角の利きを遮る直接王手は、その後に生成される。
            if (*phase == OslCheckPhase::BishopLong && *generator != move.from_sq()
                && (moving == ROOK || moving == DRAGON))
            {
                const int sign = pos.side_to_move() == BLACK ? 1 : -1;
                const int df = sign * (int(file_of(move.to_sq())) - int(file_of(move.from_sq())));
                const int dr = sign * (int(rank_of(move.to_sq())) - int(rank_of(move.from_sq())));
                const Square king = pos.square<KING>(~pos.side_to_move());
                int direction = 8;
                if (!Attacks::between_exclusive_bb(*generator, king).test(move.to_sq()))
                {
                    if (df && dr)
                        direction = df > 0 ? (dr < 0 ? 0 : 3) : (dr > 0 ? 1 : 2);
                    else if (dr)
                        direction = dr < 0 ? 4 : 5;
                    else
                        direction = df > 0 ? 6 : 7;
                }
                return OslCheckRawKey{int(*phase), ordered_subphase, origin, 0,
                                      direction * 16 + std::max(std::abs(df), std::abs(dr)),
                                      moving == DRAGON || move.is_promote() ? 0 : 1};
            }
            // 飛車・龍の利きを開く角・馬も、移動先の升順ではなく
            // PieceOnBoardの移動方向・距離順に生成される。
            if (*phase == OslCheckPhase::RookLong && *generator != move.from_sq()
                && (moving == BISHOP || moving == HORSE))
            {
                const int sign = pos.side_to_move() == BLACK ? 1 : -1;
                const int df = sign * (int(file_of(move.to_sq())) - int(file_of(move.from_sq())));
                const int dr = sign * (int(rank_of(move.to_sq())) - int(rank_of(move.from_sq())));
                int direction = 8;
                const Square king = pos.square<KING>(~pos.side_to_move());
                if (!Attacks::between_exclusive_bb(*generator, king).test(move.to_sq()))
                {
                    if (df && dr)
                        direction = df > 0 ? (dr < 0 ? 0 : 3) : (dr > 0 ? 1 : 2);
                    else if (dr)
                        direction = dr < 0 ? 4 : 5;
                    else
                        direction = df > 0 ? 6 : 7;
                }
                return OslCheckRawKey{int(*phase), ordered_subphase, origin, 0,
                                      direction * 16 + std::max(std::abs(df), std::abs(dr)),
                                      move.is_promote() ? 0 : 1};
            }
        }
    const int to = (int(file_of(move.to_sq())) + 1) * 16 + int(rank_of(move.to_sq())) + 2;
    if (move.is_drop() && (move.move_dropped_piece() == ROOK || move.move_dropped_piece() == BISHOP))
    {
        // OSLの飛角打ちは同じ方向内では遠い升から玉に向かって生成する。
        const Square king = pos.square<KING>(~pos.side_to_move());
        const int distance = std::max(std::abs(int(file_of(king)) - int(file_of(move.to_sq()))),
                                      std::abs(int(rank_of(king)) - int(rank_of(move.to_sq()))));
        return OslCheckRawKey{int(*phase), ordered_subphase, -distance, 1, 0, 0};
    }
    return OslCheckRawKey{int(*phase), ordered_subphase, long_phase ? origin : to, int(move.is_drop()),
                          long_phase ? to : origin, move.is_promote() ? 0 : 1};
}

// OSLの王手生成で後から追加される不成手。合法な盤上王手を前提とする。
inline bool osl_ignored_unpromotion(Move move, Color attack) {
    if (!move.is_ok() || move.is_drop() || move.is_promote())
        return false;
    const auto in_zone = [attack](Square square) {
        return attack == BLACK ? rank_of(square) <= RANK_3 : rank_of(square) >= RANK_7;
    };
    switch (type_of(move.moved_after_piece()))
    {
    case PAWN: return in_zone(move.to_sq());
    case LANCE: return rank_of(move.to_sq()) == (attack == BLACK ? RANK_2 : RANK_8);
    case BISHOP:
    case ROOK: return in_zone(move.from_sq()) || in_zone(move.to_sq());
    default: return false;
    }
}

// 指し手生成順の試験用。未対応の局面・手があれば入力を変更せずfalseを返す。
// 最後の不成手の並びは入力順に依存し、OSLの生成順を完全には再現しない。
template<typename Numbers>
inline bool order_osl_raw_checks(const Position& pos, const Numbers& numbers, std::vector<Move>& moves,
                                 OslCheckRawScratch* reusable = nullptr) {
    if (numbers.turn() != pos.side_to_move())
        return false;
    OslCheckRawScratch local;
    auto& scratch = reusable ? *reusable : local;
    auto& ordered = scratch.ordered;
    auto& unpromoted = scratch.unpromoted;
    if (&moves == &unpromoted)
        return false;
    ordered.clear();
    unpromoted.clear();
    ordered.reserve(moves.size());
    unpromoted.reserve(moves.size());
    for (std::size_t i = 0; i < moves.size(); ++i)
    {
        const Move move = moves[i];
        if (osl_ignored_unpromotion(move, pos.side_to_move()))
        {
            unpromoted.push_back(move);
            continue;
        }
        auto key = osl_check_raw_key(pos, move, numbers);
        if (!key)
            return false;
        if (!move.is_drop() && type_of(move.moved_after_piece()) == KNIGHT)
        {
            const bool previous = std::find(moves.begin(), moves.begin() + i, move) != moves.begin() + i;
            const bool later = std::find(moves.begin() + i + 1, moves.end(), move) != moves.end();
            const bool lance_phase = std::get<0>(*key) == int(OslCheckPhase::Up);
            if ((previous && lance_phase) || (later && !lance_phase))
            {
                const auto subphase = osl_check_subphase(pos, move, OslCheckPhase::Knight);
                if (!subphase) return false;
                const int to = (int(file_of(move.to_sq())) + 1) * 16 + int(rank_of(move.to_sq())) + 2;
                key = OslCheckRawKey{int(OslCheckPhase::Knight), *subphase, to, 0,
                                     numbers.number_at(move.from_sq()), 0};
            }
        }
        ordered.emplace_back(*key, move);
    }
    std::sort(ordered.begin(), ordered.end(), [](const auto& left, const auto& right) {
        return left.first < right.first;
    });
    std::size_t index = 0;
    for (const auto& item : ordered)
        moves[index++] = item.second;
    for (Move move : unpromoted)
        moves[index++] = move;
    return true;
}

// cshogi版の初期生成順で、成り手に対応する不成手を追加する試験用処理。
// 成り手が入力にない場合は、その不成手の生成順を決められない。
// 失敗時はmovesを変更せず、成功時だけ完成した結果と入れ替える。
template<typename Numbers>
inline bool order_osl_generated_checks(const Position& pos, const Numbers& numbers,
                                       std::vector<Move>& moves, OslCheckGeneratedScratch* reusable = nullptr) {
    OslCheckGeneratedScratch local;
    auto& scratch = reusable ? *reusable : local;
    auto& deferred = scratch.deferred;
    auto& result = scratch.result;
    if (&moves == &result || &moves == &scratch.raw.unpromoted)
        return false;
    deferred.clear();
    result.clear();
    result.reserve(moves.size());
    for (Move move : moves)
    {
        if (!osl_ignored_unpromotion(move, pos.side_to_move()))
        {
            result.push_back(move);
            continue;
        }
        const auto promoted = std::find_if(moves.begin(), moves.end(), [move](Move candidate) {
            return candidate.is_promote() && candidate.from_sq() == move.from_sq() && candidate.to_sq() == move.to_sq();
        });
        if (promoted == moves.end())
            return false;
        const auto key = osl_check_raw_key(pos, *promoted, numbers);
        if (!key)
            return false;
        int phase = std::get<0>(*key);
        Bitboard occupied = pos.pieces();
        occupied ^= promoted->from_sq();
        occupied |= promoted->to_sq();
        const Square king = pos.square<KING>(~pos.side_to_move());
        const bool direct = Attacks::attacks_bb(promoted->moved_after_piece(), promoted->to_sq(), occupied).test(king);
        // 生成器の初期段階は、香による開き王手を df-pn の分類器とは異なって扱う。
        if (!direct && phase != int(OslCheckPhase::RookLong) && phase != int(OslCheckPhase::BishopLong))
        {
            const auto type = raw_type_of(pos.piece_on(move.from_sq()));
            phase = int(type == ROOK ? OslCheckPhase::RookLong
                      : type == BISHOP ? OslCheckPhase::BishopLong : OslCheckPhase::Other);
        }
        int group;
        switch (raw_type_of(pos.piece_on(move.from_sq())))
        {
        case PAWN: group = 0; break;
        case LANCE: group = 32; break;
        case BISHOP: group = 36; break;
        case ROOK: group = 38; break;
        default: return false;
        }
        const auto square_key = [](Square sq) { return (int(file_of(sq)) + 1) * 16 + int(rank_of(sq)) + 2; };
        const auto from = group * 256 + square_key(move.from_sq());
        // cshogi generateMoves.cpp の pack_osl_check_move_order_key と同じビット配置。
        auto packed = (std::uint32_t(phase) << 27)
                    | (std::uint32_t(std::get<1>(*key)) << 24)
                    | (std::uint32_t(square_key(move.to_sq())) << 16)
                    | (std::uint32_t(from) << 1);
        // 不成は対応する成り手を列挙した順に、生成列の末尾へ追加される。
        const auto open_order = osl_lance_open_bishop_order(pos, move);
        if (open_order)
            packed = (std::uint32_t(*open_order) << 16) | (std::uint32_t(from) << 1);
        // 遠方駒の生成段階では升より生成元の駒番号が先。異なる飛車が
        // 直接王手と開き王手を生成する場合も、その順に不成手が追加される。
        const bool long_phase = phase == int(OslCheckPhase::RookLong) || phase == int(OslCheckPhase::BishopLong);
        const int generator = !open_order && long_phase && std::get<0>(*key) == phase ? std::get<2>(*key) : 0;
        const auto order = (std::uint64_t(packed & 0xff000000u) << 8)
                         | (std::uint64_t(generator) << 24) | (packed & 0x00ffffffu);
        deferred.emplace_back(order, move);
    }
    std::sort(deferred.begin(), deferred.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& item : deferred)
        result.push_back(item.second);
    if (!order_osl_raw_checks(pos, numbers, result, &scratch.raw))
        return false;
    moves.swap(result);
    return true;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_OSL_CHECK_RAW_ORDER_H_INCLUDED
