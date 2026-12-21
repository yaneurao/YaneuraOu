// Fixed-depth proof search for the experimental GPS df-pn port.
// Based on OpenShogiLib's fixed-depth checkmate search and df-pn proof pieces.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_SHORT_MATE_H_INCLUDED
#define GPS_DFPN_SHORT_MATE_H_INCLUDED

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <utility>

#include "node_result.h"
#include "osl_check_raw_order.h"
#include "path_table.h"
#include "terminal.h"
#if defined(USE_MATE_1PLY)
#include "../mate.h"
#endif // defined(USE_MATE_1PLY)
#if (defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)) && defined(USE_MATE_1PLY) && !defined(LONG_EFFECT_LIBRARY)
#include "move_validation.h"
#endif

namespace YaneuraOu::Mate::GpsDfpn {

#if (defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)) && defined(USE_MATE_1PLY) && !defined(LONG_EFFECT_LIBRARY)
// 通常の近接1手詰め検出を、攻方の玉がない局面の候補取得に使う。
// 対象は利き表を使わない実装に限る。相手玉は必要で、玉のない攻方に
// ピン駒が残っている異常状態では呼ばない。見つからない場合は不詰を意味しない。
// 戻り値は候補にすぎず、呼出側は着手して全合法応手がないことを確認する。
inline Move single_king_quick_candidate(const Position& pos) {
    const Color us = pos.side_to_move();
    if (pos.square<KING>(us) != SQ_NB || pos.square<KING>(~us) == SQ_NB
        || pos.checkers() || pos.blockers_for_king(us))
        return Move::none();
    const Move move = Mate::mate_1ply(pos);
    if (!well_formed_oracle_move(move) || type_of(pos.piece_on(move.to_sq())) == KING)
        return Move::none();
    const Rank rank = relative_rank(us, rank_of(move.to_sq()));
    const PieceType pt = type_of(move.moved_after_piece());
    if (move.is_promote() ? !pos.legal_promote(move)
                          : (((pt == PAWN || pt == LANCE) && rank == RANK_1)
                             || (pt == KNIGHT && rank <= RANK_2)))
        return Move::none();
    // 玉がないので自玉への素抜きはなく、legal()は不要。
    return pos.pseudo_legal(move, true) && pos.gives_check(move) ? move : Move::none();
}
#endif

// 外部停止と同一根のワーカー完了通知を、既存の停止確認点で調べる。
struct StopToken {
    const std::atomic<bool>* external = nullptr;
    const std::atomic<bool>* group = nullptr;
    StopToken(const std::atomic<bool>* external_stop = nullptr,
              const std::atomic<bool>* group_stop = nullptr) : external(external_stop), group(group_stop) {}
    bool requested() const {
        return (external && external->load(std::memory_order_relaxed))
            || (group && group->load(std::memory_order_relaxed));
    }
};

// 探索を実行するスレッドだけが書き込み、他のスレッドは値だけを読む。
struct NodeProgress {
    std::atomic<std::uint64_t>* value = nullptr;
    std::uint64_t base = 0;
    void publish(std::uint64_t nodes) const {
        if (value)
            value->store(base + nodes, std::memory_order_relaxed);
    }
};

enum class ShortMateStatus { Found, NotFound, NodeLimit, PlyLimit, Stopped, Unsupported };

// 短い候補列は挿入ソートで同順位の順序を保つ。長い場合は二次時間を避ける。
template<typename Iterator, typename Compare>
inline void stable_sort_mate_candidates(Iterator first, Iterator last, Compare less) {
    if (last - first > 32) {
        std::stable_sort(first, last, less);
        return;
    }
    for (auto current = first; current != last; ++current) {
        auto value = std::move(*current);
        auto hole = current;
        while (hole != first && less(value, *(hole - 1))) {
            *hole = std::move(*(hole - 1));
            --hole;
        }
        *hole = std::move(value);
    }
}

struct ShortMateResult {
    ShortMateStatus status = ShortMateStatus::NotFound;
    Record record;
    std::uint64_t nodes = 0;
    int proof_plies = 0; // Found時の証明手数の上限。その他は0。
    std::vector<Move> line; // 証明した応手のうち一つの合法な詰み手順。
};

// 高速な近接王手の検出だけを試す。見つからなくても1手詰めの不在を意味しない。
// 検出器の呼び出しを1ノードとして数え、見つかった手は全合法応手で検証する。
inline ShortMateResult find_one_ply_mate_quick(Position& pos, std::uint64_t node_limit,
                                               StopToken stop = {}, NodeProgress progress = {}) {
    ShortMateResult result;
    const Color attack = pos.side_to_move();
    result.record = Record(pos.hand_of(BLACK), pos.hand_of(WHITE));
    if (stop.requested())
    {
        result.status = ShortMateStatus::Stopped;
        return result;
    }
    if (pos.square<KING>(~attack) == SQ_NB)
    {
        result.status = ShortMateStatus::Unsupported;
        return result;
    }
#if defined(USE_MATE_1PLY)
    if (pos.checkers() || pos.square<KING>(attack) == SQ_NB)
        return result;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (pos.remaining_state_capacity() == 0)
    {
        result.status = ShortMateStatus::PlyLimit;
        return result;
    }
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (!node_limit)
    {
        result.status = ShortMateStatus::NodeLimit;
        return result;
    }
    ++result.nodes;
    progress.publish(result.nodes);
    const Move move = Mate::mate_1ply(pos);
    if (stop.requested())
    {
        result.status = ShortMateStatus::Stopped;
        return result;
    }
    if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move) || !pos.gives_check(move))
        return result;
    const Piece captured = pos.piece_on(move.to_sq());
    pos.do_move(move, true); // 直前に王手であることを確認済み。
    Record child(pos.hand_of(BLACK), pos.hand_of(WHITE));
    const bool mate = set_defense_leaf(pos, generate_escape_moves(pos), child);
    pos.undo_move(move);
    if (stop.requested())
    {
        result.status = ShortMateStatus::Stopped;
        return result;
    }
    if (mate && result_after_move(child.proof_disproof, move).is_checkmate_success())
    {
        set_checkmate_attack(result.record, attack, child, move, captured);
        result.status = ShortMateStatus::Found;
        result.proof_plies = 1;
    }
#else
    (void) node_limit;
    (void) progress;
#endif // defined(USE_MATE_1PLY)
    return result;
}

// 全合法王手を調べ、1手詰めがあれば局面表に使える証明駒を生成する。
// NotFoundは1手詰めがなかったことだけを表し、一般の不詰ではない。
// ノード数は調べた王手の数。呼び出し前後で局面は同じ状態になる。
// generated_checksとgenerated_escapesを指定した場合は、生成した王手とその応手を返す。
// 応手は王手と同じ順序。途中で停止した場合や循環を避けた王手には未生成の要素が残る。
// OSLのImmediateCheckmateは、着手前に王手駒だけが利かせていた玉の隣接升を、
// 着手後の王手駒も利かせない場合、背後の駒の新しい利きを考慮せず候補を除外する。
// 着手で既存の遠方利きを遮る場合は、その利きを除外する。
// 着手で新たに開く利きによって逃げ道が塞がる場合も、移動前の利きで除外する。
// これは本家に合わせる試験用の必要条件の一つであり、OSLの全条件ではない。
inline bool osl_immediate_matches_static_effects(const Position& pos, Move move) {
    const Color attack = pos.side_to_move();
    const Square king = pos.square<KING>(~attack);
    assert(king != SQ_NB);
    // OSLは移動した駒自身による隣接王手と桂の王手のみを候補にする。
    // 着手先が隣接升でも、開いた遠方駒だけによる王手は候補にしない。
    if (!Attacks::attacks_bb(move.moved_after_piece(), move.to_sq()).test(king)
        || (!Attacks::kingEffect(king).test(move.to_sq())
            && type_of(move.moved_after_piece()) != KNIGHT))
        return false;
    // OSLの桂による即詰み検査は、打つ場合も動かす場合も、着地点に
    // 受方の有効な利きがあれば候補から外す。
    if (type_of(move.moved_after_piece()) == KNIGHT)
    {
        Bitboard defenders = pos.attackers_to(~attack, move.to_sq()) & pos.pieces(~attack);
        const Bitboard pinned = defenders & pos.blockers_for_king(~attack);
        if (defenders & ~pinned)
            return false;
    }
    if (move.is_drop())
        return true;
    // 本家は敵の遠方駒が移動元を利かせ、移動によって移動先へ
    // 利きが伸びる候補を見送る。敵駒が玉に釘付けでも例外にしない。
    const auto exposes_opposing_slider = [&](Square from) {
        return Attacks::between_exclusive_bb(from, move.to_sq()).test(move.from_sq())
            && Attacks::attacks_bb(pos.piece_on(from), from, pos.pieces() & ~square_bb(move.from_sq()))
                 .test(move.to_sq());
    };
#if defined(GPS_PACKED_EFFECT_STUDY)
    if (pos.gps_effect_valid()) {
        u64 opposing = pos.gps_effect_pieces(~attack, move.from_sq());
        while (opposing)
            if (exposes_opposing_slider(pos.gps_piece_number_square(unsigned(pop_lsb(opposing)))))
                return false;
    } else
#endif
    {
        Bitboard opposing = pos.attackers_to(~attack, move.from_sq()) & pos.pieces(~attack);
        while (opposing)
            if (exposes_opposing_slider(opposing.pop_lsb()))
                return false;
    }
    // OSLの候補判定は、玉に隣接する着手先に玉以外の受方の駒が利くと、
    // 着手先が空き升や、着手で開き王手が生じる場合でも見送る。
    // 桂の着地点の利きは上で検査済み。
    const Piece captured = pos.piece_on(move.to_sq());
    if (Attacks::kingEffect(king).test(move.to_sq())
        || (captured != NO_PIECE && color_of(captured) != attack
            && type_of(move.moved_after_piece()) != KNIGHT))
    {
        Bitboard defenders = pos.attackers_to(~attack, move.to_sq()) & pos.pieces(~attack);
        defenders &= ~square_bb(king);
        const Bitboard pinned = defenders & pos.blockers_for_king(~attack);
        if (defenders & ~pinned)
            return false;
        // 玉に釘付けでも、玉から着手先と同じ方向にいる駒の利きは使う。
        Bitboard candidates = pinned;
        while (candidates)
        {
            const Square from = candidates.pop_lsb();
            if (!Attacks::line_bb(king, move.to_sq()).test(from))
                continue;
            const int df1 = int(file_of(from)) - int(file_of(king));
            const int dr1 = int(rank_of(from)) - int(rank_of(king));
            const int df2 = int(file_of(move.to_sq())) - int(file_of(king));
            const int dr2 = int(rank_of(move.to_sq())) - int(rank_of(king));
            if (df1 * df2 + dr1 * dr2 > 0)
                return false;
        }
    }
    // OSLの龍による斜め王手は、玉を挟んだ横または縦から移る場合、
    // 王手先に利く隣接駒があると高速検査の候補から除外する。
    if (type_of(move.moved_after_piece()) == DRAGON)
    {
        const Square to = move.to_sq(), from = move.from_sq();
        const int df = int(file_of(king)) - int(file_of(to));
        const int dr = int(rank_of(king)) - int(rank_of(to));
        if (std::abs(df) == 1 && std::abs(dr) == 1)
        {
            const Square horizontal = file_of(king) | rank_of(to);
            const Square vertical = file_of(to) | rank_of(king);
            const Piece h = pos.piece_on(horizontal), v = pos.piece_on(vertical);
            // 本家は隣接升を挟んだ反対側の升も着手前の利きで調べる。
            // 龍の移動後の利きや、龍の移動で開く利きはここでは数えない。
            const auto uncovered_opposite = [&](Square between, int file, int rank) {
                if (pos.piece_on(between) == NO_PIECE || file < 0 || file >= 9 || rank < 0 || rank >= 9)
                    return false;
                const Square opposite = File(file) | Rank(rank);
                const Piece occupant = pos.piece_on(opposite);
                if (occupant != NO_PIECE && color_of(occupant) != attack)
                    return false;
#if defined(GPS_PACKED_EFFECT_STUDY)
                if (pos.gps_effect_valid())
                    return !(pos.gps_effect_pieces(attack, opposite) & ~pos.gps_piece_number_mask(from));
#endif
                Bitboard attackers = pos.attackers_to(attack, opposite);
                attackers &= ~square_bb(from);
                return !attackers;
            };
            if (uncovered_opposite(horizontal, int(file_of(to)) + 2 * df, int(rank_of(to)))
                || uncovered_opposite(vertical, int(file_of(to)), int(rank_of(to)) + 2 * dr))
                return false;
            if ((int(file_of(from)) == int(file_of(king))
                 && int(rank_of(from)) == int(rank_of(king)) - 2 * dr
                 && h != NO_PIECE && Attacks::attacks_bb(h, horizontal, pos.pieces()).test(to))
                || (int(rank_of(from)) == int(rank_of(king))
                    && int(file_of(from)) == int(file_of(king)) - 2 * df
                    && v != NO_PIECE && Attacks::attacks_bb(v, vertical, pos.pieces()).test(to)))
                return false;
        }
    }
    const Bitboard moved_effect = Attacks::attacks_bb(move.moved_after_piece(), move.to_sq());
    Bitboard occupied_after = pos.pieces();
    occupied_after ^= move.from_sq();
    occupied_after |= move.to_sq();
    // 逃げた玉の元の升も空く。そこを越えて新たに伸びる利きは、
    // OSLの着手前の逃げ道判定には含まれない。
    occupied_after &= ~square_bb(king);
#if defined(GPS_PACKED_EFFECT_STUDY)
    const bool use_effect_pieces = pos.gps_effect_valid();
    const u64 moving_id = use_effect_pieces ? pos.gps_piece_number_mask(move.from_sq()) : 0;
    const u64 to_attackers = use_effect_pieces ? pos.gps_effect_pieces(attack, move.to_sq()) : 0;
#endif
    Bitboard neighbours = Attacks::kingEffect(king);
    while (neighbours)
    {
        const Square sq = neighbours.pop_lsb();
        const Piece occupant = pos.piece_on(sq);
        if (occupant != NO_PIECE && color_of(occupant) != attack)
            continue;
        if (sq == move.to_sq() || (moved_effect & sq))
            continue;
        // 移動先が既存の遠方利きを遮る場合、その利きは失われる。
        // 移動元から新たに開く他の利きは、ここでは加算しない。
        const auto board_reject = [&] {
            const Bitboard attackers = pos.attackers_to(attack, sq);
            if (!attackers && (pos.attackers_to(attack, sq, occupied_after) & occupied_after))
                return true;
            Bitboard remaining = attackers & ~square_bb(move.from_sq());
            Bitboard blocked = remaining & pos.attackers_to(attack, move.to_sq());
            while (blocked) {
                const Square slider = blocked.pop_lsb();
                if (Attacks::between_exclusive_bb(slider, sq).test(move.to_sq()))
                    remaining &= ~square_bb(slider);
            }
            return bool(attackers) && !remaining;
        };
#if defined(GPS_PACKED_EFFECT_STUDY)
        if (use_effect_pieces) {
            const u64 attackers = pos.gps_effect_pieces(attack, sq);
            bool rejected = !attackers && bool(pos.attackers_to(attack, sq, occupied_after) & occupied_after);
            u64 remaining = attackers & ~moving_id;
            u64 blocked = remaining & to_attackers;
            while (blocked) {
                const unsigned id = unsigned(pop_lsb(blocked));
                const Square slider = pos.gps_piece_number_square(id);
                if (Attacks::between_exclusive_bb(slider, sq).test(move.to_sq()))
                    remaining &= ~(u64(1) << id);
            }
            rejected |= attackers && !remaining;
#if defined(GPS_PACKED_EFFECT_VERIFY)
            if (rejected != board_reject()) std::abort();
#endif
            if (rejected) return false;
            continue;
        }
#endif
        if (board_reject())
            return false;
    }
    return true;
}

// 王手後に必ず残る合法な玉の逃げ道があれば、その手は１手詰めではない。
// 指し手は合法な王手。駒の利きは広めに数え、遮断や釘付けを考慮しない。
inline bool check_has_known_king_escape(const Position& pos, Move move) {
    const Color attack = pos.side_to_move();
    const Color defense = ~attack;
    const Square king = pos.square<KING>(defense);
    if (king == SQ_NB) return false;
    Bitboard occupied = pos.pieces() & ~square_bb(king);
    Bitboard from(ZERO);
    if (!move.is_drop()) { from = square_bb(move.from_sq()); occupied &= ~from; }
    occupied |= move.to_sq();
    const Bitboard moved_effects = Attacks::attacks_bb(move.moved_after_piece(), move.to_sq());
    Bitboard candidates = Attacks::kingEffect(king) & ~pos.pieces(defense) & ~square_bb(move.to_sq());
    while (candidates) {
        const Square escape = candidates.pop_lsb();
        // 玉の捕獲は合法な回避手ではない。
        if (type_of(pos.piece_on(escape)) == KING || (moved_effects & escape)) continue;
        if (!(pos.attackers_to(attack, escape, occupied) & ~from)) return true;
    }
    return false;
}

// 駒打ちは既存の利きを開かない。着手前に玉が逃げられる升のうち、
// 打ち駒が占有せず、空盤でも利かない升が残れば、その手は詰みでない。
// 空盤での利きを使うため、遮蔽物がある場合も保守的な判定になる。
inline bool drop_leaves_king_liberty(const Position& pos, Move move) {
#if defined(GPS_PACKED_EFFECT_STUDY)
    if (!move.is_drop() || !pos.gps_effect_valid())
        return false;
    const Color attack = pos.side_to_move();
    const Square king = pos.square<KING>(~attack);
    if (king == SQ_NB)
        return false;
    const auto liberty = std::uint8_t(pos.gps_king8_info(~attack) >> 8);
    if (!liberty)
        return false;
    constexpr std::array<int, 8> dx = {1, 0, -1, 1, -1, 1, 0, -1};
    constexpr std::array<int, 8> dy = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int sign = attack == BLACK ? -1 : 1;
    const Bitboard effects = Attacks::attacks_bb(move.moved_after_piece(), move.to_sq());
    for (unsigned i = 0; i < 8; ++i)
        if (liberty & (1u << i)) {
            const Square escape = File(int(file_of(king)) + sign * dx[i])
                                | Rank(int(rank_of(king)) + sign * dy[i]);
            if (escape != move.to_sq() && !(effects & escape))
                return true;
        }
#else
    (void) pos;
    (void) move;
#endif
    return false;
}

// 移動の場合、移動元と玉の升を空けたときに開く遠方利きも調べる。
// 着手先が空升なら占有を追加しないため、利きを広めに数える安全側の判定。
inline bool move_leaves_king_liberty(const Position& pos, Move move) {
#if defined(GPS_PACKED_EFFECT_STUDY)
    if (move.is_drop() || !pos.gps_effect_valid())
        return false;
    const Color attack = pos.side_to_move();
    const Square king = pos.square<KING>(~attack);
    if (king == SQ_NB)
        return false;
    const auto liberty = std::uint8_t(pos.gps_king8_info(~attack) >> 8);
    if (!liberty)
        return false;
    constexpr std::array<int, 8> dx = {1, 0, -1, 1, -1, 1, 0, -1};
    constexpr std::array<int, 8> dy = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int sign = attack == BLACK ? -1 : 1;
    const Bitboard moved_effects = Attacks::attacks_bb(move.moved_after_piece(), move.to_sq());
    const Bitboard occupied = pos.pieces() & ~square_bb(king) & ~square_bb(move.from_sq());
    for (unsigned i = 0; i < 8; ++i)
        if (liberty & (1u << i)) {
            const Square escape = File(int(file_of(king)) + sign * dx[i])
                                | Rank(int(rank_of(king)) + sign * dy[i]);
            if (escape != move.to_sq() && !(moved_effects & escape)
                && !(pos.attackers_to(attack, escape, occupied) & ~square_bb(move.from_sq())))
                return true;
        }
#else
    (void) pos;
    (void) move;
#endif
    return false;
}

inline ShortMateResult find_one_ply_mate(Position& pos, std::uint64_t node_limit,
                                         StopToken stop = {}, NodeProgress progress = {},
                                         const PathTable* ancestor_paths = nullptr,
                                         CheckMoves* generated_checks = nullptr,
                                         std::vector<EscapeMoves>* generated_escapes = nullptr,
                                         const OslPieceNumbers* osl_numbers = nullptr,
                                         bool osl_immediate_filter = false,
                                         const PathTable* local_paths = nullptr,
                                         bool osl_immediate_order = false,
                                         bool preserve_generated_order = false) {
    ShortMateResult result;
    if (generated_checks)
        *generated_checks = {};
    if (generated_escapes)
        generated_escapes->clear();
    const Color attack = pos.side_to_move();
    assert(!ancestor_paths || ancestor_paths->attack() == attack);
    assert(!local_paths || local_paths->attack() == attack);
    result.record = Record(pos.hand_of(BLACK), pos.hand_of(WHITE));
    if (stop.requested())
    {
        result.status = ShortMateStatus::Stopped;
        return result;
    }
    if (pos.square<KING>(~attack) == SQ_NB)
    {
        result.status = ShortMateStatus::Unsupported;
        return result;
    }
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (pos.remaining_state_capacity() == 0)
    {
        result.status = ShortMateStatus::PlyLimit;
        return result;
    }
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    auto checks = generate_check_moves(pos);
    if (osl_numbers) {
        // 並べ替えの途中で再帰探索は行わない。スレッドごとに作業領域を
        // 再利用し、１手詰め探索のたびに複数の配列を確保し直さない。
        thread_local OslCheckGeneratedScratch ordering_scratch;
        order_osl_generated_checks(pos, *osl_numbers, checks.moves, &ordering_scratch);
    }
    std::vector<std::size_t> immediate_indices;
    if (osl_immediate_order)
    {
        // OSLのImmediateCheckmateは盤上の近接王手、桂馬、その他の打ち駒の順。
        // 打ち駒はOSLの駒種順（金・歩・香・銀・角・飛）に揃える。
        // 桂は着地点の方向を先に選び、同じ地点では盤上の桂を打ち駒より先に調べる。
        const auto priority = [](Move move) {
            if (!move.is_drop())
                return type_of(move.moved_after_piece()) == KNIGHT ? 1 : 0;
            switch (move.move_dropped_piece())
            {
            case KNIGHT: return 1;
            case GOLD: return 2;
            case PAWN: return 3;
            case LANCE: return 4;
            case SILVER: return 5;
            case BISHOP: return 6;
            case ROOK: return 7;
            default: return 8;
            }
        };
        const auto immediate_less = [&](Move a, Move b) {
            const int pa = priority(a), pb = priority(b);
            if (pa != pb)
                return pa < pb;
            if (pa == 1)
            {
                const int af = int(file_of(a.to_sq())), bf = int(file_of(b.to_sq()));
                if (af != bf)
                    return attack == BLACK ? af > bf : af < bf;
                if (a.is_drop() != b.is_drop())
                    return !a.is_drop();
            }
            return false;
        };
        if (preserve_generated_order)
        {
            // 先に調べる即詰みの順だけを変え、3手探索で再利用する
            // 王手と応手の配列はOSLの通常の王手生成順に保つ。
            immediate_indices.resize(checks.moves.size());
            for (std::size_t i = 0; i < immediate_indices.size(); ++i)
                immediate_indices[i] = i;
            stable_sort_mate_candidates(immediate_indices.begin(), immediate_indices.end(), [&](std::size_t a, std::size_t b) {
                return immediate_less(checks.moves[a], checks.moves[b]);
            });
        }
        else
            stable_sort_mate_candidates(checks.moves.begin(), checks.moves.end(), [&](Move a, Move b) {
                return immediate_less(a, b);
            });
    }
    if (generated_checks)
        *generated_checks = std::move(checks);
    const auto& moves = generated_checks ? generated_checks->moves : checks.moves;
    if (generated_escapes)
        generated_escapes->resize(moves.size());
    if (stop.requested())
    {
        result.status = ShortMateStatus::Stopped;
        return result;
    }
    for (std::size_t ordinal = 0; ordinal < moves.size(); ++ordinal)
    {
        const std::size_t index = immediate_indices.empty() ? ordinal : immediate_indices[ordinal];
        const Move move = moves[index];
        if (stop.requested())
        {
            result.status = ShortMateStatus::Stopped;
            return result;
        }
        if (result.nodes >= node_limit)
        {
            result.status = ShortMateStatus::NodeLimit;
            return result;
        }
        ++result.nodes;
        progress.publish(result.nodes);
        // 応手を収集しない場合、１手詰めにならない候補の着手を省く。
        const bool immediate_candidate = (generated_escapes
                                           || (!drop_leaves_king_liberty(pos, move)
                                               && !move_leaves_king_liberty(pos, move)))
                                      && (!osl_immediate_filter || osl_immediate_matches_static_effects(pos, move));
        // 3手探索に応手を渡すときは、高速1手検査で見送った王手も全幅で調べる。
        if (!immediate_candidate && !generated_escapes)
            continue;
        const Piece captured = pos.piece_on(move.to_sq());
        ASSERT_LV5(pos.gives_check(move)); // 王手生成器の出力。
#if defined(GPS_LAZY_PROBE_STUDY)
        // This candidate is checked and undone before the next one; during
        // the check, effect queries can use the current board fallback.
        const bool suspended = pos.gps_begin_probe();
#endif
        pos.do_move(move, true);
        if ((ancestor_paths && ancestor_paths->may_repeat(pos.board_key(), pos.hand_of(BLACK)))
            || (local_paths && local_paths->may_repeat(pos.board_key(), pos.hand_of(BLACK))))
        {
            pos.undo_move(move);
#if defined(GPS_LAZY_PROBE_STUDY)
            if (suspended) pos.gps_end_probe();
#endif
            continue;
        }
        Record child(pos.hand_of(BLACK), pos.hand_of(WHITE));
        bool mate;
        if (generated_escapes) {
            auto escapes = generate_escape_moves(pos);
            mate = set_defense_leaf(pos, escapes, child);
            (*generated_escapes)[index] = std::move(escapes);
        } else {
            // 応手を収集しない場合は、合法手の有無だけを調べる。
            // is_mated()は不成を省くが、合法手の存在判定はLEGAL_ALLと同じ。
            mate = pos.is_mated() && set_defense_leaf(pos, EscapeMoves{bool(pos.checkers()), {}}, child);
        }
        pos.undo_move(move);
#if defined(GPS_LAZY_PROBE_STUDY)
        if (suspended) pos.gps_end_probe();
#endif
        if (stop.requested())
        {
            result.status = ShortMateStatus::Stopped;
            return result;
        }
        if (immediate_candidate && mate && result_after_move(child.proof_disproof, move).is_checkmate_success())
        {
            set_checkmate_attack(result.record, attack, child, move, captured);
            result.status = ShortMateStatus::Found;
            result.proof_plies = 1;
            result.line = {move};
            return result;
        }
    }
    if (stop.requested())
        result.status = ShortMateStatus::Stopped;
    return result;
}

// 1手詰めを優先し、見つからなければ3手以内の詰みを全合法応手で確認する。
// 王手・応手と、最後の王手をそれぞれ1ノードとして数える。
// NotFoundは3手以内に見つからなかったことだけを表す。
// ancestor_pathsを指定した場合、探索中の祖先または保存された循環と
// 優越関係がある局面を含む候補は保守的に除外する。
inline ShortMateResult find_three_ply_mate(Position& pos, std::uint64_t node_limit,
                                           StopToken stop = {}, NodeProgress progress = {},
                                           const PathTable* ancestor_paths = nullptr,
                                           const OslPieceNumbers* osl_numbers = nullptr,
                                           const PathTable* local_paths = nullptr,
                                           bool osl_immediate_order = false,
                                           bool osl_immediate_filter = false) {
    CheckMoves checks;
#if defined(GPS_LAZY_PROBE_STUDY)
    // 後続の３手探索でのみ応手を生成する。全王手分の空配列は確保しない。
    ShortMateResult result = find_one_ply_mate(pos, node_limit, stop, progress, ancestor_paths, &checks,
                                               nullptr, osl_numbers, osl_immediate_filter, local_paths,
                                               osl_immediate_order, true);
#else
    std::vector<EscapeMoves> escapes_by_check;
    ShortMateResult result = find_one_ply_mate(pos, node_limit, stop, progress, ancestor_paths, &checks,
                                               &escapes_by_check, osl_numbers, osl_immediate_filter, local_paths,
                                               osl_immediate_order, true);
#endif
    if (result.status != ShortMateStatus::NotFound)
        return result;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (pos.remaining_state_capacity() < 3)
    {
        result.status = ShortMateStatus::PlyLimit;
        return result;
    }
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    const Color attack = pos.side_to_move();
    assert(!ancestor_paths || ancestor_paths->attack() == attack);
    assert(!local_paths || local_paths->attack() == attack);
    const auto root_board = pos.board_key();
    const Hand root_black = pos.hand_of(BLACK);
    for (std::size_t check_index = 0; check_index < checks.moves.size(); ++check_index)
    {
        const Move check = checks.moves[check_index];
        if (stop.requested())
        {
            result.status = ShortMateStatus::Stopped;
            return result;
        }
        if (result.nodes >= node_limit)
        {
            result.status = ShortMateStatus::NodeLimit;
            return result;
        }
        ++result.nodes;
        progress.publish(result.nodes);
        const Piece captured = pos.piece_on(check.to_sq());
        ASSERT_LV5(pos.gives_check(check)); // 上記の1手探索で生成した王手。
        pos.do_move(check, true);
        if ((ancestor_paths && ancestor_paths->may_repeat(pos.board_key(), pos.hand_of(BLACK)))
            || (local_paths && local_paths->may_repeat(pos.board_key(), pos.hand_of(BLACK))))
        {
            pos.undo_move(check);
            continue;
        }
#if defined(GPS_LAZY_PROBE_STUDY)
        // １手検査で見送った王手も、この３手探索では必ず全応手を生成する。
        const auto escapes = generate_escape_moves(pos);
#else
        const auto& escapes = escapes_by_check[check_index];
#endif
        Record defense(pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (escapes.moves.size() > MAX_MOVES)
        {
            pos.undo_move(check);
            result.status = ShortMateStatus::Unsupported;
            return result;
        }
        // 高速１手検査の候補から外れた王手でも、固定深さ探索の受方局面で
        // 応手がなければ詰みになる。打歩詰めは親へ返す際に除外する。
        if (escapes.moves.empty() && set_defense_leaf(pos, escapes, defense))
        {
            pos.undo_move(check);
            if (result_after_move(defense.proof_disproof, check).is_checkmate_success())
            {
                set_checkmate_attack(result.record, attack, defense, check, captured);
                result.status = ShortMateStatus::Found;
                result.proof_plies = 1;
                result.line = {check};
                return result;
            }
            continue;
        }
        if (osl_immediate_filter && pos.checkers() && !pos.checkers().more_than_one())
        {
            // OSLの固定深さ探索は、王手駒を取る応手があり、
            // 取りと玉移動の合計が４手以上なら未確定で打ち切る。
            // ここでは生成済みの合法応手を数えるため、本家との完全一致は保証しない。
            const Square checker = pos.checkers().lsb();
            int nonblock = 0, captures = 0;
            for (Move escape : escapes.moves)
                if (!escape.is_drop())
                {
                    // OSLは取りと玉移動の数を判定した後に、生成時に省いた
                    // 不成手を追加する。成・不成を２手として早期打切りしない。
                    if (osl_ignored_unpromotion(escape, pos.side_to_move()))
                        continue;
                    const bool king = type_of(pos.piece_on(escape.from_sq())) == KING;
                    const bool capture = escape.to_sq() == checker;
                    nonblock += king || capture;
                    captures += capture && !king;
                }
            if (captures && nonblock > 3)
            {
                pos.undo_move(check);
                continue;
            }
        }
        bool all_mated = !escapes.moves.empty();
        std::vector<Move> proof_line;
        for (std::size_t i = 0; i < escapes.moves.size(); ++i)
        {
            if (stop.requested())
            {
                pos.undo_move(check);
                result.status = ShortMateStatus::Stopped;
                return result;
            }
            if (result.nodes >= node_limit)
            {
                pos.undo_move(check);
                result.status = ShortMateStatus::NodeLimit;
                return result;
            }
            ++result.nodes;
            progress.publish(result.nodes);
            const Move escape = escapes.moves[i];
            pos.do_move(escape);
            const Hand black = pos.hand_of(BLACK);
            const bool root_dominates = pos.board_key() == root_board
                                     && (attack == BLACK ? hand_is_equal_or_superior(root_black, black)
                                                         : hand_is_equal_or_superior(black, root_black));
            const bool repeats = root_dominates
                              || (ancestor_paths && ancestor_paths->may_repeat(pos.board_key(), black))
                              || (local_paths && local_paths->may_repeat(pos.board_key(), black));
            if (repeats)
            {
                pos.undo_move(escape);
                all_mated = false;
                break;
            }
            const auto child = find_one_ply_mate(pos, node_limit - result.nodes, stop,
                                                 {progress.value, progress.base + result.nodes}, ancestor_paths,
                                                 nullptr, nullptr, nullptr, osl_immediate_filter, local_paths,
                                                 osl_immediate_order);
            result.nodes += child.nodes;
            progress.publish(result.nodes);
            pos.undo_move(escape);
            if (child.status == ShortMateStatus::NotFound)
            {
                all_mated = false;
                break;
            }
            if (child.status != ShortMateStatus::Found)
            {
                pos.undo_move(check);
                result.status = child.status;
                return result;
            }
            if (!add_checkmate_child_in_defense(defense, child.record, i))
            {
                pos.undo_move(check);
                result.status = ShortMateStatus::Unsupported;
                return result;
            }
            if (proof_line.empty())
                proof_line = {check, escape, child.record.best_move};
        }
        if (all_mated)
        {
            defense.proof_disproof = ProofDisproof::checkmate();
            set_checkmate_defense(defense, attack, unblockable_check(pos));
        }
        pos.undo_move(check);
        if (stop.requested())
        {
            result.status = ShortMateStatus::Stopped;
            return result;
        }
        if (all_mated)
        {
            set_checkmate_attack(result.record, attack, defense, check, captured);
            result.status = ShortMateStatus::Found;
            result.proof_plies = 3;
            result.line = std::move(proof_line);
            return result;
        }
    }
    if (stop.requested())
        result.status = ShortMateStatus::Stopped;
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_SHORT_MATE_H_INCLUDED
