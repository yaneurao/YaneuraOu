// Based on OpenShogiLib std/osl/checkmate/proofNumberTable.cc.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_OSL_ATTACK_ESTIMATE_H_INCLUDED
#define GPS_DFPN_OSL_ATTACK_ESTIMATE_H_INCLUDED

#include <algorithm>
#include <array>
#include <cstdint>

#include "additional_effect.h"
#include "king_liberty.h"
#include "liberty_pattern.h"
#include "proof_disproof.h"

namespace YaneuraOu::Mate::GpsDfpn {

// OSLの固定深さ探索が1手詰めを見つけなかったときに返す、
// 玉の周囲から求めた証明数・反証数の初期値。確定結果ではない。
// 攻方の手番で、受方の玉が存在し、攻方がその玉に王手していない局面で使う。
// 玉が存在しない場合は見積もれないため(1,1)を返す。
inline ProofDisproof osl_attack_estimate(const Position& pos) {
    const Color attack = pos.side_to_move(), defense = ~attack;
    const Square king = pos.square<KING>(defense);
    if (king == SQ_NB)
        return ProofDisproof::unknown();

    // ビットの方向順はliberty_patternと同じUL,U,UR,L,R,DL,D,DR。
    const std::uint8_t liberty = king_liberty_mask(pos, attack, true);
    constexpr std::array<int, 8> dx = {1, 0, -1, 1, -1, 1, 0, -1};
    constexpr std::array<int, 8> dy = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int sign = attack == BLACK ? -1 : 1;
    const Bitboard pinned = pos.blockers_for_king(defense) & pos.pieces(defense);
    std::uint8_t drops = 0, moves = 0;
    for (unsigned i = 0; i < 8; ++i) {
        const int file = int(file_of(king)) + sign * dx[i];
        const int rank = int(rank_of(king)) + sign * dy[i];
        if (file < 0 || file >= 9 || rank < 0 || rank >= 9)
            continue;
        const Square to = File(file) | Rank(rank);
        // 玉自身と、玉へのピンでこの升に動けない駒の利きは除く。
        Bitboard defenders = square_bb(king).andnot(pos.attackers_to(defense, to));
        bool defended = false;
        while (defenders) {
            const Square from = defenders.pop_lsb();
            if (!pos.discovered(from, to, king, pinned)) {
                defended = true;
                break;
            }
        }
        if (defended)
            continue;
        const int support = pos.attackers_to(attack, to).popcount();
        if (support && pos.empty(to))
            drops |= std::uint8_t(1u << i);
        if (support && (pos.empty(to) || color_of(pos.piece_on(to)) == defense)
            && (support >= 2 || has_additional_attack(pos, to, attack)))
            moves |= std::uint8_t(1u << i);
    }

    int liberty_count = 0;
    for (unsigned i = 0; i < 8; ++i)
        liberty_count += (liberty >> i) & 1u;
    int proof = std::max(1, liberty_count - 1);
    if (proof >= 2) {
        for (PieceType type : {GOLD, SILVER, KNIGHT, LANCE, PAWN, BISHOP, ROOK})
            if (hand_exists(pos.hand_of(attack), type))
                for (unsigned i = 0; i < 8; ++i)
                    if ((drops & (1u << i)) && !(liberty & (1u << i))) {
                        const auto pattern = liberty_pattern(type, i, false, liberty);
                        if (pattern.has_effect)
                            proof = std::min(proof, int(pattern.liberty));
                    }
    }
    if (proof >= 2) {
        // 玉の周囲に移動できる大駒のうち、成駒または成れる駒があるか。
        bool major = false;
        Bitboard pieces = pos.pieces(attack) & (pos.pieces(BISHOP_HORSE) | pos.pieces(ROOK_DRAGON));
        const int king_rank = attack == BLACK ? int(rank_of(king)) + 1 : 9 - int(rank_of(king));
        while (pieces) {
            const Square from = pieces.pop_lsb();
            const Piece piece = pos.piece_on(from);
            if (king_rank > 3 && !is_promoted(piece) && !canPromote(attack, from))
                continue;
            if (Attacks::attacks_bb(piece, from, pos.pieces()) & Attacks::kingEffect(king)) {
                major = true;
                break;
            }
        }
        bool promoted_area = king_rank < 3;
        if (!promoted_area) {
            const int rank = int(rank_of(king)) + (attack == BLACK ? 1 : -1);
            if (rank >= 0 && rank < 9) {
                const Square to = file_of(king) | Rank(rank);
                promoted_area = bool(pos.attackers_to(attack, to) & pos.pieces(attack, GOLD));
            }
        }
        int estimate = std::max(2, liberty_count) - 1;
        if (estimate > 1)
            for (unsigned i = 0; i < 8; ++i)
                if (moves & (1u << i)) {
                    if (major) {
                        estimate = std::min(estimate, int(liberty_pattern(DRAGON, i, false, liberty).liberty));
                        estimate = std::min(estimate, int(liberty_pattern(HORSE, i, false, liberty).liberty));
                    } else {
                        for (PieceType type : {PAWN, LANCE, KNIGHT, SILVER, BISHOP, ROOK, GOLD,
                                               PRO_PAWN, PRO_LANCE, PRO_KNIGHT, PRO_SILVER}) {
                            if (!promoted_area && i == 1
                                && (type == GOLD || type == PRO_PAWN || type == PRO_LANCE
                                    || type == PRO_KNIGHT || type == PRO_SILVER))
                                continue;
                            const auto pattern = liberty_pattern(type, i, false, liberty);
                            if (pattern.has_effect)
                                estimate = std::min(estimate, int(pattern.liberty));
                        }
                    }
                }
        proof = std::min(proof, estimate);
    }
    int move_count = 0, drop_count = 0;
    for (unsigned i = 0; i < 8; ++i) {
        move_count += (moves >> i) & 1u;
        drop_count += (drops >> i) & 1u;
    }
    const int drop_scale = int(bool(hand_exists(pos.hand_of(attack), GOLD)))
                         + int(bool(hand_exists(pos.hand_of(attack), SILVER)));
    return ProofDisproof(proof, std::max(1, move_count + drop_count * drop_scale));
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_OSL_ATTACK_ESTIMATE_H_INCLUDED
