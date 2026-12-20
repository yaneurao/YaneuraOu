// Based on OpenShogiLib std/osl/checkmate/proofNumberTable.cc.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_OSL_ATTACK_ESTIMATE_H_INCLUDED
#define GPS_DFPN_OSL_ATTACK_ESTIMATE_H_INCLUDED

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>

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
    std::uint8_t liberty = 0;
    constexpr std::array<int, 8> dx = {1, 0, -1, 1, -1, 1, 0, -1};
    constexpr std::array<int, 8> dy = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int sign = attack == BLACK ? -1 : 1;
    std::uint8_t drops = 0, moves = 0;
#if defined(GPS_PACKED_EFFECT_STUDY)
    const bool use_king8 = pos.gps_effect_valid();
    if (use_king8) {
        // 本家の dropCandidate() と moveCandidate2() を使う。
        const std::uint64_t king8 = pos.gps_king8_info(defense);
        liberty = king_liberty_mask(pos, attack, true);
        drops = std::uint8_t(king8);
        const auto candidates = std::uint8_t(king8 >> 24);
        for (unsigned i = 0; i < 8; ++i)
            if (candidates & (1u << i)) {
                const Square to = File(int(file_of(king)) + sign * dx[i])
                                | Rank(int(rank_of(king)) + sign * dy[i]);
                if (pos.gps_effect_count(attack, to) >= 2 || has_additional_attack(pos, to, attack))
                    moves |= std::uint8_t(1u << i);
            }
    }
#if defined(GPS_PACKED_EFFECT_VERIFY)
    const auto cached_drops = drops, cached_moves = moves, cached_liberty = liberty;
    drops = moves = liberty = 0;
#else
    if (!use_king8)
#endif
#endif
    {
        const Bitboard pinned = pos.blockers_for_king(defense) & pos.pieces(defense);
        for (unsigned i = 0; i < 8; ++i) {
            const int file = int(file_of(king)) + sign * dx[i];
            const int rank = int(rank_of(king)) + sign * dy[i];
            if (file < 0 || file >= 9 || rank < 0 || rank >= 9)
                continue;
            const Square to = File(file) | Rank(rank);
            // 応手の後で受方玉に王手はかかっていない。玉を除いたときに
            // 玉を通過して隣の升に伸びる攻方の長い利きはないので、逃げ道と
            // 王手候補の判定には同じ両軍の利きを使える。
            const Bitboard all = pos.attackers_to(to, pos.pieces());
            const Bitboard direct = all & pos.pieces(attack);
            if (!direct) {
                if ((king_interior_direction_mask[attack][king] & (1u << i)) && !(pos.pieces(defense) & to))
                    liberty |= std::uint8_t(1u << i);
                continue;
            }
            if (pos.pieces(attack) & to)
                continue;
            // 玉自身と、玉へのピンでこの升に動けない駒の利きは除く。
            Bitboard defenders = square_bb(king).andnot(all & pos.pieces(defense));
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
            if (pos.empty(to))
                drops |= std::uint8_t(1u << i);
            if (direct.popcount() >= 2 || has_additional_attack_from(pos, to, attack, direct))
                moves |= std::uint8_t(1u << i);
        }
    }
#if defined(GPS_PACKED_EFFECT_STUDY) && defined(GPS_PACKED_EFFECT_VERIFY)
    if (use_king8 && (drops != cached_drops || moves != cached_moves || liberty != cached_liberty))
        std::abort();
#endif

    int liberty_count = 0;
    for (unsigned i = 0; i < 8; ++i)
        liberty_count += (liberty >> i) & 1u;
    int proof = std::max(1, liberty_count - 1);
    if (proof >= 2) {
        std::uint8_t hand_mask = 0;
        for (unsigned p = 0; p < drop_liberty_piece_types.size(); ++p)
            if (hand_exists(pos.hand_of(attack), drop_liberty_piece_types[p]))
                hand_mask |= std::uint8_t(1u << p);
        const auto& patterns = drop_liberty_patterns(liberty, drops);
        while (proof > 1 && (hand_mask & patterns[proof - 1]))
            --proof;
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
                promoted_area = bool(Attacks::goldEffect(defense, to) & pos.pieces(attack, GOLD));
            }
        }
        const auto patterns = move_liberty_patterns(liberty, moves);
        const int estimate = major ? patterns.major : promoted_area ? patterns.promoted : patterns.other;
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
