// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::attack and defense.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_GROUPED_MOVE_H_INCLUDED
#define GPS_DFPN_GROUPED_MOVE_H_INCLUDED

#include <array>
#include <cassert>
#include <cstdint>
#include <optional>

#include "../../attacks.h"
#include "../../position.h"
#include "grouped_contribution.h"
#include "proof_disproof.h"

namespace YaneuraOu::Mate::GpsDfpn {

// OSL の Offset32 と同じく、筋×32＋段の差で盤端をまたぐ誤判定を避ける。
// 合駒できない利きは隣接８升と桂の跳躍だけなので、中央の駒から表を作れる。
inline bool has_unblockable_effect(Piece piece, Square from, Square king) {
    assert(piece != NO_PIECE && from < SQ_NB && king < SQ_NB);
    static constexpr auto offset = [](Square sq) { return int(file_of(sq)) * 32 + int(rank_of(sq)); };
    static constexpr int center = offset(SQ_99) - offset(SQ_11);
    static const auto masks = [] {
        std::array<std::uint32_t, 2 * center + 1> result{};
        for (Color side : {BLACK, WHITE})
            for (int type = PAWN; type <= DRAGON; ++type)
            {
                const Piece pc = make_piece(side, PieceType(type));
                Bitboard targets = Attacks::attacks_bb(pc, SQ_55);
                if (type != KNIGHT)
                    targets &= Attacks::kingEffect(SQ_55);
                while (targets)
                    result[center + offset(targets.pop_lsb()) - offset(SQ_55)] |= std::uint32_t(1) << pc;
            }
        return result;
    }();
    return (masks[center + offset(king) - offset(from)] & (std::uint32_t(1) << piece)) != 0;
}

// 子が未確定で手順記録を持つ場合だけ、長い王手の集約対象になる。
// 成駒の遠方移動も、捕獲・成り・受方の利きがない場合に対象になり得る。
// 本家の攻方ループと同様、呼び出し側で確認済みの確定判定を共有する。
FORCE_INLINE std::optional<LongCheckGroup> long_check_group(const Position& pos, Move move,
                                                       ProofDisproof child, bool child_has_path) {
    assert(move.is_ok() && move.moved_after_piece() != NO_PIECE);
    if (!child_has_path || child.is_final())
        return std::nullopt;
    const Color attack = pos.side_to_move();
    const Piece piece = move.moved_after_piece();
    const PieceType raw = raw_type_of(piece);
    const Square to = move.to_sq();
    const bool promoted_major = (raw == ROOK || raw == BISHOP) && is_promoted(piece);
    if (!move.is_drop() && !(promoted_major && pos.empty(to) && !move.is_promote()
                             && !pos.effected_to(~attack, to)))
        return std::nullopt;
    const Square king = pos.square<KING>(~attack);
    if (king == SQ_NB || has_unblockable_effect(piece, to, king))
        return std::nullopt;
    return raw == ROOK ? LongCheckGroup::Rook
         : raw == BISHOP ? LongCheckGroup::Bishop : LongCheckGroup::Other;
}

// 受方の利きがない升への合駒を集約する。循環と確定結果は先に処理する。
FORCE_INLINE bool is_sacrifice_block(const Position& pos, Move move, ProofDisproof child,
                               bool child_has_path) {
    assert(move.is_ok());
    return child_has_path && !child.is_final() && move.is_drop()
        && !pos.effected_to(pos.side_to_move(), move.to_sq());
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_GROUPED_MOVE_H_INCLUDED
