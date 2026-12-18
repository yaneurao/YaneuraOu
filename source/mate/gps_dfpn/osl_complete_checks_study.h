// Experimental complete check generation for a restricted set of positions.
// Based on OSL Dfpn::generateCheck. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_OSL_COMPLETE_CHECKS_STUDY_H_INCLUDED
#define GPS_DFPN_OSL_COMPLETE_CHECKS_STUDY_H_INCLUDED

#include <optional>
#include <vector>

#include "check_moves.h"
#include "osl_check_drops_study.h"
#include "osl_front_checks_study.h"

namespace YaneuraOu::Mate::GpsDfpn {

#if defined(GPS_PACKED_EFFECT_STUDY)
// 遠方駒・開き王手のない局面に限り、本家の全王手列を直接生成する。
// 未対応ならnulloptを返す。探索への接続や高速化の検証はまだ行っていない。
inline std::optional<CheckMoves> osl_complete_checks_study(const Position& pos) {
    const Color us = pos.side_to_move();
    if (!pos.gps_effect_valid() || pos.checkers() || pos.square<KING>(~us) == SQ_NB
        || (pos.pieces(us, LANCE, BISHOP, ROOK, HORSE, DRAGON))
        || (pos.blockers_for_king(~us) & pos.pieces(us)))
        return std::nullopt;
    const auto drops = osl_check_drops(pos);
    if (!drops) return std::nullopt;
    CheckMoves result;
    result.has_pawn_checkmate = drops->has_pawn_checkmate;

    const auto append_board = [&](OslCheckPhase phase) {
        const auto checks = osl_adjacent_board_checks(pos, phase);
        if (!checks) return false;
        result.moves.insert(result.moves.end(), checks->moves.begin(), checks->moves.begin() + checks->size);
        return true;
    };
    const auto append_drops = [&](OslCheckPhase phase, int knight_side = -1) {
        for (std::size_t i = 0; i < drops->size; ++i) {
            const Move move = drops->moves[i];
            const auto drop_phase = osl_check_drop_phase(move);
            if (!drop_phase || *drop_phase != phase) continue;
            if (knight_side >= 0) {
                const auto subphase = osl_check_subphase(pos, move, phase);
                if (!subphase || *subphase / 2 != knight_side) continue;
            }
            result.moves.push_back(move);
        }
    };
    if (!append_board(OslCheckPhase::Up)) return std::nullopt;
    append_drops(OslCheckPhase::Up);
    for (int side = 0; side < 2; ++side) {
        const auto checks = osl_knight_board_checks(pos, side == 0);
        if (!checks) return std::nullopt;
        result.moves.insert(result.moves.end(), checks->moves.begin(), checks->moves.begin() + checks->size);
        append_drops(OslCheckPhase::Knight, side);
    }
    constexpr OslCheckPhase other[] = {OslCheckPhase::UpLeft, OslCheckPhase::UpRight,
        OslCheckPhase::Left, OslCheckPhase::Right, OslCheckPhase::Down,
        OslCheckPhase::DownLeft, OslCheckPhase::DownRight};
    for (const auto phase : other)
        if (!append_board(phase)) return std::nullopt;
    for (const auto phase : {OslCheckPhase::DropGold, OslCheckPhase::DropSilver,
                             OslCheckPhase::DropBishop, OslCheckPhase::DropRook})
        append_drops(phase);

    // OSLが通常の生成で省いた不成王手を、対応する成りの生成順に追加する。
    const std::size_t initial = result.moves.size();
    for (std::size_t i = 0; i < initial; ++i) {
        const Move move = result.moves[i];
        if (!move.is_promote() || move.is_drop()) continue;
        const Move plain = make_move(move.from_sq(), move.to_sq(), pos.piece_on(move.from_sq()));
        if (osl_ignored_unpromotion(plain, us) && pos.pseudo_legal(plain, true)
            && pos.legal(plain) && pos.gives_check(plain))
            result.moves.push_back(plain);
    }
    if (result.moves.size() > MAX_MOVES) return std::nullopt;
    order_osl_segments(pos, result.moves);
    return result;
}
#endif

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
