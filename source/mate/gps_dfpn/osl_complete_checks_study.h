// Experimental complete check generation for a restricted set of positions.
// Based on OSL Dfpn::generateCheck. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_OSL_COMPLETE_CHECKS_STUDY_H_INCLUDED
#define GPS_DFPN_OSL_COMPLETE_CHECKS_STUDY_H_INCLUDED

#include <optional>
#include <vector>

#include "check_moves.h"
#include "osl_check_drops_study.h"
#include "osl_front_checks_study.h"

#if defined(GPS_DIRECT_ROOK_STUDY) && (!defined(GPS_DIRECT_BISHOP_STUDY) || !defined(GPS_DIRECT_BISHOP_NATIVE_ORDER_STUDY))
#error GPS_DIRECT_ROOK_STUDY requires the direct bishop and native-order studies
#endif
#if defined(GPS_DIRECT_LANCE_OFFFILE_STUDY) && !defined(GPS_DIRECT_ROOK_STUDY)
#error GPS_DIRECT_LANCE_OFFFILE_STUDY requires GPS_DIRECT_ROOK_STUDY
#endif
#if defined(GPS_DIRECT_LONG_FAST_VALIDATE_STUDY) && (!defined(GPS_DIRECT_ROOK_STUDY) || !defined(GPS_DIRECT_BISHOP_RAY_STUDY))
#error GPS_DIRECT_LONG_FAST_VALIDATE_STUDY requires the rook and bishop ray studies
#endif

namespace YaneuraOu::Mate::GpsDfpn {

#if defined(GPS_PACKED_EFFECT_STUDY)
// 遠方駒・開き王手のない局面に限り、本家の全王手列を直接生成する。
// GPS_DIRECT_BISHOP_STUDY指定時は角・馬、GPS_DIRECT_ROOK_STUDY指定時は
// 飛・龍を盤上に持つ局面も試す。GPS_DIRECT_LANCE_OFFFILE_STUDY指定時は
// 香が敵玉と別の筋にある場合も試す。敵玉の筋の香と開き王手は未対応。
// 未対応ならnulloptを返す。探索では研究用フラグを指定した場合のみ使う。
inline std::optional<CheckMoves> osl_complete_checks_study(const Position& pos) {
    const Color us = pos.side_to_move();
    if (!pos.gps_effect_valid() || pos.checkers() || pos.square<KING>(~us) == SQ_NB
#if defined(GPS_DIRECT_LANCE_OFFFILE_STUDY)
        // 香が敵玉の筋にない場合、香自身の遠方王手は生じない。
        || (pos.pieces(us, LANCE) & file_bb(pos.square<KING>(~us)))
#elif defined(GPS_DIRECT_ROOK_STUDY)
        || pos.pieces(us, LANCE)
#elif defined(GPS_DIRECT_BISHOP_STUDY)
        || (pos.pieces(us, LANCE, ROOK, DRAGON))
#else
        || (pos.pieces(us, LANCE, BISHOP, ROOK, HORSE, DRAGON))
#endif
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
#if defined(GPS_DIRECT_ROOK_STUDY)
    // 本家の飛車遠方段階。玉の縦横の利きと移動可能升の共通部分を候補とする。
    const auto rook_begin = result.moves.size();
    Bitboard rooks = pos.pieces(us, ROOK, DRAGON);
    while (rooks) {
        const Square from = rooks.pop_lsb();
        const Piece pc = pos.piece_on(from);
        const Square king = pos.square<KING>(~us);
        Bitboard destinations = Attacks::attacks_bb(pc, from, pos.pieces()) & ~pos.pieces(us);
        destinations &= Attacks::rookEffect(king, pos.pieces() ^ square_bb(from));
        destinations &= ~Attacks::kingEffect(king);
        while (destinations) {
            const Square to = destinations.pop_lsb();
            const auto append = [&](Move move) {
#if defined(GPS_DIRECT_LONG_FAST_VALIDATE_STUDY)
                // 飛・龍の移動可能升と玉からの縦横の利きの共通部分なので、
                // 移動・成り・遠方王手は構築時に保証済み。自玉へのピンだけ調べる。
                if (pos.legal(move)) result.moves.push_back(move);
#else
                if (pos.pseudo_legal(move, true) && pos.legal(move) && pos.gives_check(move)
                    && osl_check_board_phase(pos, move) == OslCheckPhase::RookLong)
                    result.moves.push_back(move);
#endif
            };
            if (type_of(pc) == ROOK && canPromote(us, from, to))
                append(make_move_promote(from, to, pc));
            const Move plain = make_move(from, to, pc);
            if (!osl_ignored_unpromotion(plain, us)) append(plain);
        }
    }
    // 飛・龍は移動元と玉の位置により、縦・横の候補の列挙順が変わる。
    const OslEffectPieceNumbers numbers(pos);
#if defined(GPS_DIRECT_ROOK_NATIVE_ORDER_STUDY)
    // この段階では飛・龍自身の直接王手だけを扱う。開き王手を含む
    // 汎用キーを手ごとに作らず、駒番号と縦横の生成順を直接比較する。
    for (std::size_t i = rook_begin; i < result.moves.size(); ++i)
        if (numbers.number_at(result.moves[i].from_sq()) < 0) return std::nullopt;
    const Square rook_king = pos.square<KING>(~us);
    std::sort(result.moves.begin() + rook_begin, result.moves.end(), [&](Move a, Move b) {
        const int ai = numbers.number_at(a.from_sq()), bi = numbers.number_at(b.from_sq());
        if (ai != bi) return ai < bi;
        const Square from = a.from_sq();
        if (std::abs(int(file_of(rook_king)) - int(file_of(from))) > 1
            && std::abs(int(rank_of(rook_king)) - int(rank_of(from))) > 1) {
            const int ad = file_of(from) == file_of(a.to_sq()) ? 0 : 1;
            const int bd = file_of(from) == file_of(b.to_sq()) ? 0 : 1;
            if (ad != bd) return ad < bd;
        } else if (a.to_sq() != b.to_sq())
            return a.to_sq() < b.to_sq();
        return a.is_promote() && !b.is_promote();
    });
#else
    for (std::size_t i = rook_begin; i < result.moves.size(); ++i)
        if (!osl_check_raw_key(pos, result.moves[i], numbers)) return std::nullopt;
    std::sort(result.moves.begin() + rook_begin, result.moves.end(), [&](Move a, Move b) {
        return *osl_check_raw_key(pos, a, numbers) < *osl_check_raw_key(pos, b, numbers);
    });
#endif
#endif
#if defined(GPS_DIRECT_BISHOP_STUDY)
    // 玉周辺段階に含まれない角・馬の遠方王手を追加する。
    // 開き王手は上で対象外にしているため、移動駒自身の王手だけを調べる。
    Bitboard bishops = pos.pieces(us, BISHOP, HORSE);
#if !defined(GPS_DIRECT_BISHOP_NATIVE_ORDER_STUDY)
    const bool has_bishop = bool(bishops);
#endif
#if defined(GPS_DIRECT_BISHOP_NATIVE_ORDER_STUDY)
    const auto bishop_begin = result.moves.size();
#endif
    while (bishops) {
        const Square from = bishops.pop_lsb();
        const Piece pc = pos.piece_on(from);
        Bitboard destinations = Attacks::attacks_bb(pc, from, pos.pieces()) & ~pos.pieces(us);
#if defined(GPS_DIRECT_BISHOP_RAY_STUDY)
        // 遠方王手の着手先は、移動元を取り除いた玉からの斜めの利き上にある。
        // 玉に隣接する升は前段階で生成済み。移動元を除かないと、その奥への
        // 移動が候補から漏れるため、利きを求める占有盤だけで一時的に除く。
        const Square king = pos.square<KING>(~us);
        destinations &= Attacks::bishopEffect(king, pos.pieces() ^ square_bb(from));
        destinations &= ~Attacks::kingEffect(king);
#endif
        while (destinations) {
            const Square to = destinations.pop_lsb();
            const auto append = [&](Move move) {
#if defined(GPS_DIRECT_LONG_FAST_VALIDATE_STUDY)
                // 角・馬についても、移動可能升と玉からの斜めの利きの共通部分。
                if (pos.legal(move)) result.moves.push_back(move);
#else
                if (pos.pseudo_legal(move, true) && pos.legal(move) && pos.gives_check(move)
                    && osl_check_board_phase(pos, move) == OslCheckPhase::BishopLong)
                    result.moves.push_back(move);
#endif
            };
            if (type_of(pc) == BISHOP && canPromote(us, from, to))
                append(make_move_promote(from, to, pc));
            const Move plain = make_move(from, to, pc);
            if (!osl_ignored_unpromotion(plain, us)) append(plain);
        }
    }
#if defined(GPS_DIRECT_BISHOP_NATIVE_ORDER_STUDY)
    // 本家は角の駒番号ごとに遠方王手を生成する。対象は開き王手を
    // 含まないので、ここでは移動元の駒番号・移動先・成不成で順を決める。
    for (std::size_t i = bishop_begin; i < result.moves.size(); ++i)
        if (pos.gps_piece_number(result.moves[i].from_sq()) < 0) return std::nullopt;
    std::sort(result.moves.begin() + bishop_begin, result.moves.end(), [&](Move a, Move b) {
        const int ai = pos.gps_piece_number(a.from_sq()), bi = pos.gps_piece_number(b.from_sq());
        if (ai != bi) return ai < bi;
        if (a.to_sq() != b.to_sq()) return a.to_sq() < b.to_sq();
        return a.is_promote() && !b.is_promote();
    });
#endif
#endif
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
#if defined(GPS_DIRECT_BISHOP_STUDY) && !defined(GPS_DIRECT_BISHOP_NATIVE_ORDER_STUDY)
    if (has_bishop) {
        // 角遠方段階も含む本家順に揃える。失敗時は従来生成に戻す。
        if (!order_osl_generated_checks(pos, OslEffectPieceNumbers(pos), result.moves))
            return std::nullopt;
        order_osl_segments(pos, result.moves);
    } else
#endif
        order_osl_segments(pos, result.moves);
    return result;
}

// 制限付き直接生成の手集合から、通常のCHECKS_ALLの順序を復元する。
// 対象局面には開き王手がないため、盤上駒は移動元順、成り・不成、
// 移動先順、駒打ちは駒種・移動先順に生成される。最後に成不成の組を揃える。
inline void canonicalize_restricted_checks(std::vector<Move>& moves) {
    std::sort(moves.begin(), moves.end(), [](Move a, Move b) {
        if (a.is_drop() != b.is_drop()) return !a.is_drop();
        if (a.is_drop()) {
            const auto drop_order = [](PieceType pt) {
                return pt == GOLD ? 5 : pt == BISHOP ? 6 : pt == ROOK ? 7 : int(pt);
            };
            if (a.move_dropped_piece() != b.move_dropped_piece())
                return drop_order(a.move_dropped_piece()) < drop_order(b.move_dropped_piece());
            return a.to_sq() < b.to_sq();
        }
        if (a.from_sq() != b.from_sq()) return a.from_sq() < b.from_sq();
        if (a.is_promote() != b.is_promote()) return a.is_promote();
        return a.to_sq() < b.to_sq();
    });
    order_promotion_pairs(moves);
}

inline std::optional<CheckMoves> osl_canonical_checks_study(const Position& pos) {
    auto result = osl_complete_checks_study(pos);
    if (!result) return std::nullopt;
    canonicalize_restricted_checks(result->moves);
    return result;
}
#endif

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
