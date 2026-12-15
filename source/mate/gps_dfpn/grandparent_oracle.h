// Experimental grandparent proof simulation for the GPS df-pn port.
// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, grandParentSimulation.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_GRANDPARENT_ORACLE_H_INCLUDED
#define GPS_DFPN_GRANDPARENT_ORACLE_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <memory>

#include "oracle_verifier.h"

namespace YaneuraOu::Mate::GpsDfpn {

// OSLのMoveには捕獲駒の種類も含まれる。やねうら王のMoveだけを比較すると、
// 移動元・移動先・成りが同じでも異なる駒を取る応手が一致してしまう。
inline bool same_grandparent_capture(const Position& current, const Position& grandparent, Move move) {
    return well_formed_oracle_move(move)
        && type_of(current.piece_on(move.to_sq())) == type_of(grandparent.piece_on(move.to_sq()));
}

// 探索中の直前２手をコピー上で戻し、SFENから設定した場合と同じく履歴のない根にする。
// defenseとrecaptureはcurrentへ至った実際の連続した２手でなければならない。
inline bool restore_grandparent_from_history(Position& grandparent, const Position& current,
                                             Move defense, Move recapture) {
    if (&grandparent == &current || current.rep_window() < 2
        || !well_formed_oracle_move(defense) || !well_formed_oracle_move(recapture)
        || color_of(recapture.moved_after_piece()) != ~current.side_to_move()
        || current.piece_on(recapture.to_sq()) != recapture.moved_after_piece())
        return false;
    auto prior = std::unique_ptr<Position>(new Position);
    prior->copy_from(current);
    prior->undo_move(recapture);
    if (color_of(defense.moved_after_piece()) != ~prior->side_to_move()
        || prior->piece_on(defense.to_sq()) != defense.moved_after_piece())
        return false;
    prior->undo_move(defense);
    return grandparent.copy_mate_root_from(*prior, 2);
}

// 二手前の受方局面で証明した応手を、現在の受方局面で再検証する。
// 現在の局面がその二手を進めた結果であること、両局面で同じ応手が合法で
// あることを確認する。成功時のRecordと手順は、その応手の後の攻方局面のもの。
// 元の局面表には結果を保存しない。両局面は呼び出し前後で変化しない。
template<typename Records>
inline OracleVerifyResult verify_grandparent_oracle(Position& current, const Position& grandparent,
                                                    Move previous_check, Move defense, Move recapture,
                                                    Move shared_escape, const Records& records,
                                                    std::uint64_t node_limit, int depth_limit,
                                                    const std::atomic<bool>* stop = nullptr,
                                                    OracleVerifierConfig config = {}) {
    Record initial(current.hand_of(BLACK), current.hand_of(WHITE));
    if (stop && stop->load(std::memory_order_relaxed))
        return {OracleVerifyStatus::Stopped, initial, 0};
    if (&current == &grandparent || !current.checkers() || !grandparent.checkers()
        || current.side_to_move() != grandparent.side_to_move()
        || !well_formed_oracle_move(previous_check) || !well_formed_oracle_move(defense)
        || !well_formed_oracle_move(recapture) || !well_formed_oracle_move(shared_escape)
        || recapture.is_drop()
        || previous_check.to_sq() != recapture.from_sq() || defense.to_sq() != recapture.to_sq()
        || grandparent.piece_on(defense.to_sq()) != NO_PIECE
        || !grandparent.pseudo_legal(defense, true) || !grandparent.legal(defense)
        || !grandparent.pseudo_legal(shared_escape, true) || !grandparent.legal(shared_escape)
        || !current.pseudo_legal(shared_escape, true) || !current.legal(shared_escape))
        return {OracleVerifyStatus::Incomplete, initial, 0};
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (current.remaining_state_capacity() == 0)
        return {OracleVerifyStatus::DepthLimit, initial, 0};
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    // copy_fromが使用する状態を初期化する。Position全履歴のゼロ埋めは不要。
    auto oracle_pos = std::unique_ptr<Position>(new Position);
    oracle_pos->copy_from(grandparent);
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (oracle_pos->remaining_state_capacity() < 2)
        return {OracleVerifyStatus::DepthLimit, initial, 0};
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    oracle_pos->do_move(defense);
    if (!oracle_pos->pseudo_legal(recapture, true) || !oracle_pos->legal(recapture)
        || !oracle_pos->gives_check(recapture))
        return {OracleVerifyStatus::Incomplete, initial, 0};
    oracle_pos->do_move(recapture);
    bool same = oracle_pos->side_to_move() == current.side_to_move()
             && oracle_pos->hand_of(BLACK) == current.hand_of(BLACK)
             && oracle_pos->hand_of(WHITE) == current.hand_of(WHITE);
    for (Square sq : SQ)
        same &= oracle_pos->piece_on(sq) == current.piece_on(sq);
    oracle_pos->undo_move(recapture);
    oracle_pos->undo_move(defense);
    if (!same)
        return {OracleVerifyStatus::Incomplete, initial, 0};
    oracle_pos->do_move(shared_escape);
    const auto source = records.probe(*oracle_pos);
    // OSLの試験設定では、証明元が表に残っていなくても、対象局面に対する
    // 独立した短手数探索を先に試す。証明できなければ通常どおり未確定で返る。
    if ((!source.proof_disproof.is_checkmate_success() || source.pieces_type != RecordBase::PiecesType::Proof)
        && !config.osl_attack_three_ply_precheck)
        return {OracleVerifyStatus::Incomplete, initial, 0};
#if defined(GPS_DFPN_TRACE_COMPARE)
    auto oracle_history = config.osl_move_history ? *config.osl_move_history : std::vector<OslHistoryMove>{};
    oracle_history.push_back({shared_escape, !shared_escape.is_drop() && current.piece_on(shared_escape.to_sq()) != NO_PIECE});
    config.osl_move_history = &oracle_history;
    auto target_numbers = config.osl_piece_numbers ? std::optional<OslPieceNumbers>(*config.osl_piece_numbers)
                                                   : std::nullopt;
    if (target_numbers && !target_numbers->apply(shared_escape))
        return {OracleVerifyStatus::Incomplete, initial, 0};
    config.osl_piece_numbers = target_numbers ? &*target_numbers : nullptr;
#endif
    current.do_move(shared_escape);
    BasicOracleProofVerifier<Records> verifier;
    config.preferred_last_move = shared_escape;
    auto result = verifier.verify_guided(current, *oracle_pos, records, node_limit, depth_limit, stop, config);
    current.undo_move(shared_escape);
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_GRANDPARENT_ORACLE_H_INCLUDED
