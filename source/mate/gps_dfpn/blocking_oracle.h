// Experimental blocking proof simulation for the GPS df-pn port.
// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, blockingSimulation.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_BLOCKING_ORACLE_H_INCLUDED
#define GPS_DFPN_BLOCKING_ORACLE_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <memory>

#include "oracle_verifier.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 同じ升への証明済み応手をオラクルとし、対象の応手の先を独立に再検証する。
// 成功時のRecordと手順は対象の応手を進めた攻方局面からのものである。
// 局面表の駒総数と攻方は親局面と一致する必要がある。表には結果を保存しない。
inline OracleVerifyResult verify_blocking_oracle(Position& pos, Move source_move, Move target_move,
                                                 const RecordTable& records, std::uint64_t node_limit,
                                                 int depth_limit, const std::atomic<bool>* stop = nullptr,
                                                 OracleVerifierConfig config = {}) {
    Record initial(pos.hand_of(BLACK), pos.hand_of(WHITE));
    if (stop && stop->load(std::memory_order_relaxed))
        return {OracleVerifyStatus::Stopped, initial, 0};
    if (!pos.checkers() || !well_formed_oracle_move(source_move) || !well_formed_oracle_move(target_move)
        || source_move == target_move || source_move.to_sq() != target_move.to_sq()
        || !pos.pseudo_legal(source_move, true) || !pos.legal(source_move)
        || !pos.pseudo_legal(target_move, true) || !pos.legal(target_move))
        return {OracleVerifyStatus::Incomplete, initial, 0};
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (pos.remaining_state_capacity() == 0)
        return {OracleVerifyStatus::DepthLimit, initial, 0};
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    auto oracle_pos = std::make_unique<Position>();
    oracle_pos->copy_from(pos);
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (oracle_pos->remaining_state_capacity() == 0)
        return {OracleVerifyStatus::DepthLimit, initial, 0};
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    oracle_pos->do_move(source_move);
    const auto source = records.probe(oracle_pos->board_key(), oracle_pos->hand_of(BLACK),
                                      oracle_pos->hand_of(WHITE));
    if (!source.proof_disproof.is_checkmate_success() || source.pieces_type != RecordBase::PiecesType::Proof)
        return {OracleVerifyStatus::Incomplete, initial, 0};
    pos.do_move(target_move);
    OracleProofVerifier verifier;
    config.source_last_move = source_move;
    auto result = verifier.verify_guided(pos, *oracle_pos, records, node_limit, depth_limit, stop, config);
    pos.undo_move(target_move);
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_BLOCKING_ORACLE_H_INCLUDED
