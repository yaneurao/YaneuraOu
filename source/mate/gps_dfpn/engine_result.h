// Result validation for a future GPS df-pn engine integration.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_ENGINE_RESULT_H_INCLUDED
#define GPS_DFPN_ENGINE_RESULT_H_INCLUDED

#include <atomic>
#include <cstddef>
#include <vector>

#include "experimental_solver.h"
#include "oracle_adjust.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class EngineResultStatus { Mate, NoMate, Unknown, Stopped };
struct EngineResult {
    EngineResultStatus status = EngineResultStatus::Unknown;
    std::vector<Move> line;
};

// 研究用の未検証結果。局面表の証明は別手順の循環に依存する場合があるため、
// エンジンの返答には使わない。詰みは呼び出し元で現在の根から全応手を含む
// 証明を復元し、make_engine_resultで返却手順の合法性を確認する。
inline EngineResult make_unverified_engine_move_only_result(const Position& pos, const ExperimentalResult& search,
                                                 const std::atomic<bool>* stop = nullptr) {
    if ((stop && stop->load(std::memory_order_relaxed)) || search.status == ExperimentalStatus::Stopped)
        return {EngineResultStatus::Stopped, {}};
    if (search.status != ExperimentalStatus::Complete || pos.square<KING>(~pos.side_to_move()) == SQ_NB)
        return {};
    const auto value = search.record.proof_disproof;
    if (value == ProofDisproof::no_checkmate() || value == ProofDisproof::pawn_checkmate())
        return {EngineResultStatus::NoMate, {}};
    const Move move = search.record.best_move;
    if (!value.is_checkmate_success() || !well_formed_oracle_move(move)
        || type_of(pos.piece_on(move.to_sq())) == KING || !pos.pseudo_legal(move, true)
        || !pos.legal(move) || !pos.gives_check(move))
        return {};
    if (stop && stop->load(std::memory_order_relaxed))
        return {EngineResultStatus::Stopped, {}};
    return {EngineResultStatus::Mate, {move}};
}

// USIへ渡す前の安全側の結果変換。詰み手順は対象局面で最後まで検査する。
// 循環や詳細不明の特殊結果は不詰と断定せず、手順不足の詰みもUnknownにする。
// 入力局面は元に戻す。オラクル証明や詰み探索自体の正しさを再検証するものではない。
inline EngineResult make_engine_result(Position& pos, const ExperimentalResult& search,
                                       const std::atomic<bool>* stop = nullptr) {
    const auto stopped = [&] { return stop && stop->load(std::memory_order_relaxed); };
    if (stopped() || search.status == ExperimentalStatus::Stopped
        || (search.status == ExperimentalStatus::Complete && search.line.status == ProofLineStatus::Stopped))
        return {EngineResultStatus::Stopped, {}};
    if (search.status != ExperimentalStatus::Complete)
        return {};
    if (pos.square<KING>(~pos.side_to_move()) == SQ_NB)
        return {};
    const auto value = search.record.proof_disproof;
    if (value == ProofDisproof::no_checkmate() || value == ProofDisproof::pawn_checkmate())
        return {EngineResultStatus::NoMate, {}};
    if (!value.is_checkmate_success() || search.line.status != ProofLineStatus::Complete
        || search.line.moves.empty())
        return {};

    const Color attack = pos.side_to_move();
    std::size_t applied = 0;
    bool valid = true;
    for (Move move : search.line.moves)
    {
        if (stopped())
        {
            valid = false;
            break;
        }
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (pos.remaining_state_capacity() == 0)
        {
            valid = false;
            break;
        }
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (!well_formed_oracle_move(move) || type_of(pos.piece_on(move.to_sq())) == KING
            || !pos.pseudo_legal(move, true) || !pos.legal(move)
            || (pos.side_to_move() == attack && !pos.gives_check(move)))
        {
            valid = false;
            break;
        }
        pos.do_move(move);
        ++applied;
    }
    if (valid && !stopped())
        valid = pos.side_to_move() != attack && pos.checkers() && MoveList<LEGAL_ALL>(pos).size() == 0;
    while (applied)
        pos.undo_move(search.line.moves[--applied]);
    if (stopped())
        return {EngineResultStatus::Stopped, {}};
    return valid ? EngineResult{EngineResultStatus::Mate, search.line.moves} : EngineResult{};
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_ENGINE_RESULT_H_INCLUDED
