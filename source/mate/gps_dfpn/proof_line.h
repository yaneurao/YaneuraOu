// Proof-line reconstruction for the experimental GPS df-pn port.
// Based on OpenShogiLib std/osl/checkmate/proofTreeDepthDfpn.cc.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PROOF_LINE_H_INCLUDED
#define GPS_DFPN_PROOF_LINE_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>
#include <vector>

#include "../../movegen.h"
#include "../../position.h"
#include "record_table.h"
#include "oracle_adjust.h"
#include "short_mate.h"
#if defined(USE_MATE_1PLY)
#include "../mate.h"
#endif // defined(USE_MATE_1PLY)

namespace YaneuraOu::Mate::GpsDfpn {

enum class ProofLineStatus { NotMate, Complete, MissingProof, InvalidMove, PlyLimit, NodeLimit, Cycle, Stopped, HistoryUnsupported };
struct ProofLine {
    ProofLineStatus status = ProofLineStatus::NotMate;
    std::vector<Move> moves;
};

// 手順復元で同じ選択を繰り返すか調べるための状態。
struct ProofLineVisit {
    HASH_KEY board;
    Hand black, white;
    Move best_move;

    bool operator==(const ProofLineVisit& other) const {
        return board == other.board && black == other.black && white == other.white && best_move == other.best_move;
    }
};

inline ProofLineVisit proof_line_visit(const Position& pos, const Record& record) {
    return {pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE), record.best_move};
}

// 表の証明がない攻方局面を、既存の1手詰め検出と全合法応手で確かめる。
inline Move proof_line_mate_in_one(Position& pos) {
#if defined(USE_MATE_1PLY)
    if (pos.checkers() || pos.square<KING>(pos.side_to_move()) == SQ_NB
        || pos.square<KING>(~pos.side_to_move()) == SQ_NB)
        return Move::none();
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    if (pos.remaining_state_capacity() == 0)
        return Move::none();
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
    const Move mate = Mate::mate_1ply(pos);
    if (!mate.is_ok() || !pos.pseudo_legal(mate, true) || !pos.legal(mate) || !pos.gives_check(mate))
        return Move::none();
    pos.do_move(mate);
    const bool verified = pos.checkers() && MoveList<LEGAL_ALL>(pos).size() == 0;
    pos.undo_move(mate);
    return verified ? mate : Move::none();
#else
    (void) pos;
    return Move::none();
#endif // defined(USE_MATE_1PLY)
}

// 証明済みの局面をたどる簡易版。受方は表に詰みと記録された合法応手を選ぶ。
// OSLの最長手順を求める処理や証明オラクルは未移植。取り出せない場合は
// 不完全な読み筋として返し、詰みまで到達した場合だけCompleteにする。
// 同じ局面と記録された指し手を再訪したらCycleで打ち切る。
// 呼び出し前後で局面は同じ状態になる。
inline ProofLine reconstruct_proof_line(Position& pos, const RecordTable& records,
                                        const Record& root, int max_plies,
                                        const std::atomic<bool>* stop = nullptr) {
    ProofLine line;
    if (!root.proof_disproof.is_checkmate_success())
        return line;
    if (max_plies < 0)
    {
        line.status = ProofLineStatus::PlyLimit;
        return line;
    }
    const Color attack = pos.side_to_move();
    Record current = root;
    std::vector<ProofLineVisit> visited;
    line.status = ProofLineStatus::MissingProof;
    while (true)
    {
        if (stop && stop->load(std::memory_order_relaxed))
        {
            line.status = ProofLineStatus::Stopped;
            break;
        }
        if (pos.square<KING>(~attack) == SQ_NB)
        {
            line.status = ProofLineStatus::InvalidMove;
            break;
        }
        if (pos.side_to_move() != attack && pos.checkers() && MoveList<LEGAL_ALL>(pos).size() == 0)
        {
            line.status = ProofLineStatus::Complete;
            break;
        }
        if (line.moves.size() >= std::size_t(max_plies))
        {
            line.status = ProofLineStatus::PlyLimit;
            break;
        }
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (pos.remaining_state_capacity() == 0)
        {
            line.status = ProofLineStatus::PlyLimit;
            break;
        }
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        // 受方の応手選択は表、攻方の指し手はcurrentにも依存する。
        // 根に渡された記録が表と異なることもあるため、指し手も含めて比較する。
        const auto visit = proof_line_visit(pos, current);
        if (std::find(visited.begin(), visited.end(), visit) != visited.end())
        {
            line.status = ProofLineStatus::Cycle;
            break;
        }
        visited.push_back(visit);
        Move move = Move::none();
        Move verified_reply = Move::none();
        if (pos.side_to_move() == attack)
        {
            move = current.best_move;
            if (!well_formed_oracle_move(move) || type_of(pos.piece_on(move.to_sq())) == KING
                || !pos.pseudo_legal(move, true) || !pos.legal(move) || !pos.gives_check(move))
            {
                const bool had_move = move.is_ok();
                move = proof_line_mate_in_one(pos);
                if (!move.is_ok())
                {
                    const auto full = find_one_ply_mate(pos, std::numeric_limits<std::uint64_t>::max(), stop);
                    if (full.status == ShortMateStatus::Stopped)
                    {
                        line.status = ProofLineStatus::Stopped;
                        break;
                    }
                    if (full.status == ShortMateStatus::Found)
                        move = full.record.best_move;
                }
                if (!move.is_ok())
                {
                    line.status = had_move ? ProofLineStatus::InvalidMove : ProofLineStatus::MissingProof;
                    break;
                }
            }
        }
        else
        {
            if (!pos.checkers())
            {
                line.status = ProofLineStatus::InvalidMove;
                break;
            }
            for (Move candidate : MoveList<LEGAL_ALL>(pos))
            {
                if (stop && stop->load(std::memory_order_relaxed))
                {
                    line.status = ProofLineStatus::Stopped;
                    break;
                }
                pos.do_move(candidate);
                const auto child = records.probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
                Move reply = child.proof_disproof.is_checkmate_success() ? Move::none()
                                                                          : proof_line_mate_in_one(pos);
                bool interrupted = false;
                if (!child.proof_disproof.is_checkmate_success() && !reply.is_ok())
                {
                    const auto full = find_one_ply_mate(pos, std::numeric_limits<std::uint64_t>::max(), stop);
                    interrupted = full.status == ShortMateStatus::Stopped;
                    if (full.status == ShortMateStatus::Found)
                        reply = full.record.best_move;
                }
                pos.undo_move(candidate);
                if (interrupted)
                {
                    line.status = ProofLineStatus::Stopped;
                    break;
                }
                if (child.proof_disproof.is_checkmate_success() || reply.is_ok())
                {
                    move = candidate;
                    verified_reply = reply;
                    break;
                }
            }
            if (!move.is_ok())
                break;
        }
        pos.do_move(move);
        line.moves.push_back(move);
        current = records.probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (verified_reply.is_ok())
        {
            current.proof_disproof = ProofDisproof::checkmate();
            current.best_move = verified_reply;
        }
        if (!current.proof_disproof.is_checkmate_success()
            && (pos.side_to_move() == attack || !pos.checkers()))
            break;
    }
    for (auto it = line.moves.rbegin(); it != line.moves.rend(); ++it)
        pos.undo_move(*it);
    return line;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PROOF_LINE_H_INCLUDED
