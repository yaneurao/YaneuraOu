// Experimental full-width proof using validated history or an explicit SFEN root.
#ifndef GPS_DFPN_HISTORY_PROOF_H_INCLUDED
#define GPS_DFPN_HISTORY_PROOF_H_INCLUDED

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>

#include "history_bounded_proof.h"
#include "replay_history.h"

namespace YaneuraOu::Mate::GpsDfpn {

#if defined(USE_MATE_DFPN)
// 履歴再生の共通上限。実際のPositionの容量と探索に必要な空きは別途確認する。
inline constexpr std::size_t ValidatedHistoryLimit = 512;

struct HistoryProofResult {
    ReplayHistoryStatus history = ReplayHistoryStatus::UnsupportedOrigin;
    ProofLine line{ProofLineStatus::HistoryUnsupported, {}};
    std::uint64_t nodes = 0;
    std::uint64_t repetitions_adjudicated = 0;
    bool root_hint_used = false;
    std::vector<Move> best_proven;
};

// 再生と照合を、探索や候補手の取得より先に完了させる。
inline ReplayHistoryStatus prepare_history_proof(
    bool startpos_origin, const std::string& sfen, const std::vector<Move>& moves,
    const Position& source, Position& root, std::size_t history_limit, std::size_t future_states,
    std::vector<ExactHistoryPosition>& trace, const std::atomic<bool>* stop = nullptr,
    bool assume_sfen_root = false) {
    trace.clear();
    if (!startpos_origin && assume_sfen_root)
    {
        if (stop && stop->load(std::memory_order_relaxed)) return ReplayHistoryStatus::Stopped;
        if (moves.size() > history_limit || moves.size() >= Position::MAX_HIST) return ReplayHistoryStatus::Limit;
        if (!root.copy_mate_history_from(source, history_limit, future_states)) return ReplayHistoryStatus::CopyFailure;
        return replay_exact_history(sfen, moves, root, history_limit, trace, stop);
    }
    return prepare_startpos_history(startpos_origin, sfen, moves, source, root, history_limit, future_states, trace, stop);
}

// 試験専用。未確定や制限到達を不詰の証明として扱わない。
// assume_sfen_rootは、初期SFENより前の履歴がないと明示的に仮定する場合に指定する。
inline HistoryProofResult run_history_proof(
    bool startpos_origin, const std::string& sfen, const std::vector<Move>& moves,
    const Position& source, int max_plies, std::uint64_t node_limit,
    std::size_t history_limit, const std::atomic<bool>* stop = nullptr,
    std::atomic<std::uint64_t>* progress = nullptr, bool assume_sfen_root = false,
    Move root_hint = Move::none(), bool stop_at_first_mate = false) {
    HistoryProofResult result;
    if (progress) progress->store(0, std::memory_order_relaxed);
    if (max_plies < 0)
    {
        result.line.status = ProofLineStatus::PlyLimit;
        return result;
    }
    auto root = std::unique_ptr<Position>(new (std::nothrow) Position());
    if (!root)
    {
        result.history = ReplayHistoryStatus::AllocationFailure;
        return result;
    }
    std::vector<ExactHistoryPosition> trace;
    result.history = prepare_history_proof(startpos_origin, sfen, moves, source, *root, history_limit,
                                           static_cast<std::size_t>(max_plies), trace, stop, assume_sfen_root);
    if (result.history != ReplayHistoryStatus::Complete) return result;
    HistoryBoundedProof proof;
    result.line = proof.run(*root, max_plies, node_limit, history_limit, stop, &trace, true, progress, root_hint,
                            &result.best_proven, stop_at_first_mate);
    result.nodes = proof.nodes_searched();
    result.repetitions_adjudicated = proof.repetitions_adjudicated();
    result.root_hint_used = proof.root_hint_used();
    return result;
}
#endif // defined(USE_MATE_DFPN)

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_HISTORY_PROOF_H_INCLUDED
