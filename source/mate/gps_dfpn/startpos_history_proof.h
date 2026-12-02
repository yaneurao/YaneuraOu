// Experimental full-width proof using a validated USI startpos history.
#ifndef GPS_DFPN_STARTPOS_HISTORY_PROOF_H_INCLUDED
#define GPS_DFPN_STARTPOS_HISTORY_PROOF_H_INCLUDED

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>

#include "history_bounded_proof.h"
#include "replay_history.h"

namespace YaneuraOu::Mate::GpsDfpn {

#if defined(USE_MATE_DFPN)
struct StartposHistoryProofResult {
    ReplayHistoryStatus history = ReplayHistoryStatus::UnsupportedOrigin;
    ProofLine line{ProofLineStatus::HistoryUnsupported, {}};
    std::uint64_t nodes = 0;
    std::uint64_t repetitions_adjudicated = 0;
};

// 試験専用。未確定や制限到達を不詰の証明として扱わない。
inline StartposHistoryProofResult run_startpos_history_proof(
    bool startpos_origin, const std::string& sfen, const std::vector<Move>& moves,
    const Position& source, int max_plies, std::uint64_t node_limit,
    std::size_t history_limit, const std::atomic<bool>* stop = nullptr,
    std::atomic<std::uint64_t>* progress = nullptr) {
    StartposHistoryProofResult result;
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
    result.history = prepare_startpos_history(startpos_origin, sfen, moves, source, *root, history_limit,
                                               static_cast<std::size_t>(max_plies), trace, stop);
    if (result.history != ReplayHistoryStatus::Complete) return result;
    HistoryBoundedProof proof;
    result.line = proof.run(*root, max_plies, node_limit, history_limit, stop, &trace, true, progress);
    result.nodes = proof.nodes_searched();
    result.repetitions_adjudicated = proof.repetitions_adjudicated();
    return result;
}
#endif // defined(USE_MATE_DFPN)

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_STARTPOS_HISTORY_PROOF_H_INCLUDED
