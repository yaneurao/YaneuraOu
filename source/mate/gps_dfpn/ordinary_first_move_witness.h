// Experimental full legal witness for a previously proven first move.
#ifndef GPS_DFPN_ORDINARY_FIRST_MOVE_WITNESS_H_INCLUDED
#define GPS_DFPN_ORDINARY_FIRST_MOVE_WITNESS_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "history_bounded_proof.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class OrdinaryWitnessStatus { Complete, Unknown, Limit, Stopped, Invalid };

struct OrdinaryWitnessResult {
    OrdinaryWitnessStatus status = OrdinaryWitnessStatus::Unknown;
    std::vector<Move> moves;
    std::uint64_t nodes = 0;
};

// Returns a legal full-mate witness beginning with first, only if full-width
// history-aware ordinary search proves it. The line is not advertised as an
// optimal tsume-shogi line. Failure does not invalidate the previously proven
// first move. A different mating first move must never be substituted.
inline OrdinaryWitnessResult ordinary_first_move_witness(
    Position& root, const std::vector<ExactHistoryPosition>& history, Move first,
    int max_plies, std::uint64_t node_limit, std::size_t history_limit,
    const std::atomic<bool>* stop = nullptr, std::atomic<std::uint64_t>* progress = nullptr) {
    OrdinaryWitnessResult result;
    if (progress) progress->store(0, std::memory_order_relaxed);
    if (stop && stop->load(std::memory_order_relaxed)) { result.status = OrdinaryWitnessStatus::Stopped; return result; }
    if (max_plies <= 0 || !first.is_ok()) { result.status = OrdinaryWitnessStatus::Invalid; return result; }
    const MoveList<LEGAL_ALL> legal(root);
    if (std::find(legal.begin(), legal.end(), first) == legal.end() || !root.gives_check(first)) {
        result.status = OrdinaryWitnessStatus::Invalid;
        return result;
    }
    const auto before = root.sfen();
    HistoryBoundedProof proof;
    auto line = proof.run(root, max_plies,
                          node_limit ? node_limit : std::numeric_limits<std::uint64_t>::max(),
                          history_limit, stop, &history, false, progress, first, nullptr, true, nullptr, nullptr
#if defined(GPS_DFPN_RESERVE_STUDY)
                          , NO_PIECE_TYPE
#endif // defined(GPS_DFPN_RESERVE_STUDY)
                          , true);
    result.nodes = proof.nodes_searched();
    ExactRepetitionHistory validation;
    if (root.sfen() != before || validation.start(root, history, history_limit, 0) != HistoryStatus::Ready) {
        result.status = OrdinaryWitnessStatus::Invalid;
        return result;
    }
    if (line.status == ProofLineStatus::Complete && !line.moves.empty() && line.moves.front() == first) {
        result.status = OrdinaryWitnessStatus::Complete;
        result.moves = std::move(line.moves);
    } else if (line.status == ProofLineStatus::NodeLimit) result.status = OrdinaryWitnessStatus::Limit;
    else if (line.status == ProofLineStatus::Stopped) result.status = OrdinaryWitnessStatus::Stopped;
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_ORDINARY_FIRST_MOVE_WITNESS_H_INCLUDED
