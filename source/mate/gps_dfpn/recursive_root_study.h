// Experimental replay-validated first-move study, not a solver adapter.
#ifndef GPS_DFPN_RECURSIVE_ROOT_STUDY_H_INCLUDED
#define GPS_DFPN_RECURSIVE_ROOT_STUDY_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "history_proof.h"
#include "ordinary_first_move_witness.h"
#include "recursive_zero_prefix_study.h"

#if defined(USE_MATE_DFPN)
namespace YaneuraOu::Mate::GpsDfpn {

struct RecursiveRootStudyResult {
    ReplayHistoryStatus history = ReplayHistoryStatus::UnsupportedOrigin;
    ZeroPrefixStatus status = ZeroPrefixStatus::Unknown;
    Move first_move = Move::none();
    std::uint64_t nodes = 0;
    std::uint64_t excluded_interpositions = 0;
    bool no_root_checks = false;
};

// The result exposes only a proven first move. It is not a legal full PV or a
// shortest-mate claim. SFEN roots require an explicit assumption that no older
// history is available. No mate or no-mate result is inferred on failure.
inline RecursiveRootStudyResult run_recursive_root_study(
    bool startpos_origin, const std::string& sfen, const std::vector<Move>& moves,
    const Position& source, int max_plies, std::uint64_t node_limit, std::size_t history_limit,
    const std::atomic<bool>* stop = nullptr, bool assume_sfen_root = false,
    bool exclude_zero_interpositions = false
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
    , bool exclude_bounded_interpositions = false, bool recursive_virtual_terminal = false
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
    , Move root_attack = Move::none(), std::atomic<std::uint64_t>* progress = nullptr
    ) {
    RecursiveRootStudyResult result;
    if (progress) progress->store(0, std::memory_order_relaxed);
    if (max_plies <= 0 || static_cast<std::size_t>(max_plies) >= Position::MAX_HIST) {
        result.status = ZeroPrefixStatus::Invalid;
        return result;
    }
    auto root = std::unique_ptr<Position>(new (std::nothrow) Position());
    if (!root) {
        result.history = ReplayHistoryStatus::AllocationFailure;
        return result;
    }
    std::vector<ExactHistoryPosition> history;
    result.history = prepare_history_proof(startpos_origin, sfen, moves, source, *root, history_limit,
                                           static_cast<std::size_t>(max_plies), history, stop, assume_sfen_root);
    if (result.history != ReplayHistoryStatus::Complete) return result;
    const auto root_sfen = root->sfen();
    RecursiveZeroPrefixStudy proof;
    result.status = proof.run(*root, history, root->side_to_move(), max_plies,
                              node_limit ? node_limit : std::numeric_limits<std::uint64_t>::max(),
                              history_limit, stop, root_attack, exclude_zero_interpositions
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                              , exclude_bounded_interpositions, recursive_virtual_terminal, true
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                              , progress
                              );
    result.nodes = proof.nodes_searched();
    result.excluded_interpositions = proof.excluded_interpositions();
    result.no_root_checks = proof.no_root_checks();
    ExactRepetitionHistory restored;
    if (root->sfen() != root_sfen || restored.start(*root, history, history_limit, 0) != HistoryStatus::Ready) {
        result.status = ZeroPrefixStatus::Invalid;
        result.no_root_checks = false;
        return result;
    }
    if (result.status == ZeroPrefixStatus::MateWithinBound) {
        const Move first = proof.proven_root_move();
        if (!first.is_ok() || !root->legal(first) || !root->gives_check(first)) {
            result.status = ZeroPrefixStatus::Invalid;
            return result;
        }
        result.first_move = first;
    }
    return result;
}

// Experimental composition: a proven first move and, independently, an
// ordinary legal mate witness. The witness is neither a Kakinoki-optimal PV
// nor guaranteed to be available within its separate depth bound.
struct RecursiveRootWitnessResult {
    RecursiveRootStudyResult proof;
    ReplayHistoryStatus witness_history = ReplayHistoryStatus::UnsupportedOrigin;
    OrdinaryWitnessResult witness;
};

inline RecursiveRootWitnessResult run_recursive_root_with_ordinary_witness(
    bool startpos_origin, const std::string& sfen, const std::vector<Move>& moves,
    const Position& source, int max_plies, int witness_plies, std::uint64_t node_limit,
    std::size_t history_limit, const std::atomic<bool>* stop = nullptr, bool assume_sfen_root = false,
    Move root_attack = Move::none(), std::atomic<std::uint64_t>* proof_progress = nullptr,
    std::atomic<std::uint64_t>* witness_progress = nullptr, bool exclude_zero_interpositions = false) {
    RecursiveRootWitnessResult result;
    if (proof_progress) proof_progress->store(0, std::memory_order_relaxed);
    if (witness_progress) witness_progress->store(0, std::memory_order_relaxed);
    if (witness_plies <= 0 || static_cast<std::size_t>(witness_plies) >= Position::MAX_HIST) {
        result.witness.status = OrdinaryWitnessStatus::Invalid;
        return result;
    }
    result.proof = run_recursive_root_study(startpos_origin, sfen, moves, source, max_plies, node_limit,
                                            history_limit, stop, assume_sfen_root, exclude_zero_interpositions
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                                            , false, false
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                                            , root_attack, proof_progress);
    if (result.proof.status != ZeroPrefixStatus::MateWithinBound) return result;
    if (stop && stop->load(std::memory_order_relaxed)) {
        result.witness.status = OrdinaryWitnessStatus::Stopped;
        return result;
    }
    if (node_limit && result.proof.nodes >= node_limit) {
        result.witness.status = OrdinaryWitnessStatus::Limit;
        return result;
    }
    auto root = std::unique_ptr<Position>(new (std::nothrow) Position());
    if (!root) {
        result.witness_history = ReplayHistoryStatus::AllocationFailure;
        return result;
    }
    std::vector<ExactHistoryPosition> history;
    result.witness_history = prepare_history_proof(startpos_origin, sfen, moves, source, *root, history_limit,
                                                    static_cast<std::size_t>(witness_plies), history, stop,
                                                    assume_sfen_root);
    if (result.witness_history != ReplayHistoryStatus::Complete) return result;
    result.witness = ordinary_first_move_witness(*root, history, result.proof.first_move, witness_plies,
                                                 node_limit ? node_limit - result.proof.nodes : 0,
                                                 history_limit, stop, witness_progress);
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // defined(USE_MATE_DFPN)
#endif // GPS_DFPN_RECURSIVE_ROOT_STUDY_H_INCLUDED
