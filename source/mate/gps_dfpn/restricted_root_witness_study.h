// Compose restricted root bounds with a separate ordinary mate witness.
#ifndef GPS_DFPN_RESTRICTED_ROOT_WITNESS_STUDY_H_INCLUDED
#define GPS_DFPN_RESTRICTED_ROOT_WITNESS_STUDY_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <vector>

#include "ordinary_first_move_witness.h"
#include "restricted_root_bound_study.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct RestrictedRootWitnessResult {
    RestrictedRootBoundStatus bound = RestrictedRootBoundStatus::Unknown;
    Move first = Move::none();
    std::uint64_t bound_nodes = 0;
    ZeroPrefixSample proof_sample;
    OrdinaryWitnessResult witness;
};

// The bound and the ordinary witness have separate depth limits and share one
// node budget. An incomplete witness does not invalidate the bound. The
// returned witness and optional proof sample are not Kakinoki-optimal lines.
inline RestrictedRootWitnessResult run_restricted_root_witness_study(
    Position& root, const std::vector<ExactHistoryPosition>& history, int bound_plies, int witness_plies,
    std::uint64_t node_limit, std::size_t history_limit, const std::atomic<bool>* stop = nullptr,
    bool include_proof_sample = false) {
    RestrictedRootWitnessResult result;
    if (witness_plies <= 0 || static_cast<std::size_t>(witness_plies) >= Position::MAX_HIST) {
        result.witness.status = OrdinaryWitnessStatus::Invalid;
        return result;
    }
    RestrictedRootBoundStudy bound;
    result.bound = bound.run(root, history, bound_plies, node_limit, history_limit, stop,
                             include_proof_sample ? &result.proof_sample : nullptr);
    result.bound_nodes = bound.nodes_searched();
    if (result.bound != RestrictedRootBoundStatus::Established) return result;
    result.first = bound.first_move();
    if (stop && stop->load(std::memory_order_relaxed)) {
        result.witness.status = OrdinaryWitnessStatus::Stopped;
        return result;
    }
    if (result.bound_nodes >= node_limit) {
        result.witness.status = OrdinaryWitnessStatus::Limit;
        return result;
    }
    result.witness = ordinary_first_move_witness(root, history, result.first, witness_plies,
                                                 node_limit - result.bound_nodes, history_limit, stop);
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_RESTRICTED_ROOT_WITNESS_STUDY_H_INCLUDED
