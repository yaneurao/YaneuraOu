// Restricted, conservative Kakinoki-style candidate experiment.
#ifndef GPS_DFPN_SIMPLE_FUTILITY_STUDY_H_INCLUDED
#define GPS_DFPN_SIMPLE_FUTILITY_STUDY_H_INCLUDED

#if !defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
#error simple_futility_study.h requires GPS_DFPN_SIMPLE_FUTILITY_STUDY
#endif // !defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)

#include <atomic>
#include <cstdint>
#include <vector>

#include "interposition_baseline.h"
#include "interposition_continuation.h"
#include "four_ply_lower_bound_study.h"
#include "meaningful_lower_bound_study.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class SimpleFutilityStatus { CertifiedRestricted, CertifiedRecursiveVirtual, NotEstablished, Unknown, Limit, Stopped, Invalid };

// Restricted study: the ordinary baseline must be exact. When later
// interpositions are seen, baselines require separate conservative lower
// bounds. The
// returned-piece virtual position must mate under ordinary rules within that
// baseline. Other cases are inconclusive, not proof that a block is useful.
// This supplies no solution line and is not connected to MateConfig or a solver.
class SimpleFutilityStudy {
   public:
    SimpleFutilityStatus run(Position& actual, const std::vector<ExactHistoryPosition>& history,
                             Move defense, bool promote_capture, int baseline_plies,
                             std::uint64_t node_limit, std::size_t history_limit,
                             const std::atomic<bool>* stop = nullptr,
                             bool recursive_virtual_terminal = false) {
        nodes_ = 0;
        nested_seen_ = false;
        four_lower_proven_ = false;
        recursive_lower_baseline_ = 0;
        InterpositionBaseline baseline;
        const auto base = baseline.run(actual, history, baseline_plies, node_limit, history_limit, stop);
        nodes_ = baseline.nodes_searched();
        nested_seen_ = baseline.nested_interposition_seen();
        switch (base) {
        case InterpositionBaselineStatus::NotExactOrdinary: return SimpleFutilityStatus::NotEstablished;
        case InterpositionBaselineStatus::Unknown: return SimpleFutilityStatus::Unknown;
        case InterpositionBaselineStatus::Limit: return SimpleFutilityStatus::Limit;
        case InterpositionBaselineStatus::Stopped: return SimpleFutilityStatus::Stopped;
        case InterpositionBaselineStatus::Invalid: return SimpleFutilityStatus::Invalid;
        case InterpositionBaselineStatus::ExactOrdinary: break;
        }
        if (nested_seen_ && baseline_plies > 2) {
            if (baseline_plies == 4) {
                FourPlyLowerBoundStudy lower;
                const auto status = lower.run(actual, history, node_limit - nodes_, history_limit, stop);
                nodes_ += lower.nodes_searched();
                if (status == FourPlyLowerStatus::Limit) return SimpleFutilityStatus::Limit;
                if (status == FourPlyLowerStatus::Stopped) return SimpleFutilityStatus::Stopped;
                if (status != FourPlyLowerStatus::AtLeastFour) return SimpleFutilityStatus::Unknown;
                four_lower_proven_ = true;
            } else {
                MeaningfulLowerBoundStudy lower;
                const auto status = lower.run(actual, history, baseline_plies - 2, node_limit - nodes_, history_limit, stop);
                nodes_ += lower.nodes_searched();
                if (status == MeaningfulLowerStatus::Limit) return SimpleFutilityStatus::Limit;
                if (status == MeaningfulLowerStatus::Stopped) return SimpleFutilityStatus::Stopped;
                if (status != MeaningfulLowerStatus::Proven) return SimpleFutilityStatus::Unknown;
                recursive_lower_baseline_ = baseline_plies;
            }
        }
        InterpositionContinuation continuation;
        const auto result = continuation.run(actual, history, defense, promote_capture, baseline_plies,
                                              node_limit - nodes_, history_limit, stop, true, false,
                                              recursive_virtual_terminal);
        nodes_ += continuation.nodes_searched();
        switch (result) {
        case InterpositionContinuationStatus::VirtualMateWithinBound: return SimpleFutilityStatus::CertifiedRestricted;
        case InterpositionContinuationStatus::RecursiveTerminalMate: return SimpleFutilityStatus::CertifiedRecursiveVirtual;
        case InterpositionContinuationStatus::NoVirtualProofWithinBound: return SimpleFutilityStatus::NotEstablished;
        case InterpositionContinuationStatus::Limit: return SimpleFutilityStatus::Limit;
        case InterpositionContinuationStatus::Stopped: return SimpleFutilityStatus::Stopped;
        case InterpositionContinuationStatus::Invalid: return SimpleFutilityStatus::Invalid;
        default: return SimpleFutilityStatus::Unknown;
        }
    }
    std::uint64_t nodes_searched() const { return nodes_; }
    bool nested_interposition_seen() const { return nested_seen_; }
    bool four_ply_lower_proven() const { return four_lower_proven_; }
    bool six_ply_lower_proven() const { return recursive_lower_baseline_ == 6; }
    int recursive_lower_baseline() const { return recursive_lower_baseline_; }

   private:
    std::uint64_t nodes_ = 0;
    bool nested_seen_ = false;
    bool four_lower_proven_ = false;
    int recursive_lower_baseline_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_SIMPLE_FUTILITY_STUDY_H_INCLUDED
