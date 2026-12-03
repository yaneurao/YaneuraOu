// Revalidate restricted root bounds against the supplied exact history.
#ifndef GPS_DFPN_RESTRICTED_ROOT_CERTIFICATE_H_INCLUDED
#define GPS_DFPN_RESTRICTED_ROOT_CERTIFICATE_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

#include "restricted_root_bound_study.h"

namespace YaneuraOu::Mate::GpsDfpn {

// This records the chosen first move and one lower-bound defense per checking
// first move. It is not a complete proof tree or an optimal PV; all branches
// must be searched again in the current history before the bound is accepted.
struct RestrictedRootCertificate {
    int plies = 0;
    Move first = Move::none();
    std::vector<MeaningfulRootResponse> responses;
};

enum class RestrictedCertificateStatus { Verified, Unknown, Limit, Stopped, Invalid };

class RestrictedRootCertificateVerifier {
   public:
    RestrictedCertificateStatus run(Position& root, const std::vector<ExactHistoryPosition>& history,
                                    const RestrictedRootCertificate& cert, std::uint64_t node_limit,
                                    std::size_t history_limit, const std::atomic<bool>* stop = nullptr) {
        nodes_ = 0;
        if (stop && stop->load(std::memory_order_relaxed)) return RestrictedCertificateStatus::Stopped;
        if (cert.plies < 3 || !(cert.plies & 1) || !cert.first.is_ok()) return RestrictedCertificateStatus::Invalid;
        const auto before = root.sfen();
        HistorySearchContext path(0, 0);
        if (path.start(root, history, root.side_to_move(), history_limit, static_cast<std::size_t>(cert.plies) + 1)
            != HistoryStatus::Ready) return RestrictedCertificateStatus::Unknown;
        if (!node_limit) return RestrictedCertificateStatus::Limit;
        ++nodes_;
        const MoveList<LEGAL_ALL> legal(root);
        std::size_t checks = 0;
        bool firstFound = false;
        for (const Move attack : legal) {
            if (!root.gives_check(attack)) continue;
            ++checks;
            if (attack == cert.first) firstFound = true;
            const auto count = std::count_if(cert.responses.begin(), cert.responses.end(),
                                             [attack](const MeaningfulRootResponse& r) { return r.attack == attack; });
            if (count != 1) return RestrictedCertificateStatus::Invalid;
        }
        if (!firstFound || checks != cert.responses.size()) return RestrictedCertificateStatus::Invalid;
        // A first move that immediately reaches the fourth occurrence cannot
        // be established by the conservative upper proof. Check this before
        // re-searching every lower-bound response in the current history.
        root.do_move(cert.first);
        const auto firstStatus = path.enter(root);
        const bool left = firstStatus != HistoryStatus::Ready || path.leave(root);
        root.undo_move(cert.first);
        if (!left || root.sfen() != before) return RestrictedCertificateStatus::Invalid;
        if (firstStatus != HistoryStatus::Ready) return RestrictedCertificateStatus::Unknown;
        auto childHistory = history;
        for (const auto& response : cert.responses) {
            if (stop && stop->load(std::memory_order_relaxed)) return RestrictedCertificateStatus::Stopped;
            root.do_move(response.attack);
            const auto entered = path.enter(root);
            auto result = MeaningfulLowerStatus::Unknown;
            if (entered == HistoryStatus::Ready) {
                const MoveList<LEGAL_ALL> defenses(root);
                if (std::find(defenses.begin(), defenses.end(), response.defense) == defenses.end()) {
                    path.leave(root);
                    result = MeaningfulLowerStatus::Invalid;
                } else {
                    childHistory.emplace_back(root);
                    MeaningfulLowerBoundStudy lower;
                    result = lower.run(root, childHistory, cert.plies - 3, node_limit - nodes_,
                                       history_limit, stop, response.defense);
                    nodes_ += lower.nodes_searched();
                    if (result == MeaningfulLowerStatus::Proven && lower.witness() != response.defense)
                        result = MeaningfulLowerStatus::Invalid;
                    childHistory.pop_back();
                    if (!path.leave(root)) result = MeaningfulLowerStatus::Invalid;
                }
            }
            root.undo_move(response.attack);
            if (result == MeaningfulLowerStatus::Stopped) return RestrictedCertificateStatus::Stopped;
            if (result == MeaningfulLowerStatus::Limit) return RestrictedCertificateStatus::Limit;
            if (result == MeaningfulLowerStatus::Invalid) return RestrictedCertificateStatus::Invalid;
            if (result != MeaningfulLowerStatus::Proven) return RestrictedCertificateStatus::Unknown;
        }
        if (nodes_ >= node_limit) return RestrictedCertificateStatus::Limit;
        RecursiveZeroPrefixStudy upper;
        const auto upperStatus = upper.run(root, history, root.side_to_move(), cert.plies,
                                           node_limit - nodes_, history_limit, stop, cert.first);
        nodes_ += upper.nodes_searched();
        ExactRepetitionHistory restored;
        if (root.sfen() != before || restored.start(root, history, history_limit, 0) != HistoryStatus::Ready)
            return RestrictedCertificateStatus::Invalid;
        if (upperStatus == ZeroPrefixStatus::Stopped) return RestrictedCertificateStatus::Stopped;
        if (upperStatus == ZeroPrefixStatus::Limit) return RestrictedCertificateStatus::Limit;
        if (upperStatus == ZeroPrefixStatus::Invalid) return RestrictedCertificateStatus::Invalid;
        if (upperStatus != ZeroPrefixStatus::MateWithinBound || upper.proven_root_move() != cert.first)
            return RestrictedCertificateStatus::Unknown;
        return RestrictedCertificateStatus::Verified;
    }
    std::uint64_t nodes_searched() const { return nodes_; }

   private:
    std::uint64_t nodes_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_RESTRICTED_ROOT_CERTIFICATE_H_INCLUDED
