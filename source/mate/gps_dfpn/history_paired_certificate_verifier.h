// Experimental verification and reconstruction of an optimal line.
#ifndef GPS_DFPN_HISTORY_PAIRED_CERTIFICATE_VERIFIER_H_INCLUDED
#define GPS_DFPN_HISTORY_PAIRED_CERTIFICATE_VERIFIER_H_INCLUDED

#include "history_paired_certificate_line.h"
#include "history_refutation_certificate.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct HistoryPairedVerificationResult {
    HistoryMateCertificateStatus mate_status = HistoryMateCertificateStatus::NodeLimit;
    HistoryMateCertificateStatus refutation_status = HistoryMateCertificateStatus::NodeLimit;
    PairedLineStatus line_status = PairedLineStatus::Invalid;
    std::uint64_t mate_nodes = 0, refutation_nodes = 0;
    std::vector<Move> line;
};

// 両方の木を同じ局面・履歴で検証してから手順を復元する。
// node_limit は検証だけに使える残りノード数で、0は無制限ではない。
// 同時に複数回 run せず、進捗リセットは実行していないときに行う。
class HistoryPairedCertificateVerifier {
   public:
    // 1手詰めは、それより短い攻方の着手がないため反証木を必要としない。
    HistoryPairedVerificationResult run_one_ply(
    Position& root, const std::vector<ExactHistoryPosition>& trace,
    const std::vector<HistoryMateCertificateNode>& mate, std::uint64_t node_limit,
    std::size_t history_limit, const std::atomic<bool>* stop = nullptr) {
        return run_one_ply_view(root, trace, HistoryMateCertificateVectorView{mate}, node_limit, history_limit, stop);
    }

    template<typename MateView>
    HistoryPairedVerificationResult run_one_ply_view(
    Position& root, const std::vector<ExactHistoryPosition>& trace,
    const MateView& mate, std::uint64_t node_limit,
    std::size_t history_limit, const std::atomic<bool>* stop = nullptr) {
        begin_stage(0, false);
        HistoryPairedVerificationResult result;
        if (stop && stop->load(std::memory_order_relaxed)) {
            result.mate_status = HistoryMateCertificateStatus::Stopped;
            result.line_status = PairedLineStatus::Stopped;
            return result;
        }
        if (!node_limit) return result;
        result.mate_status = mate_verifier_.run_view(root, trace, mate, 1, node_limit, history_limit, stop);
        result.mate_nodes = mate_verifier_.nodes_searched();
        if (result.mate_status == HistoryMateCertificateStatus::Stopped) {
            result.line_status = PairedLineStatus::Stopped;
            return result;
        }
        if (result.mate_status != HistoryMateCertificateStatus::Verified || mate_verifier_.mate_bound() != 1
            || mate.size() != 2 || mate.child_count(0) != 1 || mate.child(0, 0) != 1) return result;
        if (stop && stop->load(std::memory_order_relaxed)) {
            result.line_status = PairedLineStatus::Stopped;
            return result;
        }
        result.line.push_back(mate.move(mate.child(0, 0)));
        result.line_status = PairedLineStatus::Complete;
        return result;
    }

    HistoryPairedVerificationResult run(
    Position& root, const std::vector<ExactHistoryPosition>& trace,
    const std::vector<HistoryMateCertificateNode>& mate,
    const std::vector<HistoryMateCertificateNode>& refutation,
    int refuted_plies, std::uint64_t node_limit, std::size_t history_limit,
    const std::atomic<bool>* stop = nullptr) {
        return run_view(root, trace, HistoryMateCertificateVectorView{mate},
                        HistoryMateCertificateVectorView{refutation}, refuted_plies, node_limit, history_limit, stop);
    }

    template<typename MateView, typename RefutationView>
    HistoryPairedVerificationResult run_view(
    Position& root, const std::vector<ExactHistoryPosition>& trace,
    const MateView& mate, const RefutationView& refutation,
    int refuted_plies, std::uint64_t node_limit, std::size_t history_limit,
    const std::atomic<bool>* stop = nullptr, const RefutationVisitedScratch* visited = nullptr) {
    begin_stage(0, false);
    HistoryPairedVerificationResult result;
    if (stop && stop->load(std::memory_order_relaxed)) {
        result.mate_status = HistoryMateCertificateStatus::Stopped;
        result.line_status = PairedLineStatus::Stopped;
        return result;
    }
    if (refuted_plies < 1 || !(refuted_plies & 1)
        || refuted_plies > std::numeric_limits<int>::max() - 2) {
        result.mate_status = HistoryMateCertificateStatus::Invalid;
        return result;
    }
    if (!node_limit) return result;
    result.mate_status = mate_verifier_.run_view(root, trace, mate, refuted_plies + 2,
                                           node_limit, history_limit, stop);
    result.mate_nodes = mate_verifier_.nodes_searched();
    if (result.mate_status == HistoryMateCertificateStatus::Stopped)
        result.line_status = PairedLineStatus::Stopped;
    if (result.mate_status != HistoryMateCertificateStatus::Verified
        || mate_verifier_.mate_bound() > refuted_plies + 2 || result.mate_nodes == node_limit)
        return result;
    begin_stage(result.mate_nodes, true);
    result.refutation_status = visited
        ? refutation_verifier_.run_view_bounded(root, trace, refutation, refuted_plies,
            node_limit - result.mate_nodes, history_limit, visited->data, visited->size, stop)
        : refutation_verifier_.run_view(root, trace, refutation, refuted_plies,
            node_limit - result.mate_nodes, history_limit, stop);
    result.refutation_nodes = refutation_verifier_.nodes_searched();
    if (result.refutation_status == HistoryMateCertificateStatus::Stopped)
        result.line_status = PairedLineStatus::Stopped;
    if (result.refutation_status == HistoryMateCertificateStatus::Verified)
        result.line_status = combine_verified_history_certificate_views(mate, refutation, refuted_plies, result.line, stop);
    return result;
    }

    std::uint64_t nodes_searched() const {
        for (;;) {
            const auto before = sequence_.load(std::memory_order_acquire);
            if (before & 1) continue;
            const auto base = completed_.load(std::memory_order_relaxed);
            const bool refutation = refutation_stage_.load(std::memory_order_relaxed);
            const auto current = refutation ? refutation_verifier_.nodes_searched() : mate_verifier_.nodes_searched();
            if (before == sequence_.load(std::memory_order_acquire)) return base + current;
        }
    }
    void reset_progress() { begin_stage(0, false); }

   private:
    void begin_stage(std::uint64_t base, bool refutation) {
        sequence_.fetch_add(1, std::memory_order_acq_rel);
        if (refutation) refutation_verifier_.reset_progress();
        else mate_verifier_.reset_progress();
        completed_.store(base, std::memory_order_relaxed);
        refutation_stage_.store(refutation, std::memory_order_relaxed);
        sequence_.fetch_add(1, std::memory_order_release);
    }
    HistoryMateCertificateVerifier mate_verifier_;
    HistoryRefutationCertificateVerifier refutation_verifier_;
    std::atomic<std::uint64_t> completed_{0}, sequence_{0};
    std::atomic<bool> refutation_stage_{false};
};

inline HistoryPairedVerificationResult verify_history_certificate_pair(
    Position& root, const std::vector<ExactHistoryPosition>& trace,
    const std::vector<HistoryMateCertificateNode>& mate,
    const std::vector<HistoryMateCertificateNode>& refutation,
    int refuted_plies, std::uint64_t node_limit, std::size_t history_limit,
    const std::atomic<bool>* stop = nullptr) {
    HistoryPairedCertificateVerifier verifier;
    return verifier.run(root, trace, mate, refutation, refuted_plies, node_limit, history_limit, stop);
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_PAIRED_CERTIFICATE_VERIFIER_H_INCLUDED
