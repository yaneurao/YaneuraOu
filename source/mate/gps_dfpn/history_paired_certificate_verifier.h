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
// node_limit はこの関数の検証だけに使える残りノード数で、0は無制限ではない。
inline HistoryPairedVerificationResult verify_history_certificate_pair(
    Position& root, const std::vector<ExactHistoryPosition>& trace,
    const std::vector<HistoryMateCertificateNode>& mate,
    const std::vector<HistoryMateCertificateNode>& refutation,
    int refuted_plies, std::uint64_t node_limit, std::size_t history_limit,
    const std::atomic<bool>* stop = nullptr) {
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
    HistoryMateCertificateVerifier mate_verifier;
    result.mate_status = mate_verifier.run(root, trace, mate, refuted_plies + 2,
                                           node_limit, history_limit, stop);
    result.mate_nodes = mate_verifier.nodes_searched();
    if (result.mate_status == HistoryMateCertificateStatus::Stopped)
        result.line_status = PairedLineStatus::Stopped;
    if (result.mate_status != HistoryMateCertificateStatus::Verified
        || mate_verifier.mate_bound() > refuted_plies + 2 || result.mate_nodes == node_limit)
        return result;
    HistoryRefutationCertificateVerifier refutation_verifier;
    result.refutation_status = refutation_verifier.run(root, trace, refutation, refuted_plies,
        node_limit - result.mate_nodes, history_limit, stop);
    result.refutation_nodes = refutation_verifier.nodes_searched();
    if (result.refutation_status == HistoryMateCertificateStatus::Stopped)
        result.line_status = PairedLineStatus::Stopped;
    if (result.refutation_status == HistoryMateCertificateStatus::Verified)
        result.line_status = combine_verified_history_certificates(mate, refutation, refuted_plies, result.line, stop);
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_PAIRED_CERTIFICATE_VERIFIER_H_INCLUDED
