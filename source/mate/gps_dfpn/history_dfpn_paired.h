// Experimental history-aware paired certificate search.
#ifndef GPS_DFPN_HISTORY_DFPN_PAIRED_H_INCLUDED
#define GPS_DFPN_HISTORY_DFPN_PAIRED_H_INCLUDED

#include "history_dfpn_prototype.h"
#include "history_paired_certificate_verifier.h"

#if defined(GPS_DFPN_REFUTATION_STUDY)
namespace YaneuraOu::Mate::GpsDfpn {

struct HistoryPairedSearchResult {
    HistoryDfpnResult mate, refutation;
    HistoryMateCertificateExport mate_certificate, refutation_certificate;
    HistoryPairedVerificationResult verification;
    std::uint64_t nodes = 0, shorter_nodes = 0;
    int initial_depth = -1, target_depth = -1;
};

// 木の保存上限と検証用の一時領域は探索木のバイト数とは別。試験用。
inline HistoryPairedSearchResult search_history_certificate_pair(
    Position& root, const std::vector<ExactHistoryPosition>& trace, int max_plies,
    std::uint64_t node_limit, std::size_t tree_limit, std::size_t history_limit,
    std::size_t tree_bytes, std::size_t mate_certificate_limit, std::size_t refutation_certificate_limit,
    const std::atomic<bool>* stop = nullptr, void (*after_witness)(void*) = nullptr, void* observer_context = nullptr
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
    , std::size_t certificate_bytes = std::numeric_limits<std::size_t>::max()
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
    ) {
    HistoryPairedSearchResult result;
    result.mate_certificate.max_nodes = mate_certificate_limit;
    result.refutation_certificate.max_nodes = refutation_certificate_limit;
    HistoryDfpnPrototype prototype;
    result.mate = prototype.run(root, trace, max_plies, node_limit, tree_limit, history_limit, stop,
                                false, true, tree_bytes, after_witness, observer_context, &result.mate_certificate
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
                                , certificate_bytes
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
                                , nullptr);
    result.nodes = result.mate.nodes;
    if (result.mate.status != HistoryDfpnStatus::Mate
        || result.mate_certificate.status != HistoryMateCertificateExportStatus::Complete) return result;
    result.initial_depth = history_certificate_candidate_bound(result.mate_certificate.nodes, max_plies, stop);
    result.target_depth = result.initial_depth;
    while (result.target_depth >= 3 && (result.target_depth & 1) && result.nodes < node_limit
           && !(stop && stop->load(std::memory_order_relaxed))) {
        HistoryMateCertificateExport shorter;
        shorter.max_nodes = mate_certificate_limit;
        result.refutation = prototype.run(root, trace, result.target_depth - 2, node_limit - result.nodes,
            tree_limit, history_limit, stop, false, true, tree_bytes, nullptr, nullptr, &shorter
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
            , certificate_bytes
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
            , &result.refutation_certificate);
        result.nodes += result.refutation.nodes;
        if (result.refutation.status != HistoryDfpnStatus::Mate) break;
        result.shorter_nodes += result.refutation.nodes;
        if (!result.refutation.witness.empty() && result.refutation.witness.size() < result.mate.witness.size())
            result.mate.witness = result.refutation.witness;
        const int depth = shorter.status == HistoryMateCertificateExportStatus::Complete
            ? history_certificate_candidate_bound(shorter.nodes, result.target_depth - 2, stop) : -1;
        if (depth < 1 || !(depth & 1) || depth >= result.target_depth) break;
        result.target_depth = depth;
        result.mate_certificate = std::move(shorter);
    }
    const bool one_ply = result.target_depth == 1;
    if (one_ply || (result.refutation.status == HistoryDfpnStatus::RefutedWithinDepth
                    && result.refutation_certificate.status == HistoryMateCertificateExportStatus::Complete)) {
        HistoryPairedCertificateVerifier verifier;
        result.verification = one_ply
            ? verifier.run_one_ply(root, trace, result.mate_certificate.nodes, node_limit - result.nodes, history_limit, stop)
            : verifier.run(root, trace, result.mate_certificate.nodes, result.refutation_certificate.nodes,
                           result.target_depth - 2, node_limit - result.nodes, history_limit, stop);
        result.nodes += result.verification.mate_nodes + result.verification.refutation_nodes;
    }
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // defined(GPS_DFPN_REFUTATION_STUDY)
#endif // GPS_DFPN_HISTORY_DFPN_PAIRED_H_INCLUDED
