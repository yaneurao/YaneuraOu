// Experimental history-aware paired certificate search.
#ifndef GPS_DFPN_HISTORY_DFPN_PAIRED_H_INCLUDED
#define GPS_DFPN_HISTORY_DFPN_PAIRED_H_INCLUDED

#include "history_dfpn_prototype.h"
#include "history_paired_certificate_verifier.h"
#include "bounded_certificate_candidate.h"

#if defined(GPS_DFPN_REFUTATION_STUDY)
namespace YaneuraOu::Mate::GpsDfpn {

struct HistoryPairedSearchResult {
    HistoryDfpnResult mate, refutation;
    HistoryMateCertificateExport mate_certificate, refutation_certificate;
    HistoryPairedVerificationResult verification;
    std::uint64_t nodes = 0, shorter_nodes = 0;
    int initial_depth = -1, target_depth = -1;
    CertificateCandidateStatus candidate_status = CertificateCandidateStatus::Invalid;
#if defined(GPS_DFPN_CERTIFICATE_STUDY)
    // 初回の詰み探索と最後の短手数探索の統計。複数回の短手数探索を合算しない。
    HistoryDfpnPrototype::CertificateStudyStats mate_study, refutation_study;
#endif
};

// 木の保存上限と検証用の一時領域は探索木のバイト数とは別。試験用。
// 同時に複数回runせず、明示リセットは実行していないときに行う。
class HistoryDfpnPairedSearch {
   public:
    HistoryPairedSearchResult run(
    Position& root, const std::vector<ExactHistoryPosition>& trace, int max_plies,
    std::uint64_t node_limit, std::size_t tree_limit, std::size_t history_limit,
    std::size_t tree_bytes, std::size_t mate_certificate_limit, std::size_t refutation_certificate_limit,
    const std::atomic<bool>* stop = nullptr, void (*after_witness)(void*) = nullptr, void* observer_context = nullptr,
    std::size_t candidate_bytes = std::numeric_limits<std::size_t>::max()
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
    , std::size_t certificate_bytes = std::numeric_limits<std::size_t>::max()
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
    ) {
    begin_stage(0, false);
    HistoryPairedSearchResult result;
    result.mate_certificate.max_nodes = mate_certificate_limit;
    result.refutation_certificate.max_nodes = refutation_certificate_limit;
    result.mate = prototype_.run(root, trace, max_plies, node_limit, tree_limit, history_limit, stop,
                                false, true, tree_bytes, after_witness, observer_context, &result.mate_certificate
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
                                , certificate_bytes
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
                                , nullptr);
#if defined(GPS_DFPN_CERTIFICATE_STUDY)
    result.mate_study = prototype_.certificate_study_stats();
#endif
    result.nodes = result.mate.nodes;
    if (result.mate.status != HistoryDfpnStatus::Mate
        || result.mate_certificate.status != HistoryMateCertificateExportStatus::Complete) return result;
    auto candidate = bounded_certificate_candidate(result.mate_certificate.nodes, max_plies, candidate_bytes, stop);
    result.candidate_status = candidate.status;
    result.initial_depth = candidate.depth;
    result.target_depth = result.initial_depth;
    while (result.target_depth >= 3 && (result.target_depth & 1) && result.nodes < node_limit
           && !(stop && stop->load(std::memory_order_relaxed))) {
        HistoryMateCertificateExport shorter;
        shorter.max_nodes = mate_certificate_limit;
        begin_stage(result.nodes, false);
        result.refutation = prototype_.run(root, trace, result.target_depth - 2, node_limit - result.nodes,
            tree_limit, history_limit, stop, false, true, tree_bytes, nullptr, nullptr, &shorter
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
            , certificate_bytes
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
            , &result.refutation_certificate);
#if defined(GPS_DFPN_CERTIFICATE_STUDY)
        result.refutation_study = prototype_.certificate_study_stats();
#endif
        result.nodes += result.refutation.nodes;
        if (result.refutation.status != HistoryDfpnStatus::Mate) break;
        result.shorter_nodes += result.refutation.nodes;
        if (!result.refutation.witness.empty() && result.refutation.witness.size() < result.mate.witness.size())
            result.mate.witness = result.refutation.witness;
        candidate = shorter.status == HistoryMateCertificateExportStatus::Complete
            ? bounded_certificate_candidate(shorter.nodes, result.target_depth - 2, candidate_bytes, stop)
            : CertificateCandidateResult{};
        result.candidate_status = candidate.status;
        const int depth = candidate.depth;
        if (depth < 1 || !(depth & 1) || depth >= result.target_depth) break;
        result.target_depth = depth;
        result.mate_certificate = std::move(shorter);
    }
    const bool one_ply = result.target_depth == 1;
    if (one_ply || (result.refutation.status == HistoryDfpnStatus::RefutedWithinDepth
                    && result.refutation_certificate.status == HistoryMateCertificateExportStatus::Complete)) {
        begin_stage(result.nodes, true);
        result.verification = one_ply
            ? verifier_.run_one_ply(root, trace, result.mate_certificate.nodes, node_limit - result.nodes, history_limit, stop)
            : verifier_.run(root, trace, result.mate_certificate.nodes, result.refutation_certificate.nodes,
                           result.target_depth - 2, node_limit - result.nodes, history_limit, stop);
        result.nodes += result.verification.mate_nodes + result.verification.refutation_nodes;
    }
    return result;
    }

    std::uint64_t nodes_searched() const {
        for (;;) {
            const auto before = sequence_.load(std::memory_order_acquire);
            if (before & 1) continue;
            const auto base = completed_.load(std::memory_order_relaxed);
            const bool verifying = verification_stage_.load(std::memory_order_relaxed);
            const auto current = verifying ? verifier_.nodes_searched() : prototype_.nodes_searched();
            if (before == sequence_.load(std::memory_order_acquire)) return base + current;
        }
    }
    void reset_progress() { begin_stage(0, false); }

   private:
    void begin_stage(std::uint64_t base, bool verifying) {
        sequence_.fetch_add(1, std::memory_order_acq_rel);
        if (verifying) verifier_.reset_progress();
        else prototype_.reset_progress();
        completed_.store(base, std::memory_order_relaxed);
        verification_stage_.store(verifying, std::memory_order_relaxed);
        sequence_.fetch_add(1, std::memory_order_release);
    }
    HistoryDfpnPrototype prototype_;
    HistoryPairedCertificateVerifier verifier_;
    std::atomic<std::uint64_t> completed_{0}, sequence_{0};
    std::atomic<bool> verification_stage_{false};
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // defined(GPS_DFPN_REFUTATION_STUDY)
#endif // GPS_DFPN_HISTORY_DFPN_PAIRED_H_INCLUDED
