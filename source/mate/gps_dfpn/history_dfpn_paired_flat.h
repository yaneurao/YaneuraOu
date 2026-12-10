// Experimental paired search using caller-owned bounded certificate storage.
#ifndef GPS_DFPN_HISTORY_DFPN_PAIRED_FLAT_H_INCLUDED
#define GPS_DFPN_HISTORY_DFPN_PAIRED_FLAT_H_INCLUDED

#include "history_dfpn_paired.h"

#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
namespace YaneuraOu::Mate::GpsDfpn {

// arenaは結果より長く生存させる。履歴、探索木、候補深さの一時領域、
// 結果オブジェクト、手順および検証時の履歴はこのarenaの上限に含まれない。
struct HistoryPairedFlatResult {
    HistoryDfpnResult mate, refutation;
    HistoryFlatCertificateExport mate_certificate, refutation_certificate;
    HistoryPairedVerificationResult verification;
    CertificateCandidateStatus candidate_status = CertificateCandidateStatus::Invalid;
    std::uint64_t nodes = 0;
    int initial_depth = -1, target_depth = -1;
};

class HistoryDfpnPairedFlatSearch {
   public:
    HistoryPairedFlatResult run(Position& root, const std::vector<ExactHistoryPosition>& trace, int max_plies,
        std::uint64_t node_limit, std::size_t tree_limit, std::size_t history_limit, std::size_t tree_bytes,
        BoundedArena& arena, std::size_t mate_nodes, std::size_t refutation_nodes, std::size_t candidate_bytes,
        const std::atomic<bool>* stop = nullptr) {
        HistoryPairedFlatResult result;
        result.mate_certificate.arena = result.refutation_certificate.arena = &arena;
        result.mate_certificate.max_nodes = mate_nodes;
        result.refutation_certificate.max_nodes = refutation_nodes;
        result.mate = prototype_.run(root, trace, max_plies, node_limit, tree_limit, history_limit, stop,
            false, true, tree_bytes, nullptr, nullptr, nullptr
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
            , std::numeric_limits<std::size_t>::max()
#endif
            , nullptr, &result.mate_certificate, nullptr);
        result.nodes = result.mate.nodes;
        if (result.mate.status != HistoryDfpnStatus::Mate
            || result.mate_certificate.status != HistoryFlatCertificateStatus::Complete) return result;
        auto candidate = bounded_certificate_candidate_view(*result.mate_certificate.tree, max_plies, candidate_bytes, stop);
        result.candidate_status = candidate.status;
        result.initial_depth = result.target_depth = candidate.depth;
        while (result.target_depth >= 3 && (result.target_depth & 1) && result.nodes < node_limit
               && !(stop && stop->load(std::memory_order_relaxed))) {
            HistoryFlatCertificateExport shorter{&arena, mate_nodes};
            result.refutation = prototype_.run(root, trace, result.target_depth - 2, node_limit - result.nodes,
                tree_limit, history_limit, stop, false, true, tree_bytes, nullptr, nullptr, nullptr
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
                , std::numeric_limits<std::size_t>::max()
#endif
                , nullptr, &shorter, &result.refutation_certificate);
            result.nodes += result.refutation.nodes;
            if (result.refutation.status != HistoryDfpnStatus::Mate) break;
            if (!result.refutation.witness.empty() && result.refutation.witness.size() < result.mate.witness.size())
                result.mate.witness = result.refutation.witness;
            candidate = shorter.status == HistoryFlatCertificateStatus::Complete
                ? bounded_certificate_candidate_view(*shorter.tree, result.target_depth - 2, candidate_bytes, stop)
                : CertificateCandidateResult{};
            result.candidate_status = candidate.status;
            if (candidate.depth < 1 || !(candidate.depth & 1) || candidate.depth >= result.target_depth) break;
            result.target_depth = candidate.depth;
            result.mate_certificate = std::move(shorter);
        }
        if (result.target_depth == 1) {
            result.verification = verifier_.run_one_ply_view(root, trace, *result.mate_certificate.tree,
                node_limit - result.nodes, history_limit, stop);
        } else if (result.refutation.status == HistoryDfpnStatus::RefutedWithinDepth
                   && result.refutation_certificate.status == HistoryFlatCertificateStatus::Complete) {
            auto* visited = static_cast<std::uint8_t*>(arena.allocate(result.refutation_certificate.tree->size()));
            const RefutationVisitedScratch scratch{visited, visited ? result.refutation_certificate.tree->size() : 0};
            result.verification = verifier_.run_view(root, trace, *result.mate_certificate.tree,
                *result.refutation_certificate.tree, result.target_depth - 2, node_limit - result.nodes,
                history_limit, stop, &scratch);
            arena.release(visited);
        }
        result.nodes += result.verification.mate_nodes + result.verification.refutation_nodes;
        return result;
    }

   private:
    HistoryDfpnPrototype prototype_;
    HistoryPairedCertificateVerifier verifier_;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
#endif // GPS_DFPN_HISTORY_DFPN_PAIRED_FLAT_H_INCLUDED
