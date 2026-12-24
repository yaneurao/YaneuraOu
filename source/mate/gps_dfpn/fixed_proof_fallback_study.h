// Experimental composition of fixed-witness graph verification and proof traversal.
#ifndef GPS_DFPN_FIXED_PROOF_FALLBACK_STUDY_H_INCLUDED
#define GPS_DFPN_FIXED_PROOF_FALLBACK_STUDY_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <utility>

#include "fixed_proof_dag_study.h"
#include "proof_tree.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct FixedProofFallbackResult {
    ProofLine line;
    std::uint64_t nodes = 0;
    std::uint64_t graph_nodes = 0;
    std::uint64_t graph_reused = 0;
    std::uint64_t cache_hits = 0, descendant_orders = 0, oracle_attempts = 0, oracle_moves = 0;
    FixedDagStatus graph_status = FixedDagStatus::MissingProof;
    bool graph_attempted = false;
    bool fallback_attempted = false;
};

// 研究用。node_limitはグラフと従来復元の合計上限で、0は残り予算なし。
// graph_node_limitはグラフだけの上限。0なら合計予算まで使う。
// 個別上限に達しても合計予算が残れば、従来復元に進む。
// arenaは呼び出し元が用意し、従来復元に移る前にグラフ表を解放する。
// 既存の手順復元と同じく、呼び出し前後で局面を維持する。
template<typename Records, bool TryAlternates = false, bool ExclusiveArena = false>
FixedProofFallbackResult fixed_proof_with_fallback_study(
  Position& pos, const Records& records, const Record& root, int max_plies,
  std::uint64_t node_limit, BoundedArena& arena, const std::atomic<bool>* stop = nullptr,
  ProofTreeConfig config = {}, NodeProgress progress = {}, std::uint64_t graph_node_limit = 0
#if defined(GPS_DFPN_GRAPH_EXPORT_STUDY)
  , FixedDagSink sink = {}
#endif
  ) {
    FixedProofFallbackResult result;
    if (!root.proof_disproof.is_checkmate_success()) return result;
    if (stop && stop->load(std::memory_order_relaxed)) {
        result.line.status = ProofLineStatus::Stopped;
        return result;
    }
    // 厳密な反復判定や最短手順の要求と、固定手グラフの意味を混ぜない。
    if (config.strict_twofold && !config.require_shortest_root && node_limit) {
        FixedProofDagStudy<Records, TryAlternates> graph;
        result.graph_attempted = true;
        const auto graph_limit = graph_node_limit ? std::min(graph_node_limit, node_limit) : node_limit;
        auto proof = graph.template run<ExclusiveArena>(pos, records, root, max_plies, graph_limit, arena, stop, progress
#if defined(GPS_DFPN_GRAPH_EXPORT_STUDY)
                               , sink
#endif
                               );
        result.graph_status = proof.status;
        result.graph_nodes = proof.nodes;
        result.graph_reused = proof.reused;
        result.nodes = proof.nodes;
        if (proof.status == FixedDagStatus::Complete) {
            result.line = {ProofLineStatus::Complete, std::move(proof.moves)};
            return result;
        }
        if (proof.status == FixedDagStatus::Stopped) {
            result.line.status = ProofLineStatus::Stopped;
            return result;
        }
        if (result.nodes >= node_limit) {
            result.line.status = ProofLineStatus::NodeLimit;
            return result;
        }
    }
    // 容量不足・循環・証明不足などは残り予算で従来の全応手確認を行う。
    result.fallback_attempted = true;
    BasicProofTreeTraversal<Records, true> traversal;
    result.line = traversal.run(pos, records, root, max_plies, node_limit - result.nodes, stop, config,
                                {progress.value, progress.base + result.nodes});
    result.nodes += traversal.nodes_searched();
    result.cache_hits = traversal.short_mate_cache_hits();
    result.descendant_orders = traversal.descendant_proof_orders();
    result.oracle_attempts = traversal.oracle_attempts();
    result.oracle_moves = traversal.oracle_moves();
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_FIXED_PROOF_FALLBACK_STUDY_H_INCLUDED
