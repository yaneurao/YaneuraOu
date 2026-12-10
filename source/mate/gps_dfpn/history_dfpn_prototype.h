// Short-depth experimental history-aware proof-number search; not the GPS engine solver.
#ifndef GPS_DFPN_HISTORY_DFPN_PROTOTYPE_H_INCLUDED
#define GPS_DFPN_HISTORY_DFPN_PROTOTYPE_H_INCLUDED

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(GPS_DFPN_REUSE_STUDY) || defined(GPS_DFPN_CERTIFICATE_STUDY)
#include <unordered_map>
#endif // defined(GPS_DFPN_REUSE_STUDY) || defined(GPS_DFPN_CERTIFICATE_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_STUDY)
#include <unordered_set>
#include "history_certificate_table.h"
#if defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
#include "bounded_history_certificate_table.h"
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
#include "bounded_certificate_scratch.h"
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
#endif // defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
#endif // defined(GPS_DFPN_CERTIFICATE_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY) && !defined(GPS_DFPN_CERTIFICATE_STUDY)
#error GPS_DFPN_CERTIFICATE_APPLY_STUDY requires GPS_DFPN_CERTIFICATE_STUDY
#endif // defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY) && !defined(GPS_DFPN_CERTIFICATE_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_NODE_PENDING_STUDY) && !defined(GPS_DFPN_CERTIFICATE_STUDY)
#error GPS_DFPN_CERTIFICATE_NODE_PENDING_STUDY requires GPS_DFPN_CERTIFICATE_STUDY
#endif // defined(GPS_DFPN_CERTIFICATE_NODE_PENDING_STUDY) && !defined(GPS_DFPN_CERTIFICATE_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_ADOPT_STUDY) && !defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
#error GPS_DFPN_CERTIFICATE_ADOPT_STUDY requires GPS_DFPN_CERTIFICATE_SCRATCH_STUDY
#endif // defined(GPS_DFPN_CERTIFICATE_ADOPT_STUDY) && !defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY) && (!defined(GPS_DFPN_CERTIFICATE_STORE_CONTEXT_STUDY) || !defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY))
#error GPS_DFPN_CERTIFICATE_SCRATCH_STUDY requires borrowed stores and five-ply certificate studies
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY) && (!defined(GPS_DFPN_CERTIFICATE_STORE_CONTEXT_STUDY) || !defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY))
#if defined(GPS_DFPN_CERTIFICATE_STORE_CONTEXT_STUDY) && !defined(GPS_DFPN_CERTIFICATE_CONTEXT_STUDY)
#error GPS_DFPN_CERTIFICATE_STORE_CONTEXT_STUDY requires GPS_DFPN_CERTIFICATE_CONTEXT_STUDY
#endif // defined(GPS_DFPN_CERTIFICATE_STORE_CONTEXT_STUDY) && !defined(GPS_DFPN_CERTIFICATE_CONTEXT_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_CONTEXT_STUDY) && !defined(GPS_DFPN_CERTIFICATE_DIRECT_STUDY)
#error GPS_DFPN_CERTIFICATE_CONTEXT_STUDY requires GPS_DFPN_CERTIFICATE_DIRECT_STUDY
#endif // defined(GPS_DFPN_CERTIFICATE_CONTEXT_STUDY) && !defined(GPS_DFPN_CERTIFICATE_DIRECT_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_DIRECT_STUDY) && (!defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY) || !defined(GPS_DFPN_CERTIFICATE_THREE_STUDY))
#error GPS_DFPN_CERTIFICATE_DIRECT_STUDY requires bounded and three-ply certificate studies
#endif // defined(GPS_DFPN_CERTIFICATE_DIRECT_STUDY) && (!defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY) || !defined(GPS_DFPN_CERTIFICATE_THREE_STUDY))
#if defined(GPS_DFPN_CERTIFICATE_INDEX_STUDY) && !defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
#error GPS_DFPN_CERTIFICATE_INDEX_STUDY requires GPS_DFPN_CERTIFICATE_BOUNDED_STUDY
#endif // defined(GPS_DFPN_CERTIFICATE_INDEX_STUDY) && !defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY) && !defined(GPS_DFPN_CERTIFICATE_COMPACT_STUDY)
#error GPS_DFPN_CERTIFICATE_BOUNDED_STUDY requires GPS_DFPN_CERTIFICATE_COMPACT_STUDY
#endif // defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY) && !defined(GPS_DFPN_CERTIFICATE_COMPACT_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_COMPACT_STUDY) && !defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY)
#error GPS_DFPN_CERTIFICATE_COMPACT_STUDY requires GPS_DFPN_CERTIFICATE_APPLY_STUDY
#endif // defined(GPS_DFPN_CERTIFICATE_COMPACT_STUDY) && !defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_THREE_STUDY) && !defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY)
#error GPS_DFPN_CERTIFICATE_THREE_STUDY requires GPS_DFPN_CERTIFICATE_APPLY_STUDY
#endif // defined(GPS_DFPN_CERTIFICATE_THREE_STUDY) && !defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY) && !defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
#error GPS_DFPN_CERTIFICATE_FIVE_STUDY requires GPS_DFPN_CERTIFICATE_THREE_STUDY
#endif // defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY) && !defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)

#include "bounded_arena.h"
#include "check_moves.h"
#include "frontier_estimate.h"
#include "history_child_selection.h"
#include "history_search_context.h"
#include "history_mate_certificate.h"
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
#include "bounded_certificate_scratch.h"
#if !defined(GPS_DFPN_REFUTATION_STUDY)
#error GPS_DFPN_FLAT_CERTIFICATE_STUDY requires GPS_DFPN_REFUTATION_STUDY
#endif
#endif
#include "king_liberty.h"
#include "liberty_estimate.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class HistoryDfpnStatus { Mate, RefutedWithinDepth, Unknown, NodeLimit, TreeLimit, MemoryLimit, AllocationFailure, Stopped, Unsupported };
struct HistoryDfpnResult {
    HistoryDfpnStatus status = HistoryDfpnStatus::Unsupported;
    std::uint64_t nodes = 0;
    std::size_t tree_nodes = 0;
    // 詰みの一例。最短手順や玉方の最善応手を保証しない。
    std::vector<Move> witness;
    // 証明木だけで最短性と全応手を確定できた場合に限って設定する。
    bool optimal = false;
    std::vector<Move> optimal_line;
    std::size_t proven_defenses_skipped = 0;
    std::size_t refuted_attacks_skipped = 0;
};

#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
enum class HistoryFlatCertificateStatus { NotAvailable, Complete, NodeLimit, MemoryLimit, Stopped, Invalid };
// arenaは出力より長く生存させる。treeがある場合だけ完全な読み出しビュー。
// treeの管理オブジェクト自体はarena外。探索木・検証時の一時領域もarenaには含まれない。
struct HistoryFlatCertificateExport {
    BoundedArena* arena = nullptr;
    std::size_t max_nodes = 0;
    HistoryFlatCertificateStatus status = HistoryFlatCertificateStatus::NotAvailable;
    std::unique_ptr<BoundedCertificateScratch> tree;
};
#endif

// 検証用。局面表の共有やGPSの枝刈りは行わない。
// 合法な根と、合法手で再生・検証済みのtraceを要求する。制限に達した場合は未確定を返す。
// tree_limitは生成済みの木ノード数、tree_bytesは木の領域の上限。一時領域は含まない。
// refine_optimal指定時は詰み証明の後、残りノードで履歴付き全幅探索による最短性の確認を試みる。
// frontier_testはGPSの自由度による未確定値を使う比較用設定。通常は17手まで。
// 明示的な設定で通常21手、長手数調査ビルドでは31手までを試す。
// after_witnessは詰み証明直後の停止を再現する試験用コールバック。
// certificateは任意の試験用出力。証明木の保存数は探索ノード上限やUSI_Hashとは別。
class HistoryDfpnPrototype {
   public:
#if defined(GPS_DFPN_CERTIFICATE_STUDY)
    // 調査後に参照する。詰みの検索結果には反映しない。
    struct CertificateStudyStats {
        std::size_t probes = 0, hits = 0, different_history = 0, applied = 0, applied_three = 0, applied_five = 0, confirmed = 0, contradicted = 0;
        std::size_t rejected = 0, limited = 0, stored = 0, store_failed = 0;
        std::size_t stored_history_positions = 0, certificates_copied = 0, borrowed_probes = 0, borrowed_stores = 0;
        std::size_t certificate_arena_bytes = 0, tree_arena_bytes = 0, scratch_capacity = 0, scratch_adopted = 0, node_bytes = 0;
        std::size_t hit_1 = 0, hit_3 = 0, hit_5 = 0, hit_long = 0;
        std::size_t partial_optimal_rejections = 0, five_optimal_rejections = 0;
        std::size_t three_tree_limit = 0, three_arena_limit = 0;
        std::size_t five_tree_limit = 0, five_arena_limit = 0;
        std::uint64_t probe_nodes = 0, store_nodes = 0;
    };
    CertificateStudyStats certificate_study_stats() const { return certificate_study_; }
#endif // defined(GPS_DFPN_CERTIFICATE_STUDY)
#if defined(GPS_DFPN_REUSE_STUDY)
    // 調査専用・探索後に参照する。履歴は照合しないため、証明の共有には使えない。
    struct ReuseStudyStats {
        std::size_t unique = 0, repeated = 0, same_depth = 0, collisions = 0, omitted = 0;
    };
    ReuseStudyStats reuse_study_stats() const {
        return {study_seen_.size(), study_repeated_, study_same_depth_, study_collisions_, study_omitted_};
    }
#endif // defined(GPS_DFPN_REUSE_STUDY)
    static constexpr int MaxPlies = 13;
#if defined(GPS_DFPN_LONG_DEPTH_STUDY)
    // 調査専用。通常ビルドの対応上限は変えない。
    static constexpr int FrontierTestMaxPlies = 31;
#else
    static constexpr int FrontierTestMaxPlies = 21;
#endif // defined(GPS_DFPN_LONG_DEPTH_STUDY)
    static constexpr int FrontierTestDefaultPlies = 17;
    HistoryDfpnResult run(Position& root, const std::vector<ExactHistoryPosition>& trace, int max_plies,
                          std::uint64_t node_limit, std::size_t tree_limit,
                          std::size_t history_limit, const std::atomic<bool>* stop = nullptr,
                          bool refine_optimal = false, bool frontier_test = false,
                          std::size_t tree_bytes = std::numeric_limits<std::size_t>::max(),
                          void (*after_witness)(void*) = nullptr, void* observer_context = nullptr,
                          HistoryMateCertificateExport* certificate = nullptr
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
                          , std::size_t certificate_bytes_limit = std::numeric_limits<std::size_t>::max()
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
#if defined(GPS_DFPN_REFUTATION_STUDY)
                          , HistoryMateCertificateExport* refutation = nullptr
#endif // defined(GPS_DFPN_REFUTATION_STUDY)
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
                          , HistoryFlatCertificateExport* flat_mate = nullptr,
                          HistoryFlatCertificateExport* flat_refutation = nullptr
#endif
                          ) {
#if defined(GPS_DFPN_CERTIFICATE_STUDY)
#if !defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
        certificate_table_.clear();
        certificate_stored_histories_.clear();
#endif // !defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
#if !defined(GPS_DFPN_CERTIFICATE_NODE_PENDING_STUDY)
        certificate_pending_.clear();
#endif // !defined(GPS_DFPN_CERTIFICATE_NODE_PENDING_STUDY)
        certificate_study_ = {};
        certificate_study_.node_bytes = sizeof(Node);
#endif // defined(GPS_DFPN_CERTIFICATE_STUDY)
        if (certificate) {
            certificate->nodes.clear();
            certificate->status = HistoryMateCertificateExportStatus::NotAvailable;
        }
#if defined(GPS_DFPN_REFUTATION_STUDY)
        if (refutation) {
            refutation->nodes.clear();
            refutation->status = HistoryMateCertificateExportStatus::NotAvailable;
        }
#endif // defined(GPS_DFPN_REFUTATION_STUDY)
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
        for (auto* flat : {flat_mate, flat_refutation})
            if (flat) { flat->tree.reset(); flat->status = HistoryFlatCertificateStatus::NotAvailable; }
#endif
#if defined(GPS_DFPN_REUSE_STUDY)
        study_seen_.clear();
        study_repeated_ = study_same_depth_ = study_collisions_ = study_omitted_ = 0;
#endif // defined(GPS_DFPN_REUSE_STUDY)
        nodes_ = 0;
        reset_progress();
        tree_nodes_ = 0;
        node_limit_ = node_limit;
        tree_limit_ = tree_limit;
        stop_ = stop;
        frontier_test_ = frontier_test;
        attacker_ = root.side_to_move();
        if (stop_ && stop_->load(std::memory_order_relaxed)) return result(HistoryDfpnStatus::Stopped);
        if (max_plies < 0 || max_plies > (frontier_test ? FrontierTestMaxPlies : MaxPlies)
            || root.square<KING>(~attacker_) == SQ_NB)
            return result(HistoryDfpnStatus::Unsupported);
        if (!tree_limit_) return result(HistoryDfpnStatus::TreeLimit);
        HistorySearchContext context(0, 0);
        if (context.start(root, trace, attacker_, history_limit, static_cast<std::size_t>(max_plies)) != HistoryStatus::Ready)
            return result(HistoryDfpnStatus::Unsupported);
        tree_nodes_ = 1;
        if (stop_ && stop_->load(std::memory_order_relaxed)) return result(HistoryDfpnStatus::Stopped);
        if (!node_limit_) return result(HistoryDfpnStatus::NodeLimit);
        // 1ノードごとに別割り当てを行う最悪の場合を上限とし、無用に巨大な領域を確保しない。
        constexpr auto perNode = sizeof(Node) + BoundedArena::max_allocation_overhead();
        const auto maxBytes = std::numeric_limits<std::size_t>::max();
        const auto autoBytes = tree_limit > maxBytes / perNode ? maxBytes : tree_limit * perNode;
        const auto arenaBytes = std::min(tree_bytes, autoBytes);
#if defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
        // 保存済み証明の領域と探索木の領域を同じ上限から配分する。
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
        const auto certificateCandidateBytes = std::min(arenaBytes / 8, certificate_bytes_limit);
#else
        const auto certificateCandidateBytes = arenaBytes / 8;
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
        const auto certificateBytes = certificateCandidateBytes >= BoundedArena::minimum_capacity() ? certificateCandidateBytes : 0;
        BoundedArena certificateArena(certificateBytes);
#if defined(GPS_DFPN_CERTIFICATE_INDEX_STUDY)
        BoundedHistoryCertificateTable boundedCertificateTable(certificateArena, 256);
#else
        BoundedHistoryCertificateTable boundedCertificateTable(certificateArena);
#endif // defined(GPS_DFPN_CERTIFICATE_INDEX_STUDY)
        const auto treeBytes = arenaBytes - certificateBytes;
#else
        const auto treeBytes = arenaBytes;
#endif // defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
        BoundedArena arena(treeBytes);
#if defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
        certificate_study_.certificate_arena_bytes = certificateArena.capacity();
        certificate_study_.tree_arena_bytes = arena.capacity();
#endif // defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
        if (treeBytes >= BoundedArena::minimum_capacity() && !arena.capacity())
            return result(HistoryDfpnStatus::AllocationFailure);
        Node rootNode;
#if defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
        bounded_certificate_table_ = &boundedCertificateTable;
#endif // defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
        const auto status = visit(root, context, arena, rootNode, max_plies,
                                  ProofDisproof(RootProofThreshold, RootDisproofThreshold));
#if defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
        bounded_certificate_table_ = nullptr;
#endif // defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
        if (status != VisitStatus::Ready) return result(to_status(status));
        if (rootNode.value.outcome == HistoryProofOutcome::Mate)
        {
            auto output = result(HistoryDfpnStatus::Mate);
            if (!extract_witness(rootNode, true, output.witness) || output.witness.empty())
                return result(stop_ && stop_->load(std::memory_order_relaxed) ? HistoryDfpnStatus::Stopped
                                                                               : HistoryDfpnStatus::Unsupported);
            // ここから先に停止しても、詰む初手の証明はすでに完了している。
            if (after_witness) after_witness(observer_context);
            if (stop_ && stop_->load(std::memory_order_relaxed)) return output;
            if (certificate) {
                certificate->status = capture_certificate(rootNode, true, *certificate);
                if (certificate->status != HistoryMateCertificateExportStatus::Complete)
                    certificate->nodes.clear();
            }
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
            if (flat_mate) flat_mate->status = capture_flat_certificate(rootNode, false, *flat_mate);
#endif
            output.optimal = extract_optimal(rootNode, true, output.optimal_line);
            if (!output.optimal) output.optimal_line.clear();
            if (refine_optimal && !output.optimal && nodes_ < node_limit_)
            {
                // このrootNodeは同じ根・履歴で作った木。この探索中だけ証明済みの候補と手数上限を使う。
                // ノード上限は共有し、全幅側で最短性を確定できなければ元の証明手順だけを保持する。
                HistoryBoundedProof proof;
                const HistoryProofReuse ordering{&rootNode, preferred_proven_move, proof_child, proven_mate_bound,
                                                 refuted_within_depth, max_plies};
                auto line = proof.run(root, max_plies, node_limit_ - nodes_, history_limit, stop_, &trace,
                                      true, &refinement_progress_, output.witness.front(), nullptr, false,
                                      &output.witness, &ordering);
                nodes_ += proof.nodes_searched();
                output.nodes = nodes_;
                output.proven_defenses_skipped = proof.proven_defenses_skipped();
                output.refuted_attacks_skipped = proof.refuted_attacks_skipped();
                if (line.status == ProofLineStatus::Complete && !line.moves.empty())
                {
                    output.optimal = true;
                    output.optimal_line = std::move(line.moves);
                }
            }
            return output;
        }
        if (rootNode.value.outcome == HistoryProofOutcome::Refuted) {
#if defined(GPS_DFPN_REFUTATION_STUDY)
            if (refutation) {
                refutation->status = capture_refutation(rootNode, true, *refutation);
                if (refutation->status != HistoryMateCertificateExportStatus::Complete)
                    refutation->nodes.clear();
            }
#endif // defined(GPS_DFPN_REFUTATION_STUDY)
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
            if (flat_refutation) flat_refutation->status = capture_flat_certificate(rootNode, true, *flat_refutation);
#endif
            return result(HistoryDfpnStatus::RefutedWithinDepth);
        }
        return result(HistoryDfpnStatus::Unknown);
    }

    // 探索中に別スレッドから参照できる。２段階の探索ノードを合算する。
    std::uint64_t nodes_searched() const {
        const auto search = search_progress_.load(std::memory_order_relaxed);
        const auto refinement = refinement_progress_.load(std::memory_order_relaxed);
        return search + std::min(refinement, std::numeric_limits<std::uint64_t>::max() - search);
    }
    // 次の探索を監視する前に呼ぶ。探索中には呼ばない。
    void reset_progress() {
        search_progress_.store(0, std::memory_order_relaxed);
        refinement_progress_.store(0, std::memory_order_relaxed);
    }

   private:
#if defined(GPS_DFPN_CERTIFICATE_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
    BoundedHistoryCertificateTable* bounded_certificate_table_ = nullptr;
#else
    HistoryCertificateTable certificate_table_{1024, 100000, 100000};
#if defined(GPS_DFPN_CERTIFICATE_COMPACT_STUDY)
    // 保存済みキーだけで重複を防ぐ。履歴は使用時に必ず再検証する。
    std::unordered_set<u64> certificate_stored_histories_;
#else
    std::unordered_map<u64, std::vector<ExactHistoryPosition>> certificate_stored_histories_;
#endif // defined(GPS_DFPN_CERTIFICATE_COMPACT_STUDY)
#endif // defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
#if !defined(GPS_DFPN_CERTIFICATE_NODE_PENDING_STUDY)
    std::unordered_set<const void*> certificate_pending_;
#endif // !defined(GPS_DFPN_CERTIFICATE_NODE_PENDING_STUDY)
    mutable CertificateStudyStats certificate_study_;
#endif // defined(GPS_DFPN_CERTIFICATE_STUDY)
#if defined(GPS_DFPN_REUSE_STUDY)
    struct ReuseStudyEntry { ExactHistoryPosition position; int remaining; };
    std::unordered_map<u64, ReuseStudyEntry> study_seen_;
    std::size_t study_repeated_ = 0, study_same_depth_ = 0, study_collisions_ = 0, study_omitted_ = 0;
#endif // defined(GPS_DFPN_REUSE_STUDY)
    struct Node {
        Move move = Move::none();
        HistoryProofNumbers value;
#if defined(GPS_DFPN_CERTIFICATE_NODE_PENDING_STUDY)
        // 調査用の未確定印を探索木に含め、別の集合を確保しない。
        bool initialized : 1;
        bool certificate_pending : 1;
#if defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
        bool partial_attack : 1;
#if defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
        bool partial_five : 1;
#endif // defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
#endif // defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
        Node() : initialized(false), certificate_pending(false)
#if defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
               , partial_attack(false)
#if defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
               , partial_five(false)
#endif // defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
#endif // defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
        {}
#else
        bool initialized = false;
#if defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
        // 証明手以外は保存していないため、3手以上の最短性は未確定。
        bool partial_attack = false;
#if defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
        bool partial_five = false;
#endif // defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
#endif // defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
#endif // defined(GPS_DFPN_CERTIFICATE_NODE_PENDING_STUDY)
        // 0は未証明。それ以外は証明木で得た手数上限+1。
        std::uint8_t bound_plus_one = 0;
        Node* children = nullptr;
        std::size_t child_count = 0;
    };
    // 子の証明数を探索木から直接読み、選択ごとのコピーを避ける。
    struct ChildValuesView {
        const Node* children;
        std::size_t count;
        bool empty() const { return !count; }
        std::size_t size() const { return count; }
        const HistoryProofNumbers& operator[](std::size_t index) const { return children[index].value; }
    };
    static_assert(std::is_trivially_destructible_v<Node>);
    static_assert(alignof(Node) <= BoundedArena::allocation_alignment());
    HistoryMateCertificateExportStatus capture_certificate(const Node& node, bool attacking,
                                                            HistoryMateCertificateExport& output) const {
        using Status = HistoryMateCertificateExportStatus;
        if (stop_ && stop_->load(std::memory_order_relaxed)) return Status::Stopped;
        if (node.value.outcome != HistoryProofOutcome::Mate || !node.initialized) return Status::Invalid;
        if (output.nodes.size() >= output.max_nodes) return Status::NodeLimit;
        const auto index = output.nodes.size();
        output.nodes.push_back({node.move, {}});
        if (!node.child_count) return attacking ? Status::Invalid : Status::Complete;
        bool found = false;
        for (std::size_t i = 0; i < node.child_count; ++i) {
            const auto& child = node.children[i];
            if (child.value.outcome != HistoryProofOutcome::Mate) {
                if (!attacking) return Status::Invalid;
                continue;
            }
            const auto child_index = output.nodes.size();
            const auto status = capture_certificate(child, !attacking, output);
            if (status != Status::Complete) return status;
            output.nodes[index].children.push_back(child_index);
            found = true;
            if (attacking) break;
        }
        return found ? Status::Complete : Status::Invalid;
    }
#if defined(GPS_DFPN_REFUTATION_STUDY)
    // 調査用。攻方の全候補と玉方の反証応手1つを残す。
    // 深さ切れや千日手の終端を含め、取得結果は別途検証しなければならない。
    HistoryMateCertificateExportStatus capture_refutation(const Node& node, bool attacking,
                                                           HistoryMateCertificateExport& output) const {
        using Status = HistoryMateCertificateExportStatus;
        if (stop_ && stop_->load(std::memory_order_relaxed)) return Status::Stopped;
        if (node.value.outcome != HistoryProofOutcome::Refuted) return Status::Invalid;
        if (output.nodes.size() >= output.max_nodes) return Status::NodeLimit;
        const auto index = output.nodes.size();
        output.nodes.push_back({node.move, {}});
        if (!node.child_count) return Status::Complete;
        bool found = false;
        for (std::size_t i = 0; i < node.child_count; ++i) {
            const auto& child = node.children[i];
            if (child.value.outcome != HistoryProofOutcome::Refuted) {
                if (attacking) return Status::Invalid;
                continue;
            }
            const auto child_index = output.nodes.size();
            const auto status = capture_refutation(child, !attacking, output);
            if (status != Status::Complete) return status;
            output.nodes[index].children.push_back(child_index);
            found = true;
            if (!attacking) break;
        }
        return found ? Status::Complete : Status::Invalid;
    }
#endif // defined(GPS_DFPN_REFUTATION_STUDY)
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
    // 同一の探索木を2回走査し、ノード数を把握してからarenaに証明を直接構築する。
    // 不完全な結果や容量不足の場合は一時領域を返し、部分木を公開しない。
    HistoryFlatCertificateStatus capture_flat_certificate(const Node& root, bool refuted,
                                                           HistoryFlatCertificateExport& output) const {
        using Status = HistoryFlatCertificateStatus;
        const auto expected = refuted ? HistoryProofOutcome::Refuted : HistoryProofOutcome::Mate;
        std::size_t count = 0;
        const auto walk = [&](const auto& self, const Node& node, bool attacking, auto&& on_node) -> Status {
            if (stop_ && stop_->load(std::memory_order_relaxed)) return Status::Stopped;
            if (node.value.outcome != expected || (!refuted && !node.initialized)) return Status::Invalid;
            std::size_t selected = 0;
            for (std::size_t i = 0; i < node.child_count; ++i) {
                if (node.children[i].value.outcome != expected) {
                    if (refuted == attacking) return Status::Invalid;
                    continue;
                }
                ++selected;
                if (refuted != attacking) break;
            }
            if (node.child_count && !selected) return Status::Invalid;
            if (!node.child_count && !refuted && attacking) return Status::Invalid;
            auto status = on_node(node, attacking, selected);
            if (status != Status::Complete) return status;
            for (std::size_t i = 0; i < node.child_count; ++i) {
                const auto& child = node.children[i];
                if (child.value.outcome != expected) continue;
                status = self(self, child, !attacking, on_node);
                if (status != Status::Complete) return status;
                if (refuted != attacking) break;
            }
            return Status::Complete;
        };
        auto count_node = [&](const Node&, bool, std::size_t) -> Status {
            if (count >= output.max_nodes) return Status::NodeLimit;
            ++count;
            return Status::Complete;
        };
        auto status = walk(walk, root, true, count_node);
        if (status != Status::Complete) return status;
        if (!output.arena) return Status::MemoryLimit;
        auto tree = std::unique_ptr<BoundedCertificateScratch>(
            new (std::nothrow) BoundedCertificateScratch(*output.arena, count, count - 1));
        if (!tree || !tree->available()) return Status::MemoryLimit;
        // 前順で割り当てた番号を、深さ別の親と次の子番号でつなぐ。
        std::array<std::size_t, MAX_PLY + 1> parents{}, ordinals{};
        std::size_t depth = 0;
        const auto fill = [&](const auto& self, const Node& node, bool attacking) -> Status {
            if (stop_ && stop_->load(std::memory_order_relaxed)) return Status::Stopped;
            std::size_t selected = 0;
            for (std::size_t i = 0; i < node.child_count; ++i)
                if (node.children[i].value.outcome == expected) {
                    ++selected;
                    if (refuted != attacking) break;
                }
            std::size_t index;
            if (!tree->append(depth ? node.move : Move::none(), selected, index)) return Status::MemoryLimit;
            if (depth && !tree->set_child(parents[depth - 1], ordinals[depth - 1]++, index)) return Status::Invalid;
            if (depth >= MAX_PLY) return Status::Invalid;
            parents[depth] = index;
            ordinals[depth] = 0;
            ++depth;
            for (std::size_t i = 0; i < node.child_count; ++i) {
                const auto& child = node.children[i];
                if (child.value.outcome != expected) continue;
                const auto child_status = self(self, child, !attacking);
                if (child_status != Status::Complete) return child_status;
                if (refuted != attacking) break;
            }
            --depth;
            return Status::Complete;
        };
        status = fill(fill, root, true);
        if (status != Status::Complete || !tree->complete())
            return status == Status::Complete ? Status::Invalid : status;
        output.tree = std::move(tree);
        return Status::Complete;
    }
#endif

#if defined(GPS_DFPN_CERTIFICATE_STUDY)
    HistoryCertificateTableResult study_probe_certificate(Position& pos, HistorySearchContext& context,
                                                         int remaining, Node& node,
                                                         std::vector<HistoryMateCertificateNode>* certificate = nullptr
#if defined(GPS_DFPN_CERTIFICATE_DIRECT_STUDY)
                                                         , BoundedArena* direct_arena = nullptr, bool* direct_installed = nullptr
#endif // defined(GPS_DFPN_CERTIFICATE_DIRECT_STUDY)
                                                         ) {
        const auto& history = context.study_history();
        if (history.empty()) return {};
        ++certificate_study_.probes;
        auto budget = std::uint64_t(4096);
#if defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY)
        budget = std::min(budget, node_limit_ - nodes_);
#endif // defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_DIRECT_STUDY)
        const auto result = bounded_certificate_table_->probe_verified(pos, history, remaining, budget, history.size() - 1, stop_,
            [&](const auto& view, int bound) {
                if (!direct_arena || !direct_installed || (stop_ && stop_->load(std::memory_order_relaxed))) return;
                const Move move = view.move(view.child(0, 0));
                if (bound == 3) *direct_installed = materialize_three_ply(node, view, move, *direct_arena);
#if defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
                else if (bound == 5) *direct_installed = materialize_five_ply(node, view, move, *direct_arena);
#endif // defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
            }
#if defined(GPS_DFPN_CERTIFICATE_CONTEXT_STUDY)
            , &context
#endif // defined(GPS_DFPN_CERTIFICATE_CONTEXT_STUDY)
            );
#if defined(GPS_DFPN_CERTIFICATE_CONTEXT_STUDY)
        ++certificate_study_.borrowed_probes;
#endif // defined(GPS_DFPN_CERTIFICATE_CONTEXT_STUDY)
#elif defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
        const auto result = bounded_certificate_table_->probe(pos, history, remaining, budget, history.size() - 1, stop_, certificate, HistoryCertificateCopyPolicy::NonTrivial);
#else
        const auto result = certificate_table_.probe(pos, history, remaining, budget, history.size() - 1, stop_, certificate, HistoryCertificateCopyPolicy::NonTrivial);
#endif // defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
        if (certificate && !certificate->empty()) ++certificate_study_.certificates_copied;
        certificate_study_.probe_nodes += result.verification_nodes;
#if defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY)
        nodes_ += result.verification_nodes;
        search_progress_.store(nodes_, std::memory_order_relaxed);
#endif // defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY)
        if (result.status == HistoryCertificateTableStatus::Hit) {
            ++certificate_study_.hits;
            if (result.mate_bound == 1) ++certificate_study_.hit_1;
            else if (result.mate_bound == 3) ++certificate_study_.hit_3;
            else if (result.mate_bound == 5) ++certificate_study_.hit_5;
            else ++certificate_study_.hit_long;
#if defined(GPS_DFPN_CERTIFICATE_NODE_PENDING_STUDY)
            node.certificate_pending = true;
#else
            certificate_pending_.insert(&node);
#endif // defined(GPS_DFPN_CERTIFICATE_NODE_PENDING_STUDY)
#if !defined(GPS_DFPN_CERTIFICATE_COMPACT_STUDY)
            const auto stored = certificate_stored_histories_.find(static_cast<u64>(pos.key()));
            if (stored != certificate_stored_histories_.end() && !same_exact_history_context(stored->second, history))
                ++certificate_study_.different_history;
#endif // !defined(GPS_DFPN_CERTIFICATE_COMPACT_STUDY)
        }
        else if (result.status == HistoryCertificateTableStatus::Rejected) ++certificate_study_.rejected;
        else if (result.status == HistoryCertificateTableStatus::NodeLimit) ++certificate_study_.limited;
        return result;
    }
    bool study_clear_pending(Node& node) {
#if defined(GPS_DFPN_CERTIFICATE_NODE_PENDING_STUDY)
        const bool pending = node.certificate_pending;
        node.certificate_pending = false;
        return pending;
#else
        return certificate_pending_.erase(&node) != 0;
#endif // defined(GPS_DFPN_CERTIFICATE_NODE_PENDING_STUDY)
    }
    void study_resolved_certificate(Node& node) {
        if (!study_clear_pending(node)) return;
        if (node.value.outcome == HistoryProofOutcome::Mate) ++certificate_study_.confirmed;
        else ++certificate_study_.contradicted;
    }
    void study_store_certificate(Position& pos, HistorySearchContext& context, int remaining, const Node& node) {
        const auto& history = context.study_history();
        const auto key = static_cast<u64>(pos.key());
#if defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
        if (history.empty() || bounded_certificate_table_->contains_key(key)) return;
#else
        if (history.empty() || certificate_stored_histories_.count(key)) return;
#endif // defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
        // まず証明木の大きさと最大手数を調べ、一時領域も証明表のarenaから取る。
        std::size_t count = 0;
        const auto count_nodes = [&](auto&& self, const Node& current, bool attacking, int plies) -> bool {
            if ((stop_ && stop_->load(std::memory_order_relaxed)) || !current.initialized
                || current.value.outcome != HistoryProofOutcome::Mate || count >= 4096) return false;
            ++count;
            if (!current.child_count) return !attacking;
            if (!plies) return false;
            bool found = false;
            for (std::size_t i = 0; i < current.child_count; ++i) {
                const auto& child = current.children[i];
                if (child.value.outcome != HistoryProofOutcome::Mate) {
                    if (!attacking) return false;
                    continue;
                }
                if (!self(self, child, !attacking, plies - 1)) return false;
                found = true;
                if (attacking) break;
            }
            return found;
        };
        if (!count_nodes(count_nodes, node, true, 5) || count < 2) return;
        BoundedCertificateScratch output(bounded_certificate_table_->scratch_arena(), count, count - 1);
        if (!output.available()) { ++certificate_study_.scratch_capacity; return; }
        const auto fill = [&](auto&& self, const Node& current, bool attacking, bool root, std::size_t& index) -> bool {
            if (stop_ && stop_->load(std::memory_order_relaxed)) return false;
            std::size_t selected = 0;
            for (std::size_t i = 0; i < current.child_count; ++i)
                if (current.children[i].value.outcome == HistoryProofOutcome::Mate) {
                    ++selected;
                    if (attacking) break;
                }
            if (!output.append(root ? Move::none() : current.move, selected, index)) return false;
            std::size_t ordinal = 0;
            for (std::size_t i = 0; i < current.child_count; ++i) {
                const auto& child = current.children[i];
                if (child.value.outcome != HistoryProofOutcome::Mate) continue;
                std::size_t child_index = 0;
                if (!self(self, child, !attacking, false, child_index)
                    || !output.set_child(index, ordinal++, child_index)) return false;
                if (attacking) break;
            }
            return ordinal == selected;
        };
        std::size_t root_index = 0;
        if (!fill(fill, node, true, true, root_index) || root_index || !output.complete()) return;
#else
        HistoryMateCertificateExport output;
#if defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
        // 証明木を取り出し、全応手の経路が5手以内のものだけを候補にする。
        output.max_nodes = 4096;
        if (capture_certificate(node, true, output) != HistoryMateCertificateExportStatus::Complete || output.nodes.empty()) return;
        const auto within = [&](auto&& self, std::size_t index, int remaining) -> bool {
            if (index >= output.nodes.size() || (stop_ && stop_->load(std::memory_order_relaxed))) return false;
            const auto& current = output.nodes[index];
            if (!remaining) return current.children.empty();
            for (const auto child : current.children)
                if (!self(self, child, remaining - 1)) return false;
            return true;
        };
        if (!within(within, 0, 5)) return;
        output.nodes[0].move = Move::none();
#elif defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
        // 最大3手の証明だけを取り出す。玉方の応手はすべて必要。
        for (std::size_t i = 0; i < node.child_count; ++i) {
            if (stop_ && stop_->load(std::memory_order_relaxed)) return;
            const auto& defense = node.children[i];
            if (defense.value.outcome != HistoryProofOutcome::Mate || !defense.initialized) continue;
            output.nodes = {{Move::none(), {1}}, {defense.move, {}}};
            bool complete = true;
            for (std::size_t j = 0; j < defense.child_count; ++j) {
                const auto& attack = defense.children[j];
                const Node* mate = nullptr;
                if (attack.value.outcome == HistoryProofOutcome::Mate && attack.initialized)
                    for (std::size_t k = 0; k < attack.child_count; ++k) {
                        const auto& child = attack.children[k];
                        if (child.value.outcome == HistoryProofOutcome::Mate && child.initialized && !child.child_count) {
                            mate = &child;
                            break;
                        }
                    }
                if (!mate || output.nodes.size() > 4094) { complete = false; break; }
                const auto child_index = output.nodes.size();
                output.nodes[1].children.push_back(child_index);
                output.nodes.push_back({attack.move, {child_index + 1}});
                output.nodes.push_back({mate->move, {}});
            }
            if (complete) break;
            output.nodes.clear();
        }
        if (output.nodes.empty()) return;
#elif defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY)
        // この試験では1手詰めしか使わない。長い証明木は取り出さない。
        for (std::size_t i = 0; i < node.child_count; ++i) {
            const auto& child = node.children[i];
            if (child.value.outcome == HistoryProofOutcome::Mate && child.initialized && !child.child_count) {
                output.nodes = {{Move::none(), {1}}, {child.move, {}}};
                break;
            }
        }
        if (output.nodes.empty()) return;
#else
        output.max_nodes = 4096;
        if (capture_certificate(node, true, output) != HistoryMateCertificateExportStatus::Complete || output.nodes.empty()) {
            ++certificate_study_.store_failed;
            return;
        }
        // 根ノードのmoveは元の親からの指し手。証明書の根は指し手を持たない。
        output.nodes[0].move = Move::none();
#endif // defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
        auto budget = std::uint64_t(4096);
#if defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY)
        budget = std::min(budget, node_limit_ - nodes_);
#endif // defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_ADOPT_STUDY)
        const auto result = bounded_certificate_table_->adopt_scratch(pos, history, output, remaining, budget, history.size() - 1, stop_
#elif defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
        const auto result = bounded_certificate_table_->store_view(pos, history, output, remaining, budget, history.size() - 1, stop_
#else
        const auto result = bounded_certificate_table_->store(pos, history, output.nodes, remaining, budget, history.size() - 1, stop_
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_STORE_CONTEXT_STUDY)
                                                              , &context
#endif // defined(GPS_DFPN_CERTIFICATE_STORE_CONTEXT_STUDY)
                                                              );
#if defined(GPS_DFPN_CERTIFICATE_STORE_CONTEXT_STUDY)
        ++certificate_study_.borrowed_stores;
#endif // defined(GPS_DFPN_CERTIFICATE_STORE_CONTEXT_STUDY)
#else
        const auto result = certificate_table_.store(pos, history, output.nodes, remaining, budget, history.size() - 1, stop_);
#endif // defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
        certificate_study_.store_nodes += result.verification_nodes;
#if defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY)
        nodes_ += result.verification_nodes;
        search_progress_.store(nodes_, std::memory_order_relaxed);
#endif // defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY)
        if (result.status == HistoryCertificateTableStatus::Stored) {
#if defined(GPS_DFPN_CERTIFICATE_ADOPT_STUDY)
            ++certificate_study_.scratch_adopted;
#endif // defined(GPS_DFPN_CERTIFICATE_ADOPT_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
            // 保存済みキーも制限領域にある証明表で管理する。
#elif defined(GPS_DFPN_CERTIFICATE_COMPACT_STUDY)
            certificate_stored_histories_.insert(key);
#else
            certificate_stored_histories_.emplace(key, history);
            certificate_study_.stored_history_positions += history.size();
#endif // defined(GPS_DFPN_CERTIFICATE_COMPACT_STUDY)
            ++certificate_study_.stored;
        } else
            ++certificate_study_.store_failed;
    }
#endif // defined(GPS_DFPN_CERTIFICATE_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
    // 再利用の候補は最大4096ノード。形状検査にヒープを使わない。
    static constexpr std::size_t MaterializationMaxNodes = 4096;
    struct MaterializationMarks {
        std::array<std::uint64_t, (MaterializationMaxNodes + 63) / 64> words{};
        bool mark(std::size_t index) {
            if (index >= MaterializationMaxNodes) return false;
            const auto mask = std::uint64_t(1) << (index % 64);
            auto& word = words[index / 64];
            if (word & mask) return false;
            word |= mask;
            return true;
        }
    };
    // 再検証済みの3手証明を木に移す。攻方の他の候補は未検証として扱う。
    template<typename View>
    bool materialize_three_ply(Node& node, const View& certificate, Move expected, BoundedArena& arena) {
        if (stop_ && stop_->load(std::memory_order_relaxed)) return false;
        if (certificate.size() < 4 || certificate.size() > MaterializationMaxNodes
            || certificate.child_count(0) != 1) return false;
        const auto defense_index = certificate.child(0, 0);
        if (defense_index == 0 || defense_index >= certificate.size()) return false;
        const auto count = certificate.child_count(defense_index);
        if (certificate.move(defense_index) != expected || count == 0 || count > (certificate.size() - 2) / 2
            || certificate.size() != 2 + 2 * count) return false;
        MaterializationMarks used;
        if (!used.mark(0) || !used.mark(defense_index)) return false;
        for (std::size_t i = 0; i < count; ++i) {
            const auto attack_index = certificate.child(defense_index, i);
            if (stop_ && stop_->load(std::memory_order_relaxed)) return false;
            if (attack_index >= certificate.size() || !used.mark(attack_index)) return false;
            if (!certificate.move(attack_index).is_ok() || certificate.child_count(attack_index) != 1) return false;
            const auto leaf_index = certificate.child(attack_index, 0);
            if (leaf_index >= certificate.size() || !used.mark(leaf_index) || !certificate.move(leaf_index).is_ok()
                || certificate.child_count(leaf_index)) return false;
        }
        const auto needed = certificate.size() - 1;
        if (stop_ && stop_->load(std::memory_order_relaxed)) return false;
        if (needed > tree_limit_ - tree_nodes_) {
            ++certificate_study_.three_tree_limit;
            return false;
        }
        if (needed > std::numeric_limits<std::size_t>::max() / sizeof(Node)) return false;
        auto* pool = static_cast<Node*>(arena.allocate(needed * sizeof(Node)));
        if (!pool) {
            ++certificate_study_.three_arena_limit;
            return false;
        }
        for (std::size_t i = 0; i < needed; ++i) ::new (static_cast<void*>(pool + i)) Node{};
        auto& defense_node = pool[0];
        defense_node.move = certificate.move(defense_index);
        defense_node.value = {HistoryProofOutcome::Mate, 0, 0};
        defense_node.initialized = true;
        defense_node.children = pool + 1;
        defense_node.child_count = count;
        for (std::size_t i = 0; i < count; ++i) {
            const auto attack_index = certificate.child(defense_index, i);
            auto& attack_node = pool[1 + i];
            auto& leaf_node = pool[1 + count + i];
            attack_node.move = certificate.move(attack_index);
            attack_node.value = {HistoryProofOutcome::Mate, 0, 0};
            attack_node.initialized = true;
            attack_node.partial_attack = true;
            attack_node.children = &leaf_node;
            attack_node.child_count = 1;
            leaf_node.move = certificate.move(certificate.child(attack_index, 0));
            leaf_node.value = {HistoryProofOutcome::Mate, 0, 0};
            leaf_node.initialized = true;
        }
        node.value = {HistoryProofOutcome::Mate, 0, 0};
        node.initialized = true;
        node.partial_attack = true;
        node.children = &defense_node;
        node.child_count = 1;
        tree_nodes_ += needed;
        return true;
    }
#if defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
    // 再検証済み証明書を単一の領域へ移す。攻方の未収録手は最善性未確定。
    template<typename View>
    bool materialize_five_ply(Node& node, const View& certificate, Move expected, BoundedArena& arena) {
        if (certificate.size() < 2 || certificate.size() > MaterializationMaxNodes || certificate.move(0) != Move::none()
            || certificate.child_count(0) != 1) return false;
        const auto first = certificate.child(0, 0);
        if (first >= certificate.size() || certificate.move(first) != expected) return false;
        MaterializationMarks seen;
        std::size_t visited = 0;
        const auto shape = [&](auto&& self, std::size_t index, bool attacking, int remaining) -> bool {
            if ((stop_ && stop_->load(std::memory_order_relaxed)) || index >= certificate.size() || !seen.mark(index)) return false;
            ++visited;
            if (index && !certificate.move(index).is_ok()) return false;
            const auto count = certificate.child_count(index);
            if (!count) return !attacking;
            if (!remaining || (attacking && count != 1)) return false;
            for (std::size_t i = 0; i < count; ++i)
                if (!self(self, certificate.child(index, i), !attacking, remaining - 1)) return false;
            return true;
        };
        if (!shape(shape, 0, true, 5) || visited != certificate.size()) return false;
        const auto needed = certificate.size() - 1;
        if (needed > tree_limit_ - tree_nodes_) {
            ++certificate_study_.five_tree_limit;
            return false;
        }
        if (needed > std::numeric_limits<std::size_t>::max() / sizeof(Node)) return false;
        auto* pool = static_cast<Node*>(arena.allocate(needed * sizeof(Node)));
        if (!pool) {
            ++certificate_study_.five_arena_limit;
            return false;
        }
        for (std::size_t i = 0; i < needed; ++i) ::new (static_cast<void*>(pool + i)) Node{};
        Node staged;
        staged.move = node.move;
        std::size_t cursor = 0;
        const auto build = [&](auto&& self, Node& destination, std::size_t index, bool attacking) -> void {
            if (index) destination.move = certificate.move(index);
            destination.value = {HistoryProofOutcome::Mate, 0, 0};
            destination.initialized = true;
            destination.partial_attack = attacking;
            destination.partial_five = attacking;
            destination.child_count = certificate.child_count(index);
            if (!destination.child_count) return;
            destination.children = pool + cursor;
            cursor += destination.child_count;
            for (std::size_t i = 0; i < destination.child_count; ++i)
                self(self, destination.children[i], certificate.child(index, i), !attacking);
        };
        build(build, staged, 0, true);
        if (cursor != needed || (stop_ && stop_->load(std::memory_order_relaxed))) {
            arena.release(pool);
            return false;
        }
        node = staged;
        tree_nodes_ += needed;
        return true;
    }
#endif // defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
   public:
    // 容量境界と最善性の扱いを直接確かめるための試験専用窓口。
    struct ThreeMaterializationTestResult {
        bool installed = false, witness_ok = false, optimal = false;
        std::size_t tree_nodes = 0;
        std::vector<Move> witness;
        HistoryMateCertificateExport certificate;
    };
    ThreeMaterializationTestResult test_three_materialization(
        const std::vector<HistoryMateCertificateNode>& certificate, Move expected,
        std::size_t tree_limit, std::size_t arena_bytes, const std::atomic<bool>* stop = nullptr) {
        return test_three_materialization_view(HistoryMateCertificateVectorView{certificate}, expected, tree_limit, arena_bytes, stop);
    }
    template<typename View>
    ThreeMaterializationTestResult test_three_materialization_view(
        const View& certificate, Move expected, std::size_t tree_limit,
        std::size_t arena_bytes, const std::atomic<bool>* stop = nullptr) {
        ThreeMaterializationTestResult result;
        tree_limit_ = tree_limit;
        tree_nodes_ = 1;
        stop_ = stop;
        Node root;
        BoundedArena arena(arena_bytes);
        result.installed = tree_limit && materialize_three_ply(root, certificate, expected, arena);
        result.tree_nodes = tree_nodes_;
        if (result.installed) {
            result.witness_ok = extract_witness(root, true, result.witness);
            std::vector<Move> optimal;
            result.optimal = extract_optimal(root, true, optimal);
            result.certificate.max_nodes = certificate.size();
            result.certificate.status = capture_certificate(root, true, result.certificate);
        }
        return result;
    }
#if defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
    ThreeMaterializationTestResult test_five_materialization(
        const std::vector<HistoryMateCertificateNode>& certificate, Move expected,
        std::size_t tree_limit, std::size_t arena_bytes, const std::atomic<bool>* stop = nullptr) {
        return test_five_materialization_view(HistoryMateCertificateVectorView{certificate}, expected, tree_limit, arena_bytes, stop);
    }
    template<typename View>
    ThreeMaterializationTestResult test_five_materialization_view(
        const View& certificate, Move expected, std::size_t tree_limit,
        std::size_t arena_bytes, const std::atomic<bool>* stop = nullptr) {
        ThreeMaterializationTestResult result;
        tree_limit_ = tree_limit;
        tree_nodes_ = 1;
        stop_ = stop;
        Node root;
        BoundedArena arena(arena_bytes);
        result.installed = tree_limit && materialize_five_ply(root, certificate, expected, arena);
        result.tree_nodes = tree_nodes_;
        if (result.installed) {
            result.witness_ok = extract_witness(root, true, result.witness);
            std::vector<Move> optimal;
            result.optimal = extract_optimal(root, true, optimal);
            result.certificate.max_nodes = certificate.size();
            result.certificate.status = capture_certificate(root, true, result.certificate);
        }
        return result;
    }
#endif // defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
   private:
#endif // defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
    static Move preferred_proven_move(const void* ptr) {
        const auto& node = *static_cast<const Node*>(ptr);
        for (std::size_t i = 0; i < node.child_count; ++i) {
            const auto& child = node.children[i];
            if (child.value.outcome == HistoryProofOutcome::Mate) return child.move;
        }
        return Move::none();
    }
    static const void* proof_child(const void* ptr, Move move) {
        const auto& node = *static_cast<const Node*>(ptr);
        // 未確定の枝も同じ手順なら辿れる。勝敗や手数上限は個々の子の確定状態で判定する。
        for (std::size_t i = 0; i < node.child_count; ++i) {
            const auto& child = node.children[i];
            if (child.move == move) return &child;
        }
        return nullptr;
    }
    static int proven_mate_bound(const void* ptr) {
        const auto& node = *static_cast<const Node*>(ptr);
        return node.bound_plus_one ? int(node.bound_plus_one) - 1 : -1;
    }
    static bool refuted_within_depth(const void* ptr) {
        return static_cast<const Node*>(ptr)->value.outcome == HistoryProofOutcome::Refuted;
    }
    enum class VisitStatus { Ready, NodeLimit, TreeLimit, MemoryLimit, Stopped, Unsupported };

    HistoryDfpnResult result(HistoryDfpnStatus status) const { return {status, nodes_, tree_nodes_, {}, false, {}, 0, 0}; }
    static HistoryDfpnStatus to_status(VisitStatus status) {
        switch (status)
        {
        case VisitStatus::NodeLimit: return HistoryDfpnStatus::NodeLimit;
        case VisitStatus::TreeLimit: return HistoryDfpnStatus::TreeLimit;
        case VisitStatus::MemoryLimit: return HistoryDfpnStatus::MemoryLimit;
        case VisitStatus::Stopped: return HistoryDfpnStatus::Stopped;
        default: return HistoryDfpnStatus::Unsupported;
        }
    }
    static bool same_value(const HistoryProofNumbers& a, const HistoryProofNumbers& b) {
        return a.outcome == b.outcome && a.proof == b.proof && a.disproof == b.disproof && a.expandable == b.expandable;
    }

    // 証明木の詰みの一例を取り出す。未展開の別解は比較していない。
    bool extract_witness(Node& node, bool attacking, std::vector<Move>& output) const {
        output.clear();
        if (stop_ && stop_->load(std::memory_order_relaxed)) return false;
        if (node.value.outcome != HistoryProofOutcome::Mate) return false;
        if (!node.child_count) {
            if (attacking || !node.initialized) return false;
            node.bound_plus_one = 1;
            return true;
        }
        bool found = false;
        for (std::size_t i = 0; i < node.child_count; ++i)
        {
            auto& child = node.children[i];
            if (child.value.outcome != HistoryProofOutcome::Mate)
            {
                if (!attacking) return false;
                continue;
            }
            std::vector<Move> suffix;
            if (!extract_witness(child, !attacking, suffix)) return false;
            suffix.insert(suffix.begin(), child.move);
            if (!found || (attacking ? suffix.size() < output.size() : suffix.size() > output.size()))
                output = std::move(suffix);
            found = true;
        }
        if (found && output.size() < std::numeric_limits<std::uint8_t>::max())
            node.bound_plus_one = static_cast<std::uint8_t>(output.size() + 1);
        return found;
    }

    // 攻方の未確定候補には短い詰みがあるかもしれない。1手詰め以外は全候補の確定が必要。
    // 玉方では全応手の最短詰め手数を確定し、その中で最長のものを選ぶ。
    bool extract_optimal(const Node& node, bool attacking, std::vector<Move>& output) const {
        output.clear();
        if (stop_ && stop_->load(std::memory_order_relaxed)) return false;
        if (node.value.outcome != HistoryProofOutcome::Mate) return false;
        if (!node.child_count) return !attacking && node.initialized;
        bool found = false, unresolved = false;
        for (std::size_t i = 0; i < node.child_count; ++i)
        {
            const auto& child = node.children[i];
            if (child.value.outcome == HistoryProofOutcome::Refuted)
            {
                if (!attacking) return false;
                continue;
            }
            if (child.value.outcome != HistoryProofOutcome::Mate)
            {
                if (!attacking) return false;
                unresolved = true;
                continue;
            }
            std::vector<Move> suffix;
            if (!extract_optimal(child, !attacking, suffix))
            {
                if (!attacking) return false;
                unresolved = true;
                continue;
            }
            suffix.insert(suffix.begin(), child.move);
            if (!found || (attacking ? suffix.size() < output.size() : suffix.size() > output.size()))
                output = std::move(suffix);
            found = true;
            if (attacking && output.size() == 1) return true;
        }
#if defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
        if (attacking && node.partial_attack) {
            ++certificate_study_.partial_optimal_rejections;
#if defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
            if (node.partial_five) ++certificate_study_.five_optimal_rejections;
#endif // defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
            return false;
        }
#endif // defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
        return found && !unresolved;
    }

    VisitStatus visit(Position& pos, HistorySearchContext& context, BoundedArena& arena, Node& node, int remaining, ProofDisproof threshold) {
        if (stop_ && stop_->load(std::memory_order_relaxed)) return VisitStatus::Stopped;
        if (nodes_ >= node_limit_) return VisitStatus::NodeLimit;
        ++nodes_;
        search_progress_.store(nodes_, std::memory_order_relaxed);
        const bool attacking = pos.side_to_move() == attacker_;
        if (!attacking && !pos.checkers()) return VisitStatus::Unsupported;
        if (!node.initialized)
        {
#if defined(GPS_DFPN_CERTIFICATE_STUDY)
            if (attacking) {
#if defined(GPS_DFPN_CERTIFICATE_DIRECT_STUDY)
                bool direct_installed = false;
                const auto candidate = study_probe_certificate(pos, context, remaining, node, nullptr, &arena, &direct_installed);
#elif defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
                std::vector<HistoryMateCertificateNode> checked_certificate;
                const auto candidate = study_probe_certificate(pos, context, remaining, node, &checked_certificate);
#else
                const auto candidate = study_probe_certificate(pos, context, remaining, node);
#endif // defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY)
                if (stop_ && stop_->load(std::memory_order_relaxed)) return VisitStatus::Stopped;
                if (candidate.status == HistoryCertificateTableStatus::Hit && candidate.mate_in_one
                    && tree_nodes_ < tree_limit_) {
                    auto* child = static_cast<Node*>(arena.allocate(sizeof(Node)));
                    if (child) {
                        ::new (static_cast<void*>(child)) Node{};
                        child->move = candidate.proven_move;
                        child->value = {HistoryProofOutcome::Mate, 0, 0};
                        child->initialized = true;
                        node.children = child;
                        node.child_count = 1;
                        node.value = {HistoryProofOutcome::Mate, 0, 0};
                        node.initialized = true;
                        ++tree_nodes_;
                        study_clear_pending(node);
                        ++certificate_study_.applied;
                        return VisitStatus::Ready;
                    }
                }
#if defined(GPS_DFPN_CERTIFICATE_DIRECT_STUDY)
                if (direct_installed) {
                    study_clear_pending(node);
                    ++certificate_study_.applied;
                    if (candidate.mate_bound == 3) ++certificate_study_.applied_three;
#if defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
                    else if (candidate.mate_bound == 5) ++certificate_study_.applied_five;
#endif // defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
                    return VisitStatus::Ready;
                }
#elif defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
                if (candidate.status == HistoryCertificateTableStatus::Hit && candidate.mate_bound == 3
                    && materialize_three_ply(node, HistoryMateCertificateVectorView{checked_certificate}, candidate.proven_move, arena)) {
                    study_clear_pending(node);
                    ++certificate_study_.applied;
                    ++certificate_study_.applied_three;
                    return VisitStatus::Ready;
                }
#if defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
                if (candidate.status == HistoryCertificateTableStatus::Hit && candidate.mate_bound == 5
                    && materialize_five_ply(node, HistoryMateCertificateVectorView{checked_certificate}, candidate.proven_move, arena)) {
                    study_clear_pending(node);
                    ++certificate_study_.applied;
                    ++certificate_study_.applied_five;
                    return VisitStatus::Ready;
                }
#endif // defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
#endif // defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
                if (nodes_ >= node_limit_) return VisitStatus::NodeLimit;
#else
                (void) candidate;
#endif // defined(GPS_DFPN_CERTIFICATE_APPLY_STUDY)
            }
#endif // defined(GPS_DFPN_CERTIFICATE_STUDY)
#if defined(GPS_DFPN_REUSE_STUDY)
            // 下位キーは候補の索引のみ。盤面・手駒・手番も照合する。
            const auto study_key = static_cast<u64>(pos.key());
            const auto found = study_seen_.find(study_key);
            if (found == study_seen_.end())
            {
                if (study_seen_.size() < 100000)
                    study_seen_.emplace(study_key, ReuseStudyEntry{ExactHistoryPosition(pos), remaining});
                else
                    ++study_omitted_;
            }
            else if (found->second.position == ExactHistoryPosition(pos))
            {
                ++study_repeated_;
                if (found->second.remaining == remaining) ++study_same_depth_;
            }
            else
                ++study_collisions_;
#endif // defined(GPS_DFPN_REUSE_STUDY)
            // 指し手の一時vectorを作らず、生成結果を直接探索木へ移す。
            const auto initialize = [&](const auto& moves) -> VisitStatus {
                if (!attacking && !moves.size()) {
                    node.value = {HistoryProofOutcome::Mate, 0, 0};
                    node.initialized = true;
                    return VisitStatus::Ready;
                }
                if (remaining == 0 || !moves.size()) {
                    node.value = {HistoryProofOutcome::Refuted, 0, 0};
                    node.initialized = true;
                    return VisitStatus::Ready;
                }
                if (moves.size() > tree_limit_ - tree_nodes_) return VisitStatus::TreeLimit;
                if (moves.size() > std::numeric_limits<std::size_t>::max() / sizeof(Node)) return VisitStatus::MemoryLimit;
                auto* children = static_cast<Node*>(arena.allocate(moves.size() * sizeof(Node)));
                if (!children) return VisitStatus::MemoryLimit;
                node.children = children;
                node.child_count = moves.size();
                const bool estimate = frontier_test_ && attacking && remaining >= 3;
                const auto liberty_mask = estimate ? king_liberty_mask(pos, attacker_, true) : 0;
                std::size_t i = 0;
                for (Move move : moves) {
                    ::new (static_cast<void*>(children + i)) Node{};
                    children[i].move = move;
                    if (estimate)
                        if (const auto liberty = liberty_proof_estimate(pos, move, liberty_mask)) {
                            const auto numbers = attack_frontier_estimate(pos, move, *liberty);
                            children[i].value.proof = numbers.proof();
                            children[i].value.disproof = numbers.disproof();
                        }
                    ++i;
                }
                tree_nodes_ += moves.size();
                node.initialized = true;
                return VisitStatus::Ready;
            };
            VisitStatus initialized;
            if (attacking) {
                const auto moves = generate_fixed_check_moves(pos);
                if (moves.overflow) return VisitStatus::Unsupported;
                initialized = initialize(moves);
            } else {
                const MoveList<LEGAL_ALL> moves(pos);
                initialized = initialize(moves);
            }
            if (initialized != VisitStatus::Ready) return initialized;
        }
        if (node.value.outcome != HistoryProofOutcome::Unknown) return VisitStatus::Ready;
        const ChildValuesView values{node.children, node.child_count};
        while (true)
        {
            if (stop_ && stop_->load(std::memory_order_relaxed)) return VisitStatus::Stopped;
            const auto selected = select_history_child_view(attacking, values, threshold);
            node.value = selected.parent;
            if (selected.status == HistorySelectionStatus::Resolved || selected.status == HistorySelectionStatus::Threshold
                || selected.status == HistorySelectionStatus::Blocked) {
#if defined(GPS_DFPN_CERTIFICATE_STUDY)
                if (attacking && selected.status == HistorySelectionStatus::Resolved) {
                    study_resolved_certificate(node);
                    if (node.value.outcome == HistoryProofOutcome::Mate)
                        study_store_certificate(pos, context, remaining, node);
                }
#endif // defined(GPS_DFPN_CERTIFICATE_STUDY)
                return VisitStatus::Ready;
            }
            if (selected.status != HistorySelectionStatus::Selected) return VisitStatus::Unsupported;
            Node& child = node.children[selected.index];
            const auto previous = child.value;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
            if (!pos.remaining_state_capacity()) return VisitStatus::Unsupported;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
            pos.do_move(child.move);
            const auto entered = context.enter(pos);
            VisitStatus childStatus = VisitStatus::Ready;
            if (entered == HistoryStatus::Fourfold)
                child.value = history_fourfold_numbers(context.last_fourfold_check(), attacker_);
            else if (entered == HistoryStatus::Ready)
            {
                childStatus = visit(pos, context, arena, child, remaining - 1, selected.child_threshold);
                if (!context.leave(pos)) childStatus = VisitStatus::Unsupported;
            }
            else
                childStatus = VisitStatus::Unsupported;
            pos.undo_move(child.move);
            if (childStatus != VisitStatus::Ready) return childStatus;
            // 同じ閾値で進展しない場合は循環せず未確定で戻る。
            if (same_value(previous, child.value)) return VisitStatus::Ready;
        }
    }

    Color attacker_ = BLACK;
    bool frontier_test_ = false;
    std::uint64_t nodes_ = 0, node_limit_ = 0;
    std::atomic<std::uint64_t> search_progress_{0}, refinement_progress_{0};
    std::size_t tree_nodes_ = 0, tree_limit_ = 0;
    const std::atomic<bool>* stop_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_DFPN_PROTOTYPE_H_INCLUDED
