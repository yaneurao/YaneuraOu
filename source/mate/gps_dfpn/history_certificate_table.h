// Experimental single-search store for certificates rechecked under the current history.
#ifndef GPS_DFPN_HISTORY_CERTIFICATE_TABLE_H_INCLUDED
#define GPS_DFPN_HISTORY_CERTIFICATE_TABLE_H_INCLUDED

#include <atomic>
#include <cstddef>
#include <cstdint>
#include "bounded_board_map.h"
#include <utility>
#include <vector>

#include "history_mate_certificate.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class HistoryCertificateTableStatus { Stored, Hit, Miss, Rejected, Capacity, NodeLimit, Stopped };
// 1手詰めは初手だけで再利用できるため、必要なら証明木のコピーを省く。
enum class HistoryCertificateCopyPolicy { All, NonTrivial };
struct HistoryCertificateTableResult {
    HistoryCertificateTableStatus status = HistoryCertificateTableStatus::Miss;
    std::uint64_t verification_nodes = 0;
    Move proven_move = Move::none();
    bool mate_in_one = false;
    int mate_bound = -1; // -1は未証明。最短手数ではない。
};

// 同一探索内・単一スレッド用。格納も取得も現在の履歴で全応手を再検証する。
// 件数・証明書ノード数・辺数を制限する。実メモリのバイト数やUSI_Hashは制限しない。
// 成功は詰む初手の証明であり、最短手順を意味しない。
class HistoryCertificateTable {
   public:
    HistoryCertificateTable(std::size_t max_entries, std::size_t max_nodes, std::size_t max_edges)
        : max_entries_(max_entries), max_nodes_(max_nodes), max_edges_(max_edges) {}

    HistoryCertificateTableResult store(Position& root, const std::vector<ExactHistoryPosition>& trace,
                                        const std::vector<HistoryMateCertificateNode>& certificate,
                                        int max_plies, std::uint64_t node_limit, std::size_t history_limit,
                                        const std::atomic<bool>* stop = nullptr) {
        if (stop && stop->load(std::memory_order_relaxed)) return {HistoryCertificateTableStatus::Stopped};
        if (entries_.size() >= max_entries_ || certificate.size() > max_nodes_ - nodes_)
            return {HistoryCertificateTableStatus::Capacity};
        std::size_t edges = 0;
        for (const auto& node : certificate) {
            if (node.children.size() > max_edges_ - edges_) return {HistoryCertificateTableStatus::Capacity};
            if (edges > max_edges_ - edges_ - node.children.size()) return {HistoryCertificateTableStatus::Capacity};
            edges += node.children.size();
        }
        HistoryMateCertificateVerifier verifier;
        const auto checked = verifier.run(root, trace, certificate, max_plies, node_limit, history_limit, stop);
        const auto status = map_status(checked);
        if (status != HistoryCertificateTableStatus::Hit) return {status, verifier.nodes_searched()};
        const Move move = certificate[certificate[0].children[0]].move;
        const bool mate_in_one = certificate[certificate[0].children[0]].children.empty();
        const auto slot = static_cast<u64>(root.key());
        auto* indices = index_.get_or_create(slot);
        if (!indices) return {HistoryCertificateTableStatus::Capacity, verifier.nodes_searched()};
        indices->push_back(entries_.size());
        entries_.push_back({ExactHistoryPosition(root), certificate});
        nodes_ += certificate.size();
        edges_ += edges;
        return {HistoryCertificateTableStatus::Stored, verifier.nodes_searched(), move, mate_in_one, verifier.mate_bound()};
    }

    HistoryCertificateTableResult probe(Position& root, const std::vector<ExactHistoryPosition>& trace,
                                        int max_plies, std::uint64_t node_limit, std::size_t history_limit,
                                        const std::atomic<bool>* stop = nullptr,
                                        std::vector<HistoryMateCertificateNode>* verified_certificate = nullptr,
                                        HistoryCertificateCopyPolicy copy_policy = HistoryCertificateCopyPolicy::All) const {
        if (verified_certificate) verified_certificate->clear();
        if (stop && stop->load(std::memory_order_relaxed)) return {HistoryCertificateTableStatus::Stopped};
        const auto found = index_.find(static_cast<u64>(root.key()));
        if (!found) return {HistoryCertificateTableStatus::Miss};
        const ExactHistoryPosition position(root);
        bool rejected = false;
        std::uint64_t used = 0;
        for (const auto entry_index : *found) {
            const auto& entry = entries_[entry_index];
            if (!(entry.position == position) || entry.position.checked != position.checked) continue;
            HistoryMateCertificateVerifier verifier;
            const auto checked = verifier.run(root, trace, entry.certificate, max_plies, node_limit - used,
                                              history_limit, stop);
            used += verifier.nodes_searched();
            const auto status = map_status(checked);
            if (status == HistoryCertificateTableStatus::Hit) {
                const auto& child = entry.certificate[entry.certificate[0].children[0]];
                if (verified_certificate && (copy_policy == HistoryCertificateCopyPolicy::All || !child.children.empty()))
                    *verified_certificate = entry.certificate;
                return {status, used, child.move, child.children.empty(), verifier.mate_bound()};
            }
            if (status == HistoryCertificateTableStatus::Stopped || status == HistoryCertificateTableStatus::NodeLimit)
                return {status, used};
            rejected = true;
        }
        return {rejected ? HistoryCertificateTableStatus::Rejected : HistoryCertificateTableStatus::Miss, used};
    }

    void clear() { entries_.clear(); index_.clear(); nodes_ = edges_ = 0; }
    std::size_t size() const { return entries_.size(); }
    std::size_t certificate_nodes() const { return nodes_; }
    std::size_t certificate_edges() const { return edges_; }

   private:
    struct Entry { ExactHistoryPosition position; std::vector<HistoryMateCertificateNode> certificate; };
    static HistoryCertificateTableStatus map_status(HistoryMateCertificateStatus status) {
        if (status == HistoryMateCertificateStatus::Verified) return HistoryCertificateTableStatus::Hit;
        if (status == HistoryMateCertificateStatus::Stopped) return HistoryCertificateTableStatus::Stopped;
        if (status == HistoryMateCertificateStatus::NodeLimit) return HistoryCertificateTableStatus::NodeLimit;
        return HistoryCertificateTableStatus::Rejected;
    }
    std::size_t max_entries_, max_nodes_, max_edges_, nodes_ = 0, edges_ = 0;
    std::vector<Entry> entries_;
    // 下位キーは候補絞り込みだけに使い、同じキーの候補は保存順に検証する。
    AuxiliaryMap<u64, std::vector<std::size_t>> index_;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_CERTIFICATE_TABLE_H_INCLUDED
