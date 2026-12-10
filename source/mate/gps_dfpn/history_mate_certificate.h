// Experimental validation of a mate certificate against a particular history.
#ifndef GPS_DFPN_HISTORY_MATE_CERTIFICATE_H_INCLUDED
#define GPS_DFPN_HISTORY_MATE_CERTIFICATE_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "../../movegen.h"
#include "history_search_context.h"

namespace YaneuraOu::Mate::GpsDfpn {

// A node's move is the edge from its parent; the root has Move::none().
// One checking move suffices at an attack node; every legal defense is required.
struct HistoryMateCertificateNode {
    Move move = Move::none();
    std::vector<std::size_t> children;
};

// 読み出し専用ビュー。検証時の証明木の複製は不要。
struct HistoryMateCertificateVectorView {
    const std::vector<HistoryMateCertificateNode>& nodes;
    std::size_t size() const { return nodes.size(); }
    Move move(std::size_t index) const { return nodes[index].move; }
    std::size_t child_count(std::size_t index) const { return nodes[index].children.size(); }
    std::size_t child(std::size_t index, std::size_t ordinal) const { return nodes[index].children[ordinal]; }
};

enum class HistoryMateCertificateExportStatus { NotAvailable, Complete, NodeLimit, Stopped, Invalid };
struct HistoryMateCertificateExport {
    std::size_t max_nodes = 0;
    HistoryMateCertificateExportStatus status = HistoryMateCertificateExportStatus::NotAvailable;
    std::vector<HistoryMateCertificateNode> nodes;
};

// 未検証の木から次の探索に使う手数候補だけを得る。合法性や詰みは証明しない。
// 不正な構造、上限超過、停止時は-1を返す。
inline int history_certificate_candidate_bound(const std::vector<HistoryMateCertificateNode>& nodes,
                                               int max_plies, const std::atomic<bool>* stop = nullptr) {
    if (nodes.empty() || nodes[0].move != Move::none() || max_plies < 0) return -1;
    std::vector<std::uint8_t> visited(nodes.size(), 0);
    std::vector<std::pair<std::size_t, int>> pending{{0, 0}};
    std::size_t count = 0;
    int deepest = 0;
    while (!pending.empty()) {
        if (stop && stop->load(std::memory_order_relaxed)) return -1;
        const auto [index, depth] = pending.back();
        pending.pop_back();
        if (index >= nodes.size() || visited[index] || depth > max_plies) return -1;
        visited[index] = 1;
        ++count;
        if (nodes[index].children.empty()) deepest = std::max(deepest, depth);
        else {
            if (depth == max_plies) return -1;
            for (const auto child : nodes[index].children) pending.emplace_back(child, depth + 1);
        }
    }
    return count == nodes.size() ? deepest : -1;
}

enum class HistoryMateCertificateStatus { Verified, Invalid, Cycle, HistoryUnsupported, PlyLimit, NodeLimit, Stopped, MemoryLimit };

// A verified certificate proves mate, not shortest play. A cycle or any resource
// limit is inconclusive. The caller supplies a legal root and its validated history.
class HistoryMateCertificateVerifier {
   public:
    HistoryMateCertificateStatus run(Position& root, const std::vector<ExactHistoryPosition>& trace,
                                     const std::vector<HistoryMateCertificateNode>& certificate,
                                     int max_plies, std::uint64_t node_limit, std::size_t history_limit,
                                     const std::atomic<bool>* stop = nullptr) {
        return run_view(root, trace, HistoryMateCertificateVectorView{certificate}, max_plies, node_limit, history_limit, stop);
    }

    // Viewはsize(), move(i), child_count(i), child(i,j)を持つ。
    // 要素は呼出中に変更しない。子の添字は検証器が範囲確認する。
    template<typename View>
    HistoryMateCertificateStatus run_view(Position& root, const std::vector<ExactHistoryPosition>& trace,
                                          const View& certificate, int max_plies, std::uint64_t node_limit,
                                          std::size_t history_limit, const std::atomic<bool>* stop = nullptr) {
        nodes_ = 0;
        reset_progress();
        bound_ = -1;
        deepest_mate_ = 0;
        limit_ = node_limit;
        stop_ = stop;
        attacker_ = root.side_to_move();
        if (stop_ && stop_->load(std::memory_order_relaxed)) return HistoryMateCertificateStatus::Stopped;
        if (max_plies < 0 || !certificate.size() || certificate.move(0) != Move::none()
            || root.square<KING>(~attacker_) == SQ_NB)
            return HistoryMateCertificateStatus::Invalid;
        HistorySearchContext context(0, 0);
        const auto status = context.start(root, trace, attacker_, history_limit, static_cast<std::size_t>(max_plies));
        if (status == HistoryStatus::Fourfold) return HistoryMateCertificateStatus::Cycle;
        if (status != HistoryStatus::Ready) return HistoryMateCertificateStatus::HistoryUnsupported;
        const auto result = verify(root, context, certificate, 0, max_plies, 0);
        if (result == HistoryMateCertificateStatus::Verified) bound_ = deepest_mate_;
        return result;
    }
    // 検証済みの現在経路を借用する試験用。呼出中は他の探索でcontextを使わない。
    template<typename View>
    HistoryMateCertificateStatus run_view_in_context(Position& root, HistorySearchContext& context,
                                                     const View& certificate, int max_plies,
                                                     std::uint64_t node_limit, const std::atomic<bool>* stop = nullptr) {
        nodes_ = 0;
        reset_progress();
        bound_ = -1;
        deepest_mate_ = 0;
        limit_ = node_limit;
        stop_ = stop;
        attacker_ = root.side_to_move();
        if (stop_ && stop_->load(std::memory_order_relaxed)) return HistoryMateCertificateStatus::Stopped;
        if (max_plies < 0 || !certificate.size() || certificate.move(0) != Move::none()
            || root.square<KING>(~attacker_) == SQ_NB) return HistoryMateCertificateStatus::Invalid;
        if (!context.can_verify_certificate(root, static_cast<std::size_t>(max_plies)))
            return HistoryMateCertificateStatus::HistoryUnsupported;
        const auto result = context.with_fourfold_checkpoint([&] {
            return verify(root, context, certificate, 0, max_plies, 0);
        });
        if (!context.can_verify_certificate(root, static_cast<std::size_t>(max_plies)))
            return HistoryMateCertificateStatus::HistoryUnsupported;
        if (result == HistoryMateCertificateStatus::Verified) bound_ = deepest_mate_;
        return result;
    }
    // 探索中にも参照できる。リセットは検証していないときだけ行う。
    std::uint64_t nodes_searched() const { return progress_.load(std::memory_order_relaxed); }
    void reset_progress() { progress_.store(0, std::memory_order_relaxed); }
    // 未検証の場合は-1。最短手数でなく、証明した詰み手数の上限。
    int mate_bound() const { return bound_; }

   private:
    template<typename View>
    HistoryMateCertificateStatus verify(Position& pos, HistorySearchContext& context, const View& certificate,
                                        std::size_t index, int remaining, int ply) {
        if (stop_ && stop_->load(std::memory_order_relaxed)) return HistoryMateCertificateStatus::Stopped;
        if (nodes_ >= limit_) return HistoryMateCertificateStatus::NodeLimit;
        ++nodes_;
        progress_.store(nodes_, std::memory_order_relaxed);
        if (index >= certificate.size()) return HistoryMateCertificateStatus::Invalid;
        const auto child_count = certificate.child_count(index);
        const bool attacking = pos.side_to_move() == attacker_;
        if (!attacking && !pos.checkers()) return HistoryMateCertificateStatus::Invalid;
        const MoveList<LEGAL_ALL> legal(pos);
        if (!attacking && legal.size() == 0) {
            if (child_count) return HistoryMateCertificateStatus::Invalid;
            deepest_mate_ = std::max(deepest_mate_, ply);
            return HistoryMateCertificateStatus::Verified;
        }
        if (remaining == 0) return HistoryMateCertificateStatus::PlyLimit;
        if ((attacking && child_count != 1) || (!attacking && child_count != legal.size()))
            return HistoryMateCertificateStatus::Invalid;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (!pos.remaining_state_capacity()) return HistoryMateCertificateStatus::HistoryUnsupported;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        for (std::size_t ordinal = 0; ordinal < child_count; ++ordinal)
        {
            const auto child_index = certificate.child(index, ordinal);
            if (child_index >= certificate.size()) return HistoryMateCertificateStatus::Invalid;
            const Move move = certificate.move(child_index);
            if (std::find(legal.begin(), legal.end(), move) == legal.end()
                || (attacking && !pos.gives_check(move))) return HistoryMateCertificateStatus::Invalid;
            // 先に検査した子はすべて有効な添字。応手の重複は省略を意味する。
            for (std::size_t previous = 0; previous < ordinal; ++previous)
                if (certificate.move(certificate.child(index, previous)) == move)
                    return HistoryMateCertificateStatus::Invalid;
            pos.do_move(move);
            const auto entered = context.enter(pos);
            HistoryMateCertificateStatus result;
            if (entered == HistoryStatus::Fourfold)
                result = HistoryMateCertificateStatus::Cycle;
            else if (entered != HistoryStatus::Ready)
                result = HistoryMateCertificateStatus::HistoryUnsupported;
            else
            {
                result = verify(pos, context, certificate, child_index, remaining - 1, ply + 1);
                if (!context.leave(pos)) result = HistoryMateCertificateStatus::HistoryUnsupported;
            }
            pos.undo_move(move);
            if (result != HistoryMateCertificateStatus::Verified) return result;
        }
        return HistoryMateCertificateStatus::Verified;
    }

    const std::atomic<bool>* stop_ = nullptr;
    Color attacker_ = BLACK;
    std::uint64_t nodes_ = 0, limit_ = 0;
    std::atomic<std::uint64_t> progress_{0};
    int bound_ = -1, deepest_mate_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_MATE_CERTIFICATE_H_INCLUDED
