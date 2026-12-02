// Experimental validation of a mate certificate against a particular history.
#ifndef GPS_DFPN_HISTORY_MATE_CERTIFICATE_H_INCLUDED
#define GPS_DFPN_HISTORY_MATE_CERTIFICATE_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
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

enum class HistoryMateCertificateExportStatus { NotAvailable, Complete, NodeLimit, Stopped, Invalid };
struct HistoryMateCertificateExport {
    std::size_t max_nodes = 0;
    HistoryMateCertificateExportStatus status = HistoryMateCertificateExportStatus::NotAvailable;
    std::vector<HistoryMateCertificateNode> nodes;
};

enum class HistoryMateCertificateStatus { Verified, Invalid, Cycle, HistoryUnsupported, PlyLimit, NodeLimit, Stopped };

// A verified certificate proves mate, not shortest play. A cycle or any resource
// limit is inconclusive. The caller supplies a legal root and its validated history.
class HistoryMateCertificateVerifier {
   public:
    HistoryMateCertificateStatus run(Position& root, const std::vector<ExactHistoryPosition>& trace,
                                     const std::vector<HistoryMateCertificateNode>& certificate,
                                     int max_plies, std::uint64_t node_limit, std::size_t history_limit,
                                     const std::atomic<bool>* stop = nullptr) {
        nodes_ = 0;
        bound_ = -1;
        deepest_mate_ = 0;
        limit_ = node_limit;
        stop_ = stop;
        certificate_ = &certificate;
        attacker_ = root.side_to_move();
        if (stop_ && stop_->load(std::memory_order_relaxed)) return HistoryMateCertificateStatus::Stopped;
        if (max_plies < 0 || certificate.empty() || certificate[0].move != Move::none()
            || root.square<KING>(~attacker_) == SQ_NB)
            return HistoryMateCertificateStatus::Invalid;
        HistorySearchContext context(0, 0);
        const auto status = context.start(root, trace, attacker_, history_limit, static_cast<std::size_t>(max_plies));
        if (status == HistoryStatus::Fourfold) return HistoryMateCertificateStatus::Cycle;
        if (status != HistoryStatus::Ready) return HistoryMateCertificateStatus::HistoryUnsupported;
        const auto result = verify(root, context, 0, max_plies, 0);
        if (result == HistoryMateCertificateStatus::Verified) bound_ = deepest_mate_;
        return result;
    }
    std::uint64_t nodes_searched() const { return nodes_; }
    // 未検証の場合は-1。最短手数でなく、証明した詰み手数の上限。
    int mate_bound() const { return bound_; }

   private:
    HistoryMateCertificateStatus verify(Position& pos, HistorySearchContext& context, std::size_t index,
                                        int remaining, int ply) {
        if (stop_ && stop_->load(std::memory_order_relaxed)) return HistoryMateCertificateStatus::Stopped;
        if (nodes_ >= limit_) return HistoryMateCertificateStatus::NodeLimit;
        ++nodes_;
        if (index >= certificate_->size()) return HistoryMateCertificateStatus::Invalid;
        const auto& node = (*certificate_)[index];
        const bool attacking = pos.side_to_move() == attacker_;
        if (!attacking && !pos.checkers()) return HistoryMateCertificateStatus::Invalid;
        const MoveList<LEGAL_ALL> legal(pos);
        if (!attacking && legal.size() == 0) {
            if (!node.children.empty()) return HistoryMateCertificateStatus::Invalid;
            deepest_mate_ = std::max(deepest_mate_, ply);
            return HistoryMateCertificateStatus::Verified;
        }
        if (remaining == 0) return HistoryMateCertificateStatus::PlyLimit;
        if ((attacking && node.children.size() != 1) || (!attacking && node.children.size() != legal.size()))
            return HistoryMateCertificateStatus::Invalid;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (!pos.remaining_state_capacity()) return HistoryMateCertificateStatus::HistoryUnsupported;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        std::vector<Move> seen;
        for (const auto child_index : node.children)
        {
            if (child_index >= certificate_->size()) return HistoryMateCertificateStatus::Invalid;
            const Move move = (*certificate_)[child_index].move;
            if (std::find(legal.begin(), legal.end(), move) == legal.end()
                || std::find(seen.begin(), seen.end(), move) != seen.end()
                || (attacking && !pos.gives_check(move)))
                return HistoryMateCertificateStatus::Invalid;
            seen.push_back(move);
            pos.do_move(move);
            const auto entered = context.enter(pos);
            HistoryMateCertificateStatus result;
            if (entered == HistoryStatus::Fourfold)
                result = HistoryMateCertificateStatus::Cycle;
            else if (entered != HistoryStatus::Ready)
                result = HistoryMateCertificateStatus::HistoryUnsupported;
            else
            {
                result = verify(pos, context, child_index, remaining - 1, ply + 1);
                if (!context.leave(pos)) result = HistoryMateCertificateStatus::HistoryUnsupported;
            }
            pos.undo_move(move);
            if (result != HistoryMateCertificateStatus::Verified) return result;
        }
        return HistoryMateCertificateStatus::Verified;
    }

    const std::vector<HistoryMateCertificateNode>* certificate_ = nullptr;
    const std::atomic<bool>* stop_ = nullptr;
    Color attacker_ = BLACK;
    std::uint64_t nodes_ = 0, limit_ = 0;
    int bound_ = -1, deepest_mate_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_MATE_CERTIFICATE_H_INCLUDED
