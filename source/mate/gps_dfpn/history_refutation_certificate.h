// Experimental validation of a bounded refutation against a particular history.
#ifndef GPS_DFPN_HISTORY_REFUTATION_CERTIFICATE_H_INCLUDED
#define GPS_DFPN_HISTORY_REFUTATION_CERTIFICATE_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "history_bounded_proof.h"
#include "history_mate_certificate.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 攻方の全合法王手と、玉方の詰まない応手1つを検査する。
// Verifiedは指定手数以内の反証であり、将棋全体の不詰を意味しない。
class HistoryRefutationCertificateVerifier {
   public:
    HistoryMateCertificateStatus run(Position& root, const std::vector<ExactHistoryPosition>& trace,
                                     const std::vector<HistoryMateCertificateNode>& certificate,
                                     int max_plies, std::uint64_t node_limit, std::size_t history_limit,
                                     const std::atomic<bool>* stop = nullptr) {
        nodes_ = 0;
        reset_progress();
        limit_ = node_limit;
        stop_ = stop;
        attacker_ = root.side_to_move();
        if (stop_ && stop_->load(std::memory_order_relaxed)) return HistoryMateCertificateStatus::Stopped;
        if (max_plies < 0 || certificate.empty() || certificate[0].move != Move::none()
            || root.square<KING>(~attacker_) == SQ_NB)
            return HistoryMateCertificateStatus::Invalid;
        HistorySearchContext context(0, 0);
        const auto status = context.start(root, trace, attacker_, history_limit, static_cast<std::size_t>(max_plies));
        if (status == HistoryStatus::Fourfold) return HistoryMateCertificateStatus::Cycle;
        if (status != HistoryStatus::Ready) return HistoryMateCertificateStatus::HistoryUnsupported;
        std::vector<std::uint8_t> visited(certificate.size(), 0);
        const auto result = verify(root, context, certificate, 0, max_plies, visited);
        if (result == HistoryMateCertificateStatus::Verified && nodes_ != certificate.size())
            return HistoryMateCertificateStatus::Invalid;
        return result;
    }
    // 探索中にも参照できる。リセットは検証していないときだけ行う。
    std::uint64_t nodes_searched() const { return progress_.load(std::memory_order_relaxed); }
    void reset_progress() { progress_.store(0, std::memory_order_relaxed); }

   private:
    HistoryMateCertificateStatus claim(std::size_t index, std::vector<std::uint8_t>& visited) {
        if (stop_ && stop_->load(std::memory_order_relaxed)) return HistoryMateCertificateStatus::Stopped;
        if (nodes_ >= limit_) return HistoryMateCertificateStatus::NodeLimit;
        if (index >= visited.size() || visited[index]) return HistoryMateCertificateStatus::Invalid;
        visited[index] = 1;
        ++nodes_;
        progress_.store(nodes_, std::memory_order_relaxed);
        return HistoryMateCertificateStatus::Verified;
    }
    HistoryMateCertificateStatus verify(Position& pos, HistorySearchContext& context,
                                        const std::vector<HistoryMateCertificateNode>& certificate,
                                        std::size_t index, int remaining, std::vector<std::uint8_t>& visited) {
        auto result = claim(index, visited);
        if (result != HistoryMateCertificateStatus::Verified) return result;
        const auto& children = certificate[index].children;
        const bool attacking = pos.side_to_move() == attacker_;
        if (!attacking && !pos.checkers()) return HistoryMateCertificateStatus::Invalid;
        // 玉方がすでに詰んでいれば、手数切れでも反証にはならない。
        const MoveList<LEGAL_ALL> legal(pos);
        if (!attacking && legal.size() == 0) return HistoryMateCertificateStatus::Invalid;
        if (remaining == 0)
            return children.empty() ? HistoryMateCertificateStatus::Verified : HistoryMateCertificateStatus::Invalid;
        if (attacking) {
            std::size_t checking = 0;
            for (Move move : legal) if (pos.gives_check(move)) ++checking;
            if (children.size() != checking) return HistoryMateCertificateStatus::Invalid;
        } else if (children.size() != 1)
            return HistoryMateCertificateStatus::Invalid;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (!children.empty() && !pos.remaining_state_capacity()) return HistoryMateCertificateStatus::HistoryUnsupported;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        for (std::size_t ordinal = 0; ordinal < children.size(); ++ordinal) {
            const auto child = children[ordinal];
            if (child >= certificate.size()) return HistoryMateCertificateStatus::Invalid;
            const Move move = certificate[child].move;
            if (std::find(legal.begin(), legal.end(), move) == legal.end()
                || (attacking && !pos.gives_check(move))) return HistoryMateCertificateStatus::Invalid;
            for (std::size_t previous = 0; previous < ordinal; ++previous)
                if (certificate[children[previous]].move == move) return HistoryMateCertificateStatus::Invalid;
            pos.do_move(move);
            const auto entered = context.enter(pos);
            if (entered == HistoryStatus::Fourfold) {
                result = claim(child, visited);
                if (result == HistoryMateCertificateStatus::Verified
                    && (!fourfold_definitely_not_mate(context.last_fourfold_check(), attacker_)
                        || !certificate[child].children.empty()))
                    result = HistoryMateCertificateStatus::Cycle;
            } else if (entered != HistoryStatus::Ready)
                result = HistoryMateCertificateStatus::HistoryUnsupported;
            else {
                result = verify(pos, context, certificate, child, remaining - 1, visited);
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
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_REFUTATION_CERTIFICATE_H_INCLUDED
