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

struct RefutationVisitedScratch { std::uint8_t* data; std::size_t size; };

// 攻方の全合法王手と、玉方の詰まない応手1つを検査する。
// Verifiedは指定手数以内の反証であり、将棋全体の不詰を意味しない。
class HistoryRefutationCertificateVerifier {
   public:
    HistoryMateCertificateStatus run(Position& root, const std::vector<ExactHistoryPosition>& trace,
                                     const std::vector<HistoryMateCertificateNode>& certificate,
                                     int max_plies, std::uint64_t node_limit, std::size_t history_limit,
                                     const std::atomic<bool>* stop = nullptr) {
        return run_view(root, trace, HistoryMateCertificateVectorView{certificate}, max_plies,
                        node_limit, history_limit, stop);
    }
    // 読み出し専用ビューで検証し、証明木のvectorへの展開を不要にする。
    template<typename View>
    HistoryMateCertificateStatus run_view(Position& root, const std::vector<ExactHistoryPosition>& trace,
                                          const View& certificate, int max_plies,
                                          std::uint64_t node_limit, std::size_t history_limit,
                                          const std::atomic<bool>* stop = nullptr) {
        return run_impl(root, trace, certificate, max_plies, node_limit, history_limit, stop, nullptr, 0, false);
    }
    // visitedだけを呼び出し側の領域に収める。証明木とは重ならない領域を渡す。
    // 履歴や局面の作業領域は含まない。
    template<typename View>
    HistoryMateCertificateStatus run_view_bounded(Position& root, const std::vector<ExactHistoryPosition>& trace,
                                                  const View& certificate, int max_plies,
                                                  std::uint64_t node_limit, std::size_t history_limit,
                                                  std::uint8_t* scratch, std::size_t scratch_size,
                                                  const std::atomic<bool>* stop = nullptr) {
        return run_impl(root, trace, certificate, max_plies, node_limit, history_limit, stop,
                        scratch, scratch_size, true);
    }
    // 探索中にも参照できる。リセットは検証していないときだけ行う。
    std::uint64_t nodes_searched() const { return progress_.load(std::memory_order_relaxed); }
    void reset_progress() { progress_.store(0, std::memory_order_relaxed); }

   private:
    template<typename View>
    HistoryMateCertificateStatus run_impl(Position& root, const std::vector<ExactHistoryPosition>& trace,
                                          const View& certificate, int max_plies,
                                          std::uint64_t node_limit, std::size_t history_limit,
                                          const std::atomic<bool>* stop, std::uint8_t* scratch,
                                          std::size_t scratch_size, bool bounded) {
        nodes_ = 0;
        reset_progress();
        limit_ = node_limit;
        stop_ = stop;
        attacker_ = root.side_to_move();
        if (stop_ && stop_->load(std::memory_order_relaxed)) return HistoryMateCertificateStatus::Stopped;
        if (max_plies < 0 || !certificate.size() || certificate.move(0) != Move::none()
            || root.square<KING>(~attacker_) == SQ_NB)
            return HistoryMateCertificateStatus::Invalid;
        if (bounded && (!scratch || scratch_size < certificate.size()))
            return HistoryMateCertificateStatus::MemoryLimit;
        HistorySearchContext context(0, 0);
        const auto status = context.start(root, trace, attacker_, history_limit, static_cast<std::size_t>(max_plies));
        if (status == HistoryStatus::Fourfold) return HistoryMateCertificateStatus::Cycle;
        if (status != HistoryStatus::Ready) return HistoryMateCertificateStatus::HistoryUnsupported;
        std::vector<std::uint8_t> owned;
        if (!bounded) {
            owned.resize(certificate.size());
            scratch = owned.data();
        }
        std::fill_n(scratch, certificate.size(), std::uint8_t{0});
        const auto result = verify(root, context, certificate, 0, max_plies, scratch, certificate.size());
        if (result == HistoryMateCertificateStatus::Verified && nodes_ != certificate.size())
            return HistoryMateCertificateStatus::Invalid;
        return result;
    }
    HistoryMateCertificateStatus claim(std::size_t index, std::uint8_t* visited, std::size_t visited_size) {
        if (stop_ && stop_->load(std::memory_order_relaxed)) return HistoryMateCertificateStatus::Stopped;
        if (nodes_ >= limit_) return HistoryMateCertificateStatus::NodeLimit;
        if (index >= visited_size || visited[index]) return HistoryMateCertificateStatus::Invalid;
        visited[index] = 1;
        ++nodes_;
        progress_.store(nodes_, std::memory_order_relaxed);
        return HistoryMateCertificateStatus::Verified;
    }
    template<typename View>
    HistoryMateCertificateStatus verify(Position& pos, HistorySearchContext& context,
                                        const View& certificate,
                                        std::size_t index, int remaining, std::uint8_t* visited, std::size_t visited_size) {
        auto result = claim(index, visited, visited_size);
        if (result != HistoryMateCertificateStatus::Verified) return result;
        const auto child_count = certificate.child_count(index);
        const bool attacking = pos.side_to_move() == attacker_;
        if (!attacking && !pos.checkers()) return HistoryMateCertificateStatus::Invalid;
        // 玉方がすでに詰んでいれば、手数切れでも反証にはならない。
        const MoveList<LEGAL_ALL> legal(pos);
        if (!attacking && legal.size() == 0) return HistoryMateCertificateStatus::Invalid;
        if (remaining == 0)
            return child_count == 0 ? HistoryMateCertificateStatus::Verified : HistoryMateCertificateStatus::Invalid;
        if (attacking) {
            std::size_t checking = 0;
            for (Move move : legal) if (pos.gives_check(move)) ++checking;
            if (child_count != checking) return HistoryMateCertificateStatus::Invalid;
        } else if (child_count != 1)
            return HistoryMateCertificateStatus::Invalid;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (child_count != 0 && !pos.remaining_state_capacity()) return HistoryMateCertificateStatus::HistoryUnsupported;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        for (std::size_t ordinal = 0; ordinal < child_count; ++ordinal) {
            const auto child = certificate.child(index, ordinal);
            if (child >= certificate.size()) return HistoryMateCertificateStatus::Invalid;
            const Move move = certificate.move(child);
            if (std::find(legal.begin(), legal.end(), move) == legal.end()
                || (attacking && !pos.gives_check(move))) return HistoryMateCertificateStatus::Invalid;
            for (std::size_t previous = 0; previous < ordinal; ++previous)
                if (certificate.move(certificate.child(index, previous)) == move) return HistoryMateCertificateStatus::Invalid;
            pos.do_move(move);
            const auto entered = context.enter(pos);
            if (entered == HistoryStatus::Fourfold) {
                result = claim(child, visited, visited_size);
                if (result == HistoryMateCertificateStatus::Verified
                    && (!fourfold_definitely_not_mate(context.last_fourfold_check(), attacker_)
                        || certificate.child_count(child) != 0))
                    result = HistoryMateCertificateStatus::Cycle;
            } else if (entered != HistoryStatus::Ready)
                result = HistoryMateCertificateStatus::HistoryUnsupported;
            else {
                result = verify(pos, context, certificate, child, remaining - 1, visited, visited_size);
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
