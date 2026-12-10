// Experimental line reconstruction from independently verified proof trees.
#ifndef GPS_DFPN_HISTORY_PAIRED_CERTIFICATE_LINE_H_INCLUDED
#define GPS_DFPN_HISTORY_PAIRED_CERTIFICATE_LINE_H_INCLUDED

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "history_mate_certificate.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class PairedLineStatus { Complete, Invalid, Stopped };

// 木が同一の根・履歴を対象に、それぞれ refuted_plies + 2 手以内の詰みと
// refuted_plies 手以内の反証を証明すると、事前に独立検証されていることが前提。
// この関数は木の対応だけを検査し、合法性・全候補・各証明を再検証しない。
template<typename MateView, typename RefutationView>
inline PairedLineStatus combine_verified_history_certificate_views(
    const MateView& mate, const RefutationView& refutation,
    int refuted_plies, std::vector<Move>& output, const std::atomic<bool>* stop = nullptr) {
    output.clear();
    if (stop && stop->load(std::memory_order_relaxed)) return PairedLineStatus::Stopped;
    if (refuted_plies < 1 || !(refuted_plies & 1) || refuted_plies > std::numeric_limits<int>::max() - 2
        || !mate.size() || !refutation.size() || mate.move(0) != Move::none() || refutation.move(0) != Move::none()
        || mate.size() < std::size_t(refuted_plies) + 3 || refutation.size() < std::size_t(refuted_plies) + 1)
        return PairedLineStatus::Invalid;

    std::vector<Move> line;
    line.reserve(std::size_t(refuted_plies) + 2);
    std::size_t mate_index = 0, ref_index = 0;
    const auto matching_child = [](const auto& tree, std::size_t parent, Move move, std::size_t& result) {
        bool found = false;
        for (std::size_t i = 0; i < tree.child_count(parent); ++i) {
            const auto child = tree.child(parent, i);
            if (child >= tree.size()) return false;
            if (tree.move(child) == move) {
                if (found) return false;
                found = true;
                result = child;
            }
        }
        return found;
    };
    for (int ply = 0; ply < refuted_plies + 2; ++ply) {
        if (stop && stop->load(std::memory_order_relaxed)) return PairedLineStatus::Stopped;
        const auto mate_child_count = mate.child_count(mate_index);
        for (std::size_t i = 0; i < mate_child_count; ++i)
            if (mate.child(mate_index, i) >= mate.size()) return PairedLineStatus::Invalid;
        std::size_t next_mate = 0, next_ref = 0;
        Move move = Move::none();
        if (!(ply & 1)) {
            if (mate_child_count != 1) return PairedLineStatus::Invalid;
            next_mate = mate.child(mate_index, 0);
            move = mate.move(next_mate);
            if (ply < refuted_plies && !matching_child(refutation, ref_index, move, next_ref))
                return PairedLineStatus::Invalid;
        } else if (ply < refuted_plies) {
            if (refutation.child_count(ref_index) != 1
                || refutation.child(ref_index, 0) >= refutation.size()) return PairedLineStatus::Invalid;
            next_ref = refutation.child(ref_index, 0);
            move = refutation.move(next_ref);
            if (!matching_child(mate, mate_index, move, next_mate)) return PairedLineStatus::Invalid;
        } else {
            if (refutation.child_count(ref_index) != 0 || !mate_child_count) return PairedLineStatus::Invalid;
            next_mate = mate.child(mate_index, 0);
            move = mate.move(next_mate);
        }
        if (!move.is_ok()) return PairedLineStatus::Invalid;
        line.push_back(move);
        mate_index = next_mate;
        if (ply < refuted_plies) ref_index = next_ref;
    }
    if (mate.child_count(mate_index) != 0) return PairedLineStatus::Invalid;
    output = std::move(line);
    return PairedLineStatus::Complete;
}

// 既存のvector形式も同じビュー処理を使う。
inline PairedLineStatus combine_verified_history_certificates(
    const std::vector<HistoryMateCertificateNode>& mate,
    const std::vector<HistoryMateCertificateNode>& refutation,
    int refuted_plies, std::vector<Move>& output, const std::atomic<bool>* stop = nullptr) {
    return combine_verified_history_certificate_views(HistoryMateCertificateVectorView{mate},
        HistoryMateCertificateVectorView{refutation}, refuted_plies, output, stop);
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_PAIRED_CERTIFICATE_LINE_H_INCLUDED
