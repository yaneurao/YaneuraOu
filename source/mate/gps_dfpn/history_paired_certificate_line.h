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
inline PairedLineStatus combine_verified_history_certificates(
    const std::vector<HistoryMateCertificateNode>& mate,
    const std::vector<HistoryMateCertificateNode>& refutation,
    int refuted_plies, std::vector<Move>& output, const std::atomic<bool>* stop = nullptr) {
    output.clear();
    if (stop && stop->load(std::memory_order_relaxed)) return PairedLineStatus::Stopped;
    if (refuted_plies < 1 || !(refuted_plies & 1) || refuted_plies > std::numeric_limits<int>::max() - 2
        || mate.empty() || refutation.empty() || mate[0].move != Move::none() || refutation[0].move != Move::none()
        || mate.size() < std::size_t(refuted_plies) + 3 || refutation.size() < std::size_t(refuted_plies) + 1)
        return PairedLineStatus::Invalid;

    std::vector<Move> line;
    line.reserve(std::size_t(refuted_plies) + 2);
    std::size_t mate_index = 0, ref_index = 0;
    const auto matching_child = [](const auto& tree, std::size_t parent, Move move, std::size_t& result) {
        bool found = false;
        for (const auto child : tree[parent].children) {
            if (child >= tree.size()) return false;
            if (tree[child].move == move) {
                if (found) return false;
                found = true;
                result = child;
            }
        }
        return found;
    };
    for (int ply = 0; ply < refuted_plies + 2; ++ply) {
        if (stop && stop->load(std::memory_order_relaxed)) return PairedLineStatus::Stopped;
        const auto& mate_children = mate[mate_index].children;
        for (const auto child : mate_children)
            if (child >= mate.size()) return PairedLineStatus::Invalid;
        std::size_t next_mate = 0, next_ref = 0;
        Move move = Move::none();
        if (!(ply & 1)) {
            if (mate_children.size() != 1) return PairedLineStatus::Invalid;
            next_mate = mate_children[0];
            move = mate[next_mate].move;
            if (ply < refuted_plies && !matching_child(refutation, ref_index, move, next_ref))
                return PairedLineStatus::Invalid;
        } else if (ply < refuted_plies) {
            const auto& children = refutation[ref_index].children;
            if (children.size() != 1 || children[0] >= refutation.size()) return PairedLineStatus::Invalid;
            next_ref = children[0];
            move = refutation[next_ref].move;
            if (!matching_child(mate, mate_index, move, next_mate)) return PairedLineStatus::Invalid;
        } else {
            if (!refutation[ref_index].children.empty() || mate_children.empty()) return PairedLineStatus::Invalid;
            next_mate = mate_children[0];
            move = mate[next_mate].move;
        }
        if (!move.is_ok()) return PairedLineStatus::Invalid;
        line.push_back(move);
        mate_index = next_mate;
        if (ply < refuted_plies) ref_index = next_ref;
    }
    if (!mate[mate_index].children.empty()) return PairedLineStatus::Invalid;
    output = std::move(line);
    return PairedLineStatus::Complete;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_PAIRED_CERTIFICATE_LINE_H_INCLUDED
