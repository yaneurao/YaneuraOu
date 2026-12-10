// Bounded scratch for selecting a candidate depth from a certificate.
#ifndef GPS_DFPN_BOUNDED_CERTIFICATE_CANDIDATE_H_INCLUDED
#define GPS_DFPN_BOUNDED_CERTIFICATE_CANDIDATE_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "bounded_arena.h"
#include "history_mate_certificate.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class CertificateCandidateStatus { Complete, Invalid, Stopped, MemoryLimit };
struct CertificateCandidateResult {
    CertificateCandidateStatus status = CertificateCandidateStatus::Invalid;
    int depth = -1;
};

// 試験用。max_pliesを制限して再帰のスタックも有限にする。
// 形状から候補を得るだけで、詰みの証明には別の検証が必要。
template<typename View>
inline CertificateCandidateResult bounded_certificate_candidate_view_in_arena(
    const View& nodes, int max_plies, BoundedArena& arena,
    const std::atomic<bool>* stop = nullptr) {
    using Status = CertificateCandidateStatus;
    if (stop && stop->load(std::memory_order_relaxed)) return {Status::Stopped, -1};
    if (!nodes.size() || nodes.move(0) != Move::none() || max_plies < 0 || max_plies > 127)
        return {Status::Invalid, -1};
    auto* visited = static_cast<std::uint8_t*>(arena.allocate(nodes.size()));
    if (!visited) return {Status::MemoryLimit, -1};
    std::fill_n(visited, nodes.size(), std::uint8_t{0});
    std::size_t count = 0;
    int deepest = 0;
    const auto visit = [&](const auto& self, std::size_t index, int depth) -> Status {
        if (stop && stop->load(std::memory_order_relaxed)) return Status::Stopped;
        if (index >= nodes.size() || visited[index] || depth > max_plies) return Status::Invalid;
        visited[index] = 1;
        ++count;
        if (!nodes.child_count(index)) deepest = std::max(deepest, depth);
        else {
            if (depth == max_plies) return Status::Invalid;
            for (std::size_t i = 0; i < nodes.child_count(index); ++i) {
                const auto status = self(self, nodes.child(index, i), depth + 1);
                if (status != Status::Complete) return status;
            }
        }
        return Status::Complete;
    };
    auto status = visit(visit, 0, 0);
    if (status == Status::Complete && count != nodes.size()) status = Status::Invalid;
    arena.release(visited);
    return {status, status == Status::Complete ? deepest : -1};
}

template<typename View>
inline CertificateCandidateResult bounded_certificate_candidate_view(
    const View& nodes, int max_plies, std::size_t scratch_bytes,
    const std::atomic<bool>* stop = nullptr) {
    if (stop && stop->load(std::memory_order_relaxed)) return {CertificateCandidateStatus::Stopped, -1};
    if (!nodes.size() || nodes.move(0) != Move::none() || max_plies < 0 || max_plies > 127)
        return {CertificateCandidateStatus::Invalid, -1};
    constexpr auto overhead = BoundedArena::max_allocation_overhead();
    const auto largest = std::numeric_limits<std::size_t>::max();
    const auto needed = nodes.size() > largest - overhead ? largest : nodes.size() + overhead;
    BoundedArena arena(std::min(scratch_bytes, needed));
    return bounded_certificate_candidate_view_in_arena(nodes, max_plies, arena, stop);
}

inline CertificateCandidateResult bounded_certificate_candidate(
    const std::vector<HistoryMateCertificateNode>& nodes, int max_plies, std::size_t scratch_bytes,
    const std::atomic<bool>* stop = nullptr) {
    return bounded_certificate_candidate_view(HistoryMateCertificateVectorView{nodes}, max_plies, scratch_bytes, stop);
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_BOUNDED_CERTIFICATE_CANDIDATE_H_INCLUDED
