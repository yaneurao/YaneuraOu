// Compare vector and bounded flat views of paired proof trees.
#include "../../../source/mate/gps_dfpn/bounded_certificate_candidate.h"
#include "../../../source/mate/gps_dfpn/bounded_certificate_scratch.h"
#include "../../../source/mate/gps_dfpn/history_paired_certificate_line.h"

#include <atomic>
#include <limits>
#include <vector>

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

bool fill(BoundedCertificateScratch& dst, const std::vector<HistoryMateCertificateNode>& src) {
    for (std::size_t i = 0; i < src.size(); ++i) {
        std::size_t index;
        if (!dst.append(src[i].move, src[i].children.size(), index) || index != i) return false;
    }
    for (std::size_t i = 0; i < src.size(); ++i)
        for (std::size_t j = 0; j < src[i].children.size(); ++j)
            if (!dst.set_child(i, j, src[i].children[j])) return false;
    return dst.complete();
}

int main() {
    const Move a(1), b(2), c(3), d(4), e(5), other(6);
    const std::vector<HistoryMateCertificateNode> mate{
        {Move::none(), {1}}, {a, {2, 5}}, {b, {3}}, {c, {4}}, {d, {7}},
        {other, {6}}, {other, {}}, {e, {}}};
    const std::vector<HistoryMateCertificateNode> refutation{
        {Move::none(), {1}}, {a, {2}}, {b, {3}}, {c, {}}};
    BoundedArena arena(4096);
    BoundedCertificateScratch flatMate(arena, mate.size(), 7), flatRef(arena, refutation.size(), 3);
    if (!fill(flatMate, mate) || !fill(flatRef, refutation)) return 1;
    std::vector<Move> expected, actual;
    if (combine_verified_history_certificates(mate, refutation, 3, expected) != PairedLineStatus::Complete
        || combine_verified_history_certificate_views(flatMate, flatRef, 3, actual) != PairedLineStatus::Complete
        || actual != expected || actual != std::vector<Move>{a, b, c, d, e}) return 2;
    auto vectorBound = bounded_certificate_candidate(mate, 5, 4096);
    auto flatBound = bounded_certificate_candidate_view(flatMate, 5, 4096);
    if (vectorBound.status != CertificateCandidateStatus::Complete || vectorBound.depth != 5
        || flatBound.status != vectorBound.status || flatBound.depth != vectorBound.depth) return 3;
    if (bounded_certificate_candidate_view(flatMate, 5, 0).status != CertificateCandidateStatus::MemoryLimit
        || bounded_certificate_candidate_view(flatMate, 4, 4096).status != CertificateCandidateStatus::Invalid) return 4;
    if (combine_verified_history_certificate_views(flatMate, flatRef, 2, actual) != PairedLineStatus::Invalid
        || !actual.empty()) return 5;
    const std::vector<HistoryMateCertificateNode> duplicateRef{
        {Move::none(), {1}}, {a, {2, 2}}, {b, {3}}, {c, {}}};
    BoundedCertificateScratch flatDuplicate(arena, duplicateRef.size(), 4);
    if (!fill(flatDuplicate, duplicateRef)
        || combine_verified_history_certificate_views(flatMate, flatDuplicate, 3, actual) != PairedLineStatus::Invalid
        || !actual.empty()) return 6;
    const std::vector<HistoryMateCertificateNode> cycle{{Move::none(), {1}}, {a, {0}}};
    BoundedCertificateScratch flatCycle(arena, cycle.size(), 2);
    if (!fill(flatCycle, cycle)
        || bounded_certificate_candidate_view(flatCycle, 5, 4096).status != CertificateCandidateStatus::Invalid) return 7;
    std::atomic<bool> stop{true};
    if (combine_verified_history_certificate_views(flatMate, flatRef, 3, actual, &stop) != PairedLineStatus::Stopped
        || !actual.empty() || bounded_certificate_candidate_view(flatMate, 5, 4096, &stop).status
                              != CertificateCandidateStatus::Stopped) return 8;
    std::atomic<std::size_t> used{0};
    BoundedArena temporary(4096, &used), empty(0);
    const auto shared = bounded_certificate_candidate_view_in_arena(flatMate, 5, temporary);
    if (shared.status != CertificateCandidateStatus::Complete || shared.depth != 5 || used.load() != 0
        || bounded_certificate_candidate_view_in_arena(flatMate, 5, empty).status != CertificateCandidateStatus::MemoryLimit
        || bounded_certificate_candidate_view_in_arena(flatCycle, 5, temporary).status != CertificateCandidateStatus::Invalid
        || used.load() != 0
        || bounded_certificate_candidate_view_in_arena(flatMate, 5, temporary, &stop).status != CertificateCandidateStatus::Stopped
        || used.load() != 0) return 9;
    if (BoundedCertificateScratch::paired_arena_bytes(1) <= BoundedCertificateScratch::paired_arena_bytes(0)
        || BoundedCertificateScratch::paired_arena_bytes(std::numeric_limits<std::size_t>::max())
               != std::numeric_limits<std::size_t>::max()) return 10;
    return 0;
}
