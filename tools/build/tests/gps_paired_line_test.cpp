// Structural checks for combining already verified mate and refutation trees.
#include "../../../source/mate/gps_dfpn/history_paired_certificate_line.h"

#include <atomic>
#include <vector>

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

int main() {
    const Move a(1), b(2), c(3), d(4), e(5), other(6);
    const std::vector<HistoryMateCertificateNode> mate{
        {Move::none(), {1}}, {a, {2, 5}}, {b, {3}}, {c, {4}}, {d, {7}},
        {other, {6}}, {other, {}}, {e, {}}};
    const std::vector<HistoryMateCertificateNode> refutation{
        {Move::none(), {1}}, {a, {2}}, {b, {3}}, {c, {}}};
    std::vector<Move> output;
    if (combine_verified_history_certificates(mate, refutation, 3, output) != PairedLineStatus::Complete
        || output != std::vector<Move>{a, b, c, d, e}) return 1;
    auto invalid = refutation;
    invalid[1].children = {2, 2};
    if (combine_verified_history_certificates(mate, invalid, 3, output) != PairedLineStatus::Invalid
        || !output.empty()) return 2;
    invalid = refutation;
    invalid[2].children = {999};
    if (combine_verified_history_certificates(mate, invalid, 3, output) != PairedLineStatus::Invalid
        || !output.empty()) return 3;
    if (combine_verified_history_certificates(mate, refutation, 2, output) != PairedLineStatus::Invalid
        || !output.empty()) return 4;
    std::atomic<bool> stop{true};
    if (combine_verified_history_certificates(mate, refutation, 3, output, &stop) != PairedLineStatus::Stopped
        || !output.empty()) return 5;
    return 0;
}
