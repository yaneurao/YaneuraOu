// Diagnostic driver for GPS_DIRECT_CHECKS_VERIFY. See README.md.
// Input: label<TAB>SFEN, one position per line. One solver and one worker.
#include "attacks.h"
#include "bitboard.h"
#include "position.h"
#include "mate/mate.h"
#include "mate/gps_dfpn/parallel_engine_solver.h"
#include "usi.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>

#if !defined(GPS_DIRECT_CHECKS_VERIFY)
#error GPS_DIRECT_CHECKS_VERIFY is required
#endif

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

int main(int argc, char** argv) {
    if (argc > 2) {
        std::cerr << "usage: gps_direct_check_coverage [hash_mib]\n";
        return 2;
    }
    const auto hash_mib = argc == 2 ? std::strtoull(argv[1], nullptr, 10) : 4096;
    if (!hash_mib) return 2;
    Bitboards::init();
    Attacks::init();
    Position::init();
    Mate::init();
    ParallelPositionEngineSolver solver;
    solver.alloc(hash_mib);
    solver.set_parallel_executor(1, [](std::size_t count, const PositionParallelTask& task) {
        for (std::size_t i = 0; i < count; ++i) task(i);
    });
    std::cout << "label\tnodes\tapplied\tattempts\tinvalid_effect\tin_check\tmissing_king"
                 "\tlong_piece\topen_check\tother\tnumber_mismatch\trook_dragon"
                 "\tbishop_horse\tlance\tonly_rook\tonly_bishop\tonly_lance"
                 "\tonly_rook_no_open\tonly_bishop_no_open\tonly_lance_no_open\tbestmove\n";
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto tab = line.find('\t');
        if (tab == std::string::npos) return 2;
        auto pos = std::make_unique<Position>();
        if (pos->set(line.substr(tab + 1)).has_value()) return 2;
        const auto before = direct_checks_verified.load(std::memory_order_relaxed);
        std::array<std::uint64_t, static_cast<std::size_t>(DirectChecksDiagnostic::Count)> stats{};
        for (std::size_t i = 0; i < stats.size(); ++i)
            stats[i] = direct_checks_diagnostics[i].load(std::memory_order_relaxed);
        const Move best = solver.mate_dfpn(*pos, 0);
        std::cout << line.substr(0, tab) << '\t' << solver.get_nodes_searched() << '\t'
                  << direct_checks_verified.load(std::memory_order_relaxed) - before;
        for (std::size_t i = 0; i < stats.size(); ++i)
            std::cout << '\t' << direct_checks_diagnostics[i].load(std::memory_order_relaxed) - stats[i];
        std::cout << '\t' << USIEngine::move(best) << '\n';
    }
}
