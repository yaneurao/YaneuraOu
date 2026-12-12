// Timed single-position driver for OpenShogiLib 3528a3f (OSL_SMP).
// The caller enforces the wall-clock timeout and collects crashes.
#include "osl/checkmate/dfpnParallel.h"
#include "osl/oslConfig.h"
#include "osl/usi.h"
#include "osl/hashKey.h"
#include "osl/pathEncoding.h"
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const auto threads = std::strtoul(argv[1], nullptr, 10);
    if (!threads) return 2;
    std::string sfen;
    if (!std::getline(std::cin, sfen)) return 2;
    try {
        osl::OslConfig::setUp();
        // 本家のdfpnstatと同じ1600手。ノード数による打ち切りは設けない。
        osl::OslConfig::setDfpnMaxDepth(1600);
        // 他の詰探索と同じ4 GiBを、本家のメモリ使用率判定に指定する。
        osl::OslConfig::setMemoryUseLimit(std::size_t{4096} * 1024 * 1024);
        auto state = osl::usi::makeState("sfen " + sfen);
        osl::checkmate::DfpnTable table(state.turn());
        osl::checkmate::DfpnParallel solver(threads);
        solver.setTable(&table);
        osl::Move best;
        std::vector<osl::Move> pv;
        const auto start = std::chrono::steady_clock::now();
        const auto result = solver.hasCheckmateMove(state, osl::HashKey(state), osl::PathEncoding(state.turn()),
                                                     std::numeric_limits<std::size_t>::max(), best, osl::Move(), &pv);
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
        std::cout << "result\t" << (result.isCheckmateSuccess() ? "mate" : result.isCheckmateFail() ? "nomate" : "unknown")
                  << '\t' << ms << '\t' << solver.nodeCount() << '\t';
        if (pv.empty() && best.isNormal()) std::cout << osl::usi::show(best);
        else for (std::size_t i = 0; i < pv.size(); ++i) std::cout << (i ? " " : "") << osl::usi::show(pv[i]);
        std::cout << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error\t" << e.what() << std::endl;
        return 1;
    }
}
