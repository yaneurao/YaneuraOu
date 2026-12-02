// テスト専用main。非公開の詰将棋エンジンを２つ生成するため実装を読み込む。
#include "../engine/yaneuraou-mate-engine/yaneuraou-mate-search.cpp"

#include "../attacks.h"
#include "../bitboard.h"
#include "../position.h"
#include "../usi.h"

#include <iostream>
#include <sstream>

using namespace YaneuraOu;

namespace {
void set_option(IEngine& engine, const std::string& name, const std::string& value) {
    std::istringstream args("name " + name + " value " + value);
    engine.get_options().setoption(args);
}

bool search(IEngine& engine, const char* sfen) {
    if (engine.set_position(sfen, {}))
        return false;
    Search::LimitsType limits;
    limits.mate = 5000;
    limits.startTime = now();
    engine.go(limits);
    engine.wait_for_search_finished();
    return true;
}
} // namespace

int main(int argc, char** argv) {
    CommandLine::g.set_arg(argc, argv);
    Bitboards::init();
    Attacks::init();
    Position::init();

    // ラッパー経由の停止・解除が探索本体まで伝わることを確認する。
    Mate::Dfpn::MateDfpnSolver solver(Mate::Dfpn::DfpnSolverType::Node32bit);
    solver.alloc(8);
    Position position;
    position.set("3sks3/9/4+P4/9/9/+B8/9/9/9 b S2rb4gs4n4l17p 1");
    solver.dfpn_stop(true);
    solver.mate_dfpn(position, 100000);
    if (solver.get_nodes_searched() > 1) {
        std::cerr << "stopped solver continued searching: " << solver.get_nodes_searched() << '\n';
        return 1;
    }
    solver.dfpn_stop(false);
    solver.mate_dfpn(position, 100000);
    if (solver.get_nodes_searched() <= 1) {
        std::cerr << "solver did not resume searching\n";
        return 1;
    }

    // 実際に探索が進んでから別スレッドで停止する。
    solver.alloc(32);
    if (!solver.get_current_pv().empty()) {
        std::cerr << "reallocated solver retained its previous PV\n";
        return 1;
    }
    position.set("4k4/9/PPPPPPPPP/9/9/9/9/9/9 b B4L2rb4g4s4n9p 1");
    std::atomic_bool finished{false};
    Move stoppedMove = Move::resign();
    std::thread searchThread([&] {
        stoppedMove = solver.mate_dfpn(position, 0);
        finished = true;
    });
    bool sawCurrentPv = false;
    do {
        sawCurrentPv |= !solver.get_current_pv().empty();
        std::this_thread::yield();
    } while ((solver.get_nodes_searched() < 512 || !sawCurrentPv) && !finished);
    bool stoppedDuringSearch = !finished;
    solver.dfpn_stop(true);
    searchThread.join();
    if (!stoppedDuringSearch || stoppedMove != Move::none() || !sawCurrentPv) {
        std::cerr << "could not stop an active solver search\n";
        return 1;
    }
    solver.dfpn_stop(false);

    Search::YaneuraOuMateEngine first, second;
    USIEngine firstUsi(first), secondUsi(second);
    IEngine& firstEngine = first;
    IEngine& secondEngine = second;
    const auto positionCommand = [](IEngine& engine, const std::string& command) {
        std::istringstream input(command);
        return USIEngine::set_position(engine, input);
    };
    if (first.has_startpos_origin() || second.has_startpos_origin()
        || positionCommand(firstEngine, "startpos moves 7g7f 3c3d") || !first.has_startpos_origin()
        || second.has_startpos_origin()
        || positionCommand(secondEngine, "startpos moves 2g2f") || !second.has_startpos_origin()
        || positionCommand(firstEngine, "sfen " + StartSFEN) || first.has_startpos_origin()
        || !second.has_startpos_origin()
        || positionCommand(firstEngine, "startpos") || !first.has_startpos_origin()
        || !positionCommand(firstEngine, "startpos moves invalid") || first.has_startpos_origin()
        || positionCommand(firstEngine, "startpos") || firstEngine.flip() || first.has_startpos_origin()
        || positionCommand(firstEngine, "startpos") || firstEngine.set_position(StartSFEN, {})
        || first.has_startpos_origin()) {
        std::cerr << "incorrect USI startpos provenance\n";
        return 1;
    }
    for (auto* engine : {&firstEngine, &secondEngine}) {
        set_option(*engine, "NumaPolicy", "none");
        set_option(*engine, "Threads", "1");
        set_option(*engine, "USI_Hash", "8");
    }

    firstEngine.isready();
    if (firstEngine.set_position("4k4/9/PPPPPPPPP/9/9/9/9/9/9 b B4L2rb4gs4n9p 1", {}))
        return 1;
    Search::LimitsType activeLimits;
    activeLimits.startTime = now();
    firstEngine.go(activeLimits);
    while (first.get_generic_threads()->nodes_searched() < 512
           && !first.get_generic_threads()->is_idle())
        std::this_thread::yield();
    const bool engineWasSearching = !first.get_generic_threads()->is_idle();
    firstEngine.stop();
    firstEngine.wait_for_search_finished();
    if (!engineWasSearching) {
        std::cerr << "mate engine finished before the active-search stop test\n";
        return 1;
    }

    // 即時停止後も、同じエンジンで再び探索できる。
    if (firstEngine.set_position("3sks3/9/4+P4/9/9/+B8/9/9/9 b S2rb4gs4n4l17p 1", {}))
        return 1;
    Search::LimitsType stoppedLimits;
    stoppedLimits.startTime = now();
    firstEngine.go(stoppedLimits);
    firstEngine.stop();
    firstEngine.wait_for_search_finished();
    // 短い制限時間でも、時間内に解けた結果をtimeoutにしない。
    if (firstEngine.set_position("3sks3/9/4+P4/9/9/+B8/9/9/9 b S2rb4gs4n4l17p 1", {}))
        return 1;
    Search::LimitsType timedLimits;
    timedLimits.mate = 80;
    timedLimits.startTime = now();
    std::ostringstream timedOutput;
    auto* originalOutput = std::cout.rdbuf(timedOutput.rdbuf());
    firstEngine.go(timedLimits);
    firstEngine.wait_for_search_finished();
    std::cout.rdbuf(originalOutput);
    if (timedOutput.str().find("checkmate 9f5b ") == std::string::npos) {
        std::cerr << "short timed mate search failed: " << timedOutput.str();
        return 1;
    }
    if (!search(firstEngine, "3sks3/9/4+P4/9/9/+B8/9/9/9 b S2rb4gs4n4l17p 1"))
        return 1;
    const auto firstNodes = first.get_generic_threads()->nodes_searched();
    if (!firstNodes) {
        std::cerr << "first engine did not search\n";
        return 1;
    }

    // もう一方の初期化・探索は最初のエンジンの探索結果に影響しない。
    secondEngine.isready();
    if (first.get_generic_threads()->nodes_searched() != firstNodes) {
        std::cerr << "initializing the second engine changed the first engine's nodes\n";
        return 1;
    }
    if (!search(secondEngine, "7nl/7k1/6p2/6S1p/9/9/9/9/9 b GS2r2b3g2s3n3l16p 1"))
        return 1;
    const auto secondNodes = second.get_generic_threads()->nodes_searched();
    if (!secondNodes || first.get_generic_threads()->nodes_searched() != firstNodes) {
        std::cerr << "searching with the second engine changed the first engine's nodes\n";
        return 1;
    }

    firstEngine.isready();
    if (second.get_generic_threads()->nodes_searched() != secondNodes) {
        std::cerr << "reinitializing the first engine changed the second engine's nodes\n";
        return 1;
    }

    // それぞれ１スレッドに設定したエンジンを同時に探索させる。
    if (firstEngine.set_position("3sks3/9/4+P4/9/9/+B8/9/9/9 b S2rb4gs4n4l17p 1", {})
        || secondEngine.set_position("7nl/7k1/6p2/6S1p/9/9/9/9/9 b GS2r2b3g2s3n3l16p 1", {}))
        return 1;
    Search::LimitsType firstLimits, secondLimits;
    firstLimits.mate = secondLimits.mate = 5000;
    firstLimits.startTime = secondLimits.startTime = now();
    firstEngine.go(firstLimits);
    secondEngine.go(secondLimits);
    firstEngine.wait_for_search_finished();
    secondEngine.wait_for_search_finished();
    if (!first.get_generic_threads()->nodes_searched()
        || !second.get_generic_threads()->nodes_searched()) {
        std::cerr << "concurrent mate engines did not both search\n";
        return 1;
    }
    std::cout << "independent mate engine instances passed\n";
}
