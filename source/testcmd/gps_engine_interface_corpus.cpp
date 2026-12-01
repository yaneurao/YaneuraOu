// Direct GPS solver reference for the USI corpus comparison tool.
#include "../attacks.h"
#include "../bitboard.h"
#include "../mate/gps_dfpn/engine_solver.h"
#include "../position.h"
#include "../usi.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <string>

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

int main() {
    Bitboards::init();
    Attacks::init();
    Position::init();
    Mate::init();
    auto pos = std::make_unique<Position>();
    ExperimentalEngineSolver solver;
    solver.alloc(8);
    std::string sfen;
    std::size_t index = 0;
    while (std::getline(std::cin, sfen))
    {
        if (pos->set(sfen).has_value())
        {
            std::cerr << "Invalid SFEN at line " << index + 1 << '\n';
            return 1;
        }
        const auto key = pos->key();
        const auto before = pos->sfen();
        const auto maxPly = std::min<std::int64_t>(std::int64_t(pos->game_ply()) + 49,
                                                    std::numeric_limits<int>::max());
        solver.set_max_game_ply(static_cast<int>(maxPly));
        const Move move = solver.mate_dfpn(*pos, 5000);
        const std::string result = move == Move::none() ? "none"
                                 : move == Move::null() ? "nomate"
                                                       : USIEngine::move(solver.get_pv());
        std::cout << index++ << '\t' << solver.get_nodes_searched() << '\t'
                  << (pos->key() == key && pos->sfen() == before) << '\t' << result << '\n';
    }
}
