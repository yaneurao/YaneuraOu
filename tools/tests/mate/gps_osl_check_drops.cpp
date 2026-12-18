// Reference check drops from OpenShogiLib AddEffectWithEffect.
// Build against OSL commit 3528a3f32230b4595ce9c383d3e19a8d3c662377; see README.md.
// Input: one SFEN per line. Output: zero-based index, supported, drops, pawn-mate flag.
#include "osl/oslConfig.h"
#include "osl/usi.h"
#include "osl/move_generator/addEffectWithEffect.h"

#include <exception>
#include <iostream>
#include <string>
#include <string_view>

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--all")) {
        std::cerr << "usage: gps_osl_check_drops [--all]\n";
        return 2;
    }
    const bool all = argc == 2;
    osl::OslConfig::setUp();
    std::string line;
    std::size_t index = 0;
    while (std::getline(std::cin, line)) {
        try {
            const auto state = osl::usi::makeState("sfen " + line);
            const auto turn = state.turn();
            if (state.inCheck(turn) || !state.kingSquare(osl::alt(turn)).isOnBoard()) {
                std::cout << index++ << "\t0\t\t0\n";
                continue;
            }
            osl::MoveVector moves;
            bool pawn_mate = false;
            osl::move_generator::GenerateAddEffectWithEffect::generate<true>(
                turn, state, state.kingSquare(osl::alt(turn)), moves, pawn_mate);
            std::cout << index++ << "\t1\t";
            for (const auto move : moves)
                if (all || move.isDrop())
                    std::cout << osl::usi::show(move) << ' ';
            std::cout << '\t' << pawn_mate << '\n';
        } catch (const std::exception& e) {
            std::cerr << "invalid SFEN at line " << index + 1 << ": " << e.what() << '\n';
            return 1;
        }
    }
}
