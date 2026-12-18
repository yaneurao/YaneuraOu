// Reference for OSL Dfpn::generateCheck, including its final segment ordering.
// Build against OpenShogiLib 3528a3f32230b4595ce9c383d3e19a8d3c662377.
// Input: one SFEN per line. Output: zero-based index, supported, moves, pawn-mate flag.
#include "osl/checkmate/dfpn.h"
#include "osl/oslConfig.h"
#include "osl/usi.h"

#include <cstddef>
#include <exception>
#include <iostream>
#include <string>

int main() {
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
            osl::checkmate::Dfpn::DfpnMoveVector moves;
            bool pawn_mate = false;
            if (turn == osl::BLACK)
                osl::checkmate::Dfpn::generateCheck<osl::BLACK>(state, moves, pawn_mate);
            else
                osl::checkmate::Dfpn::generateCheck<osl::WHITE>(state, moves, pawn_mate);
            std::cout << index++ << "\t1\t";
            for (const auto move : moves)
                std::cout << osl::usi::show(move) << ' ';
            std::cout << '\t' << pawn_mate << '\n';
        } catch (const std::exception& e) {
            std::cerr << "invalid SFEN at line " << index + 1 << ": " << e.what() << '\n';
            return 1;
        }
    }
}
