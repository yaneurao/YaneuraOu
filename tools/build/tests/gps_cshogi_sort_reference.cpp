// Independent comparison adapter. Compile with cshogi's src directory on the include path.
// The included implementation supplies its internal OSL-compatible sort_moves function.
#include "osl_dfpn.cpp"
#include "init.hpp"

#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main() {
    initTable();
    Position::initZobrist();
    std::string line;
    while (std::getline(std::cin, line))
    {
        const auto tab = line.find('\t');
        if (tab == std::string::npos)
            return 1;
        Position pos(line.substr(0, tab));
        std::istringstream input(line.substr(tab + 1));
        std::string token;
        std::vector<Move> moves;
        while (input >> token)
        {
            const Move move = usiToMove(pos, token);
            if (move == Move::moveNone())
                return 2;
            moves.push_back(move);
        }
        sort_moves(pos, pos.turn(), moves);
        for (Move move : moves)
            std::cout << ' ' << move.toUSI();
        std::cout << '\n';
    }
}
