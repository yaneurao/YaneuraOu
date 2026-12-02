// Independent comparison adapter. Compile with cshogi's src directory on the include path.
// The included implementation supplies its internal OSL-compatible sort_moves function.
#include "osl_dfpn.cpp"
#include "init.hpp"

#include <iostream>
#include <deque>
#include <sstream>
#include <string>
#include <vector>

void print_piece_numbers(const OslPieceNumberState& numbers) {
    for (int n = 0; n < 40; ++n)
        if (const auto* piece = numbers.piece_of_number(n))
        {
            const bool on_board = isInSquare(piece->square);
            std::cout << n << ':' << int(piece->owner) << ':' << osl_sort_ptype(piece->ptype)
                      << ':' << (on_board ? int(makeFile(piece->square)) + 1 : 0)
                      << ':' << (on_board ? int(makeRank(piece->square)) + 1 : 0) << ' ';
        }
}

int main(int argc, char* argv[]) {
    if (argc > 2 || (argc == 2 && std::string(argv[1]) != "estimate" && std::string(argv[1]) != "checks"
                                && std::string(argv[1]) != "checks-numbered"
                                && std::string(argv[1]) != "numbers"
                                && std::string(argv[1]) != "numbertrace" && std::string(argv[1]) != "checktrace" && std::string(argv[1]) != "suittrace" && std::string(argv[1]) != "escapetrace" && std::string(argv[1]) != "escapetrace-delay" && std::string(argv[1]) != "escapetrace-cheap"
                                && std::string(argv[1]) != "drop-phases"
                                && std::string(argv[1]) != "board-phases"
                                && std::string(argv[1]) != "subphases"
                                && std::string(argv[1]) != "generators"
                                && std::string(argv[1]) != "raw-keys"
                                && std::string(argv[1]) != "escape-phases"
                                && std::string(argv[1]) != "escape-generated" && std::string(argv[1]) != "escape-cheap"
                                && std::string(argv[1]) != "escape-dfpn"
                                && std::string(argv[1]) != "raw-sort"))
        return 1;
    initTable();
    Position::initZobrist();
    std::string line;
    while (std::getline(std::cin, line))
    {
        if (argc == 2)
        {
            if (std::string(argv[1]) == "estimate")
            {
                const auto tab = line.find('\t');
                if (tab == std::string::npos) return 1;
                Position pos(line.substr(0, tab));
                const Color attack = pos.turn();
                const Move move = usiToMove(pos, line.substr(tab + 1));
                if (move == Move::moveNone()) return 1;
                const auto info = reset_edge_from_liberty_runtime(pos.kingSquare(oppositeColor(attack)), attack,
                                                                  make_king8_runtime_info(pos, attack));
                const auto estimate = estimate_attack_pdp(pos, attack, info, move);
                std::cout << unsigned(info.liberty) << ' ' << count_liberty_runtime(pos, attack, info, move) << ' '
                          << estimate.proof << ' ' << estimate.disproof << ' ' << attack_proof_cost(pos, attack, move) << '\n';
                continue;
            }
            if (std::string(argv[1]) == "escape-dfpn")
            {
                Position pos(line);
                const auto numbers = OslPieceNumberState::from_position(pos);
                if (!pos.inCheck() || !numbers)
                {
                    std::cout << "unsupported\n";
                    continue;
                }
                const auto moves = generate_escape_moves(pos, true, SquareNum, &*numbers);
                for (Move move : moves) std::cout << ' ' << move.toUSI();
                std::cout << '\n';
                continue;
            }
            if (std::string(argv[1]) == "escape-generated" || std::string(argv[1]) == "escape-cheap")
            {
                Position pos(line);
                if (!pos.inCheck())
                {
                    std::cout << "unsupported\n";
                    continue;
                }
                std::array<ExtMove, kMoveBufferSize> buffer;
                ExtMove* last = generateOslmateEscapeMoves(buffer.data(), pos, std::string(argv[1]) == "escape-cheap", false);
                for (const ExtMove* it = buffer.data(); it != last; ++it)
                    std::cout << ' ' << it->move.toUSI();
                std::cout << '\n';
                continue;
            }
            if (std::string(argv[1]) == "escape-phases")
            {
                const auto tab = line.find('\t');
                if (tab == std::string::npos)
                    return 1;
                Position pos(line.substr(0, tab));
                const Square king = pos.kingSquare(pos.turn());
                auto checkers = pos.checkersBB();
                const int count = checkers.popCount();
                const Square checker = count == 1 ? checkers.firstOneFromSQ11() : SquareNum;
                std::istringstream input(line.substr(tab + 1));
                std::string token;
                while (input >> token)
                {
                    const Move move = usiToMove(pos, token);
                    if (move == Move::moveNone()) return 2;
                    int phase = -1, distance = 0;
                    if (!move.isDrop() && move.from() == king) phase = 1;
                    else if (count == 1 && !move.isDrop() && move.to() == checker) phase = 0;
                    else if (count == 1 && betweenBB(king, checker).isSet(move.to()))
                    {
                        phase = move.isDrop() ? 3 : 2;
                        distance = std::max(std::abs(int(makeFile(king)) - int(makeFile(move.to()))),
                                            std::abs(int(makeRank(king)) - int(makeRank(move.to()))));
                    }
                    std::cout << token << ':' << phase;
                    if (phase >= 0) std::cout << ',' << distance;
                    std::cout << ' ';
                }
                std::cout << '\n';
                continue;
            }
            if (std::string(argv[1]) == "raw-sort")
            {
                const auto tab = line.find('\t');
                if (tab == std::string::npos)
                    return 1;
                Position pos(line.substr(0, tab));
                const auto numbers = OslPieceNumberState::from_position(pos);
                if (!numbers)
                {
                    std::cout << "unsupported\n";
                    continue;
                }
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
                const std::vector<Move> history;
                reorder_osl_numbered_check_moves(pos, moves, &pos, &history, &*numbers);
                for (Move move : moves)
                    std::cout << ' ' << move.toUSI();
                std::cout << '\n';
                continue;
            }
            if (std::string(argv[1]) == "numbertrace" || std::string(argv[1]) == "checktrace" || std::string(argv[1]) == "suittrace" || std::string(argv[1]) == "escapetrace" || std::string(argv[1]) == "escapetrace-delay" || std::string(argv[1]) == "escapetrace-cheap")
            {
                const auto tab = line.find('\t');
                if (tab == std::string::npos)
                    return 1;
                Position pos(line.substr(0, tab));
                auto numbers = OslPieceNumberState::from_position(pos);
                if (!numbers)
                {
                    std::cout << "unsupported\n";
                    continue;
                }
                const auto key = pos.getKey();
                std::vector<Move> moves;
                std::vector<OslPieceNumberState::Undo> undos;
                std::deque<StateInfo> states;
                std::istringstream input(line.substr(tab + 1));
                std::string token;
                const bool checktrace = std::string(argv[1]) == "checktrace";
                const bool suittrace = std::string(argv[1]) == "suittrace";
                const bool cheap_escape = std::string(argv[1]) == "escapetrace-cheap";
                const bool delayed_escape = std::string(argv[1]) == "escapetrace-delay" || cheap_escape;
                const bool escapetrace = std::string(argv[1]) == "escapetrace" || delayed_escape;
                const auto print_checks = [&]() {
                    bool pawn_mate = false;
                    std::vector<Move> checks;
                    const std::vector<Move> history;
                    generate_check_moves(pos, checks, &pawn_mate, nullptr, &history, &*numbers);
                    std::cout << pawn_mate << ':';
                    for (Move move : checks)
                        std::cout << ' ' << move.toUSI();
                };
                const auto print_escapes = [&]() {
                    if (!pos.inCheck())
                    {
                        std::cout << "unsupported";
                        return;
                    }
                    const Square last_to = delayed_escape && !moves.empty() ? moves.back().to() : SquareNum;
                    const auto escapes = generate_escape_moves(pos, !cheap_escape, last_to, &*numbers);
                    std::cout << "0:";
                    for (Move move : escapes) std::cout << ' ' << move.toUSI();
                };
                if (checktrace) print_checks();
                else if (suittrace) std::cout << "0:";
                else if (escapetrace) print_escapes();
                else print_piece_numbers(*numbers);
                while (input >> token)
                {
                    const Move move = usiToMove(pos, token);
                    OslPieceNumberState::Undo undo;
                    if (move == Move::moveNone() || !numbers->apply_move(move, &undo))
                        return 2;
                    states.emplace_back();
                    pos.doMove(move, states.back());
                    moves.push_back(move);
                    undos.push_back(undo);
                    std::cout << '|';
                    if (checktrace) print_checks();
                    else if (suittrace) std::cout << grand_parent_simulation_suitable(moves) << ':';
                    else if (escapetrace) print_escapes();
                    else print_piece_numbers(*numbers);
                }
                while (!moves.empty())
                {
                    pos.undoMove(moves.back());
                    numbers->undo_move(undos.back());
                    moves.pop_back();
                    undos.pop_back();
                    states.pop_back();
                    if (!checktrace && !escapetrace && !suittrace)
                    {
                        std::cout << '|';
                        print_piece_numbers(*numbers);
                    }
                }
                std::cout << '|' << (pos.getKey() == key) << '\n';
                continue;
            }
            Position pos(line);
            if (std::string(argv[1]) == "raw-keys")
            {
                const auto numbers = OslPieceNumberState::from_position(pos);
                for (Move move : generate_check_moves(pos, nullptr))
                {
                    std::cout << move.toUSI() << ':';
                    if (!numbers)
                    {
                        std::cout << "-1 ";
                        continue;
                    }
                    const int phase = dfpn_check_move_phase(pos, pos.turn(), move);
                    const int subphase = dfpn_check_move_subphase(pos, pos.turn(), move, phase);
                    int origin = move.isDrop() ? 0 : numbers->number_of_move_piece(move);
                    const bool long_phase = phase == int(DfpnCheckGenerationPhase::RookLong)
                                         || phase == int(DfpnCheckGenerationPhase::BishopLong);
                    if (long_phase)
                        if (const auto square = dfpn_check_long_generator_square(pos, pos.turn(), move, phase))
                        {
                            const int number = numbers->number_of_square(*square);
                            if (number >= 0)
                                origin = number;
                        }
                    const int to = osl_square_index(move.to());
                    std::cout << phase << ',' << subphase << ',' << (long_phase ? origin : to) << ','
                              << int(move.isDrop()) << ',' << (long_phase ? to : origin) << ','
                              << (move.isPromotion() ? 0 : 1) << ' ';
                }
                std::cout << '\n';
                continue;
            }
            if (std::string(argv[1]) == "generators")
            {
                for (Move move : generate_check_moves(pos, nullptr))
                    if (!move.isDrop())
                    {
                        const auto phase = dfpn_check_move_phase(pos, pos.turn(), move);
                        const auto square = dfpn_check_long_generator_square(pos, pos.turn(), move, phase);
                        std::cout << move.toUSI() << ':' << (square ? int(*square) : -1) << ' ';
                    }
                std::cout << '\n';
                continue;
            }
            if (std::string(argv[1]) == "subphases")
            {
                for (Move move : generate_check_moves(pos, nullptr))
                {
                    const auto phase = dfpn_check_move_phase(pos, pos.turn(), move);
                    std::cout << move.toUSI() << ':' << dfpn_check_move_subphase(pos, pos.turn(), move, phase) << ' ';
                }
                std::cout << '\n';
                continue;
            }
            if (std::string(argv[1]) == "drop-phases" || std::string(argv[1]) == "board-phases")
            {
                for (Move move : generate_check_moves(pos, nullptr))
                    if (move.isDrop() == (std::string(argv[1]) == "drop-phases"))
                        std::cout << move.toUSI() << ':' << dfpn_check_move_phase(pos, pos.turn(), move) << ' ';
                std::cout << '\n';
                continue;
            }
            if (std::string(argv[1]) == "numbers")
            {
                const auto numbers = OslPieceNumberState::from_position(pos);
                if (!numbers)
                {
                    std::cout << "unsupported\n";
                    continue;
                }
                print_piece_numbers(*numbers);
                std::cout << '\n';
                continue;
            }
            bool pawn_mate = false;
            std::vector<Move> moves;
            if (std::string(argv[1]) == "checks-numbered")
            {
                const auto numbers = OslPieceNumberState::from_position(pos);
                if (!numbers)
                {
                    std::cout << "unsupported\t\n";
                    continue;
                }
                const std::vector<Move> history;
                generate_check_moves(pos, moves, &pawn_mate, &pos, &history, &*numbers);
            }
            else
                moves = generate_check_moves(pos, &pawn_mate);
            std::cout << pawn_mate << '\t';
            for (Move move : moves)
                std::cout << ' ' << move.toUSI();
            std::cout << '\n';
            continue;
        }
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
