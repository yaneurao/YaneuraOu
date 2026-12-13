// Standalone benchmark for Mate::mate_1ply and Mate::mate_1ply_complete.
// Link against a dedicated YANEURAOU_MATE_ENGINE object directory, excluding main.o.
#include "../../../source/attacks.h"
#include "../../../source/bitboard.h"
#include "../../../source/mate/mate.h"
#include "../../../source/movegen.h"
#include "../../../source/position.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace YaneuraOu;

namespace {
Move fast(Position& pos) { return Mate::mate_1ply(pos); }
Move complete(Position& pos) { return Mate::mate_1ply_complete(pos); }

bool is_one_ply_mate(Position& pos, Move move) {
    if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move) || !pos.gives_check(move))
        return false;
    pos.do_move(move, true);
    const bool mate = MoveList<LEGAL_ALL>(pos).size() == 0;
    pos.undo_move(move);
    return mate;
}

bool exhaustive_legal_mate(Position& pos) {
    for (Move move : MoveList<LEGAL_ALL>(pos))
        if (pos.gives_check(move) && is_one_ply_mate(pos, move))
            return true;
    return false;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: mate_1ply_benchmark SFEN_FILE fast|complete|verify|dump REPETITIONS\n";
        return 2;
    }
    const std::string mode = argv[2];
    const unsigned long repetitions = std::strtoul(argv[3], nullptr, 10);
    if ((mode != "fast" && mode != "complete" && mode != "verify" && mode != "dump") || !repetitions)
        return 2;
    std::ifstream input(argv[1]);
    if (!input) return 2;
    std::vector<std::string> sfens;
    for (std::string line; std::getline(input, line);)
        if (!line.empty()) sfens.push_back(line);
    if (sfens.empty()) return 2;

    Bitboards::init();
    Attacks::init();
    Position::init();
    auto pos = std::make_unique<Position>();
    using Routine = Move (*)(Position&);
    Routine volatile routine = mode == "fast" ? fast : complete;
    std::uint64_t elapsed_ns = 0, checksum = 0, tested = 0, found = 0, skipped = 0;
    std::uint64_t mismatches = 0, fast_misses = 0, fast_invalid = 0, fast_ineligible = 0;
    std::size_t index = 0;
    for (const auto& sfen : sfens) {
        ++index;
        if (pos->set(sfen)) {
            std::cerr << "invalid SFEN: " << sfen << '\n';
            return 2;
        }
        // The fast routine requires both kings and no check on the attacking side.
        const bool fast_allowed = !pos->checkers() && pos->square<KING>(pos->side_to_move()) != SQ_NB;
        if (pos->square<KING>(~pos->side_to_move()) == SQ_NB
            || (mode != "verify" && mode != "dump" && !fast_allowed)) {
            if (mode == "dump") std::cout << "result " << index << " unsupported\n";
            ++skipped;
            continue;
        }
        ++tested;
        if (mode == "dump") {
            const Move move = complete(*pos);
            found += move.is_ok();
            std::cout << "result " << index << ' ' << move << '\n';
            continue;
        }
        if (mode == "verify") {
            const Move full = complete(*pos);
            const Move quick = fast_allowed ? fast(*pos) : Move::none();
            const bool oracle = exhaustive_legal_mate(*pos);
            const bool full_valid = is_one_ply_mate(*pos, full);
            const bool fast_valid = is_one_ply_mate(*pos, quick);
            mismatches += (full_valid != oracle || (full.is_ok() && !full_valid));
            fast_ineligible += !fast_allowed;
            fast_misses += fast_allowed && oracle && !fast_valid;
            fast_invalid += quick.is_ok() && !fast_valid;
            found += oracle;
            continue;
        }
        const auto start = std::chrono::steady_clock::now();
        for (unsigned long i = 0; i < repetitions; ++i) {
            const Move move = routine(*pos);
            checksum += move.to_u32();
            if (i == 0) found += move.is_ok();
        }
        elapsed_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - start).count();
    }
    std::cout << "mode=" << mode << " tested=" << tested << " skipped=" << skipped
              << " found=" << found << " repetitions=" << repetitions << " elapsed_ns=" << elapsed_ns
              << " checksum=" << checksum << " mismatches=" << mismatches << " fast_misses=" << fast_misses
              << " fast_invalid=" << fast_invalid << " fast_ineligible=" << fast_ineligible << '\n';
    return mismatches || fast_invalid || !tested ? 1 : 0;
}
