// Diagnostic-only export of a completed fixed-witness graph from real search.
// Build with GPS_DFPN_RESEARCH_OPTIONS and GPS_DFPN_GRAPH_EXPORT_STUDY.
#include "../../../../source/attacks.h"
#include "../../../../source/bitboard.h"
#include "../../../../source/mate/gps_dfpn/experimental_solver.h"
#include "../../../../source/position.h"

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>

#if !defined(GPS_DFPN_RESEARCH_OPTIONS) || !defined(GPS_DFPN_GRAPH_EXPORT_STUDY)
#error This diagnostic requires GPS_DFPN_RESEARCH_OPTIONS and GPS_DFPN_GRAPH_EXPORT_STUDY
#endif

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

static void write_node(void* context, const Position& pos, const FixedDagEntry& entry) {
    auto& out = *static_cast<std::ofstream*>(context);
    out << pos.sfen() << '\t';
    if (entry.depth == 0) out << '-';
    else out << entry.move;
    out << '\t' << entry.depth << '\n';
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: gps_export_fixed_proof_graph ROOT_SFEN_FILE OUTPUT_TSV MEMORY_MIB [NODE_LIMIT] [--alternates] [--graph-nodes N]\n";
        return 2;
    }
    std::uint64_t mib = 0;
    const std::string memarg = argv[3];
    const auto parsed = std::from_chars(memarg.data(), memarg.data() + memarg.size(), mib);
    if (parsed.ec != std::errc{} || parsed.ptr != memarg.data() + memarg.size() || mib < 4 || mib > 4096) {
        std::cerr << "MEMORY_MIB must be between 4 and 4096\n";
        return 2;
    }
    std::uint64_t node_limit = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t graph_nodes = 0;
    bool alternates = false, have_node_limit = false, have_graph_limit = false;
    const auto parse_positive = [](const std::string& arg, std::uint64_t& value) {
        const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), value);
        return parsed.ec == std::errc{} && parsed.ptr == arg.data() + arg.size() && value;
    };
    for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--alternates" && !alternates) alternates = true;
        else if (arg == "--graph-nodes" && !have_graph_limit && i + 1 < argc) {
            have_graph_limit = true;
            if (!parse_positive(argv[++i], graph_nodes)) {
                std::cerr << "--graph-nodes requires a positive integer\n";
                return 2;
            }
        } else if (!have_node_limit && parse_positive(arg, node_limit)) have_node_limit = true;
        else {
            std::cerr << "invalid or duplicate option: " << arg << '\n';
            return 2;
        }
    }
    std::ifstream input(argv[1]);
    std::string sfen;
    if (!std::getline(input, sfen) || sfen.empty()) {
        std::cerr << "cannot read root SFEN\n";
        return 2;
    }
    const auto tab = sfen.find('\t');
    if (tab != std::string::npos) sfen.erase(0, tab + 1);
    const std::filesystem::path output(argv[2]);
    const std::filesystem::path partial = output.string() + ".partial";
    std::error_code ec;
    const auto occupied = [](const std::filesystem::path& path) {
        std::error_code error;
        const auto status = std::filesystem::symlink_status(path, error);
        return (error && error != std::errc::no_such_file_or_directory)
            || status.type() != std::filesystem::file_type::not_found;
    };
    if (occupied(output) || occupied(partial)) {
        std::cerr << "output or partial output already exists, or cannot be checked\n";
        return 2;
    }
    Bitboards::init();
    Attacks::init();
    Position::init();
    auto pos = std::make_unique<Position>();
    if (pos->set(sfen)) {
        std::cerr << "invalid root SFEN\n";
        return 2;
    }
    std::ofstream stream(partial, std::ios::out | std::ios::trunc);
    if (!stream) {
        std::cerr << "cannot create partial output\n";
        return 2;
    }
    constexpr std::size_t MiB = 1024 * 1024;
    const auto bytes = static_cast<std::size_t>(mib) * MiB;
    TableLimits limits;
    limits.position_record_bytes = bytes / 2;
    limits.path_record_bytes = bytes / 4;
    limits.path_twin_bytes = bytes - limits.position_record_bytes - limits.path_record_bytes;
    ShortSearchConfig config;
    config.osl_move_order = true;
    config.osl_partial_defense = true;
    config.proof_tree_strict_twofold = true;
    config.proof_tree_uses_search_budget = true;
    config.fixed_proof_graph = true;
    config.fixed_proof_alternate_checks = alternates;
    config.fixed_proof_graph_node_limit = graph_nodes;
    config.fixed_proof_sink = {write_node, &stream};
    ExperimentalSolver solver;
    const auto result = solver.search(*pos, node_limit, MAX_PLY - 1,
                                      0, nullptr, {}, {}, limits, config);
    stream.close();
    if (!stream || result.status != ExperimentalStatus::Complete || !result.fixed_proof_graph_attempted
        || result.fixed_proof_graph_fallback || result.line.status != ProofLineStatus::Complete) {
        std::filesystem::remove(partial, ec);
        std::cerr << "no complete graph exported: search_status=" << int(result.status)
                  << " line_status=" << int(result.line.status)
                  << " graph=" << result.fixed_proof_graph_attempted
                  << " fallback=" << result.fixed_proof_graph_fallback << '\n';
        return 1;
    }
    // 同じディレクトリ内のリンクを使い、途中で出力先が作られても上書きしない。
    std::filesystem::create_hard_link(partial, output, ec);
    if (ec) {
        std::cerr << "cannot finalize output: " << ec.message() << '\n';
        std::filesystem::remove(partial, ec);
        return 1;
    }
    std::filesystem::remove(partial, ec);
    if (ec) std::cerr << "warning: cannot remove partial output: " << ec.message() << '\n';
    std::cout << "complete nodes " << result.nodes << " graph_nodes " << result.fixed_proof_graph_nodes
              << " line_plies " << result.line.moves.size() << '\n';
    return 0;
}
