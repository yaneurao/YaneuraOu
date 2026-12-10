// テスト専用main。非公開の詰将棋エンジンを２つ生成するため実装を読み込む。
#include "../engine/yaneuraou-mate-engine/yaneuraou-mate-search.cpp"

#include "../attacks.h"
#include "../bitboard.h"
#include "../mate/gps_dfpn/history_record_table.h"
#include "../mate/gps_dfpn/history_immediate_capture_study.h"
#include "../mate/gps_dfpn/virtual_return_position.h"
#include "../mate/gps_dfpn/virtual_repetition_history.h"
#include "../mate/gps_dfpn/paired_virtual_history.h"
#include "../mate/gps_dfpn/paired_virtual_proof.h"
#include "../mate/gps_dfpn/interposition_continuation.h"
#include "../mate/gps_dfpn/interposition_baseline.h"
#include "../mate/gps_dfpn/four_ply_lower_bound_study.h"
#include "../mate/gps_dfpn/meaningful_lower_bound_study.h"
#include "../mate/gps_dfpn/meaningful_root_lower_study.h"
#include "../mate/gps_dfpn/restricted_root_bound_study.h"
#include "../mate/gps_dfpn/restricted_root_certificate.h"
#include "../mate/gps_dfpn/restricted_root_witness_study.h"
#include "../mate/gps_dfpn/kakinoki_zero_terminal_study.h"
#include "../mate/gps_dfpn/recursive_zero_study.h"
#include "../mate/gps_dfpn/recursive_zero_prefix_study.h"
#include "../mate/gps_dfpn/recursive_root_study.h"
#include "../mate/gps_dfpn/recursive_witness_solver.h"
#include "../mate/gps_dfpn/ordinary_first_move_witness.h"
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
#include "../mate/gps_dfpn/simple_futility_study.h"
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
#include "../mate/gps_dfpn/history_search_context.h"
#include "../mate/gps_dfpn/history_gps_search.h"
#include "../mate/gps_dfpn/history_gps_solver.h"
#include "../mate/gps_dfpn/history_proof_numbers.h"
#include "../mate/gps_dfpn/history_child_selection.h"
#include "../mate/gps_dfpn/history_dfpn_prototype.h"
#include "../mate/gps_dfpn/history_mate_certificate.h"
#include "../mate/gps_dfpn/history_certificate_table.h"
#include "../mate/gps_dfpn/bounded_history_certificate_table.h"
#include "../mate/gps_dfpn/bounded_certificate_scratch.h"
#include "../position.h"
#include "../usi.h"

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <thread>

using namespace YaneuraOu;

namespace {
#if defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
// vector-of-vectorsとは異なる格納形式で取り込みを試す。
struct FlatCertificateTestView {
    std::vector<Move> moves;
    std::vector<std::size_t> offsets, edges;
    explicit FlatCertificateTestView(const std::vector<Mate::GpsDfpn::HistoryMateCertificateNode>& source) {
        offsets.push_back(0);
        for (const auto& node : source) {
            moves.push_back(node.move);
            edges.insert(edges.end(), node.children.begin(), node.children.end());
            offsets.push_back(edges.size());
        }
    }
    std::size_t size() const { return moves.size(); }
    Move move(std::size_t i) const { return moves[i]; }
    std::size_t child_count(std::size_t i) const { return offsets[i + 1] - offsets[i]; }
    std::size_t child(std::size_t i, std::size_t j) const { return edges[offsets[i] + j]; }
};
#endif // defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
class ConfigProbeSolver : public Mate::Dfpn::MateDfpnSolverInterface {
   public:
    using MateDfpnSolverInterface::mate_dfpn;
    bool supports_goal(Mate::Dfpn::MateGoal goal) const override {
        return goal == Mate::Dfpn::MateGoal::AnyMate || goal == Mate::Dfpn::MateGoal::PreferShort;
    }
    void alloc(std::size_t) override {}
    void alloc_by_nodes_limit(std::size_t) override {}
    void set_hash_table(Mate::MateHashTable*) override {}
    void set_max_game_ply(int value) override { horizon = value; }
    Move mate_dfpn(const Position&, u64 limit) override {
        seen_nodes = limit;
        if (wait_for_stop)
            while (!stop.load(std::memory_order_acquire)) std::this_thread::yield();
        return result;
    }
    std::vector<Move> get_pv() const override { return {}; }
    std::vector<Move> get_current_pv() const override { return {}; }
    u64 get_nodes_searched() const override { return 0; }
    int get_mate_ply() const override { return 0; }
    bool is_out_of_memory() const override { return false; }
    int hashfull() const override { return 0; }
    int horizon = -1;
    u64 seen_nodes = 0;
    bool wait_for_stop = false;
    Move result = Move::null();
};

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

    if (argc == 4 && std::string(argv[1]) == "--gps-restricted-certificate") {
        int depth = 0;
        std::uint64_t limit = 0;
        std::istringstream d(argv[2]), n(argv[3]);
        if (argv[3][0] == '-' || !(d >> depth) || !(n >> limit) || depth < 3 || depth > 17
            || !(depth & 1) || !limit || !(d >> std::ws).eof() || !(n >> std::ws).eof()) return 2;
        std::string inputLine;
        while (std::getline(std::cin, inputLine)) {
            const auto tab = inputLine.find('\t');
            const auto sfen = inputLine.substr(0, tab);
            auto root = std::make_unique<Position>();
            if (root->set(sfen)) { std::cout << "invalid\t-\t0\t0\n"; continue; }
            std::vector<Move> moves;
            bool valid = true;
            if (tab != std::string::npos) {
                std::istringstream input(inputLine.substr(tab + 1));
                std::string token;
                while (input >> token) {
                    Move move = Move::none();
                    for (const Move candidate : MoveList<LEGAL_ALL>(*root))
                        if (USIEngine::move(candidate) == token) { move = candidate; break; }
                    if (!move.is_ok() || !root->remaining_state_capacity()) { valid = false; break; }
                    root->do_move(move);
                    moves.push_back(move);
                }
            }
            if (!valid) { std::cout << "invalid\t-\t0\t0\n"; continue; }
            const auto before = root->sfen();
            std::vector<Mate::GpsDfpn::ExactHistoryPosition> history;
            const auto replay = Mate::GpsDfpn::replay_exact_history(sfen, moves, *root, 1024, history);
            if (replay != Mate::GpsDfpn::ReplayHistoryStatus::Complete) {
                std::cout << "unknown\t-\t0\t0\n";
                continue;
            }
            Mate::GpsDfpn::RestrictedRootBoundStudy study;
            std::vector<Mate::GpsDfpn::MeaningfulRootResponse> responses;
            const auto bound = study.run(*root, history, depth, limit, 1024, nullptr, nullptr, &responses);
            if (bound != Mate::GpsDfpn::RestrictedRootBoundStatus::Established) {
                const char* text = root->sfen() != before || bound == Mate::GpsDfpn::RestrictedRootBoundStatus::Invalid
                                     ? "invalid" : "unknown";
                std::cout << text << "\t-\t" << study.nodes_searched() << "\t0\n";
                continue;
            }
            Mate::GpsDfpn::RestrictedRootCertificate cert{depth, study.first_move(), std::move(responses)};
            Mate::GpsDfpn::RestrictedRootCertificateVerifier verifier;
            const auto status = verifier.run(*root, history, cert, limit, 1024);
            const char* text = root->sfen() != before ? "invalid"
                : status == Mate::GpsDfpn::RestrictedCertificateStatus::Verified ? "verified"
                : status == Mate::GpsDfpn::RestrictedCertificateStatus::Invalid ? "invalid" : "unknown";
            std::cout << text << '\t' << USIEngine::move(cert.first) << '\t' << study.nodes_searched()
                      << '\t' << verifier.nodes_searched() << '\n';
        }
        return 0;
    }

    if ((argc == 5 || argc == 6) && std::string(argv[1]) == "--gps-restricted-root-witness") {
        int bound = 0, depth = 0;
        std::uint64_t limit = 0;
        std::istringstream b(argv[2]), d(argv[3]), n(argv[4]);
        if (argv[4][0] == '-' || !(b >> bound) || !(d >> depth) || !(n >> limit)
            || bound < 3 || bound > 17 || !(bound & 1) || depth < 1 || depth > 17 || !limit
            || !(b >> std::ws).eof() || !(d >> std::ws).eof() || !(n >> std::ws).eof()) return 2;
        const bool wantSample = argc == 6 && std::string(argv[5]) == "sample";
        if (argc == 6 && !wantSample) return 2;
        std::string sfen;
        while (std::getline(std::cin, sfen)) {
            auto root = std::make_unique<Position>();
            if (root->set(sfen)) { std::cout << "invalid\t-\t-\t0\n"; continue; }
            const auto before = root->sfen();
            const std::vector<Mate::GpsDfpn::ExactHistoryPosition> history{Mate::GpsDfpn::ExactHistoryPosition(*root)};
            const auto result = Mate::GpsDfpn::run_restricted_root_witness_study(
                *root, history, bound, depth, limit, 1024, nullptr, wantSample);
            const auto nodes = result.bound_nodes + result.witness.nodes;
            if (root->sfen() != before || nodes > limit || result.bound == Mate::GpsDfpn::RestrictedRootBoundStatus::Invalid
                || (result.bound == Mate::GpsDfpn::RestrictedRootBoundStatus::Established
                    && (!result.first.is_ok() || result.witness.status == Mate::GpsDfpn::OrdinaryWitnessStatus::Invalid)))
                std::cout << "invalid\t-\t-\t" << nodes << '\n';
            else if (result.bound != Mate::GpsDfpn::RestrictedRootBoundStatus::Established)
                std::cout << "unknown\t-\t-\t" << nodes << '\n';
            else {
                if (result.witness.status != Mate::GpsDfpn::OrdinaryWitnessStatus::Complete)
                    std::cout << "incomplete\t" << USIEngine::move(result.first) << "\t-\t" << nodes;
                else
                    std::cout << "complete\t" << USIEngine::move(result.first) << '\t'
                              << USIEngine::move(result.witness.moves) << '\t' << nodes;
                if (wantSample) {
                    const auto end = result.proof_sample.end == Mate::GpsDfpn::ZeroPrefixSampleEnd::OrdinaryMate ? "ordinary"
                                   : result.proof_sample.end == Mate::GpsDfpn::ZeroPrefixSampleEnd::RecursiveZero ? "recursive" : "invalid";
                    std::cout << '\t' << end << '\t' << USIEngine::move(result.proof_sample.moves);
                }
                std::cout << '\n';
            }
        }
        return 0;
    }

    if ((argc == 4 || argc == 5) && std::string(argv[1]) == "--gps-restricted-root-bound") {
        int depth = 0;
        std::uint64_t limit = 0;
        std::istringstream d(argv[2]), n(argv[3]);
        if (argv[3][0] == '-' || !(d >> depth) || !(n >> limit) || depth < 3 || depth > 17
            || !(depth & 1) || !limit || !(d >> std::ws).eof() || !(n >> std::ws).eof()) return 2;
        const bool wantSample = argc == 5 && std::string(argv[4]) == "sample";
        if (argc == 5 && !wantSample) return 2;
        std::string sfen;
        while (std::getline(std::cin, sfen)) {
            auto root = std::make_unique<Position>();
            if (root->set(sfen)) { std::cout << "invalid\t-\t0\n"; continue; }
            const auto before = root->sfen();
            const std::vector<Mate::GpsDfpn::ExactHistoryPosition> history{Mate::GpsDfpn::ExactHistoryPosition(*root)};
            Mate::GpsDfpn::RestrictedRootBoundStudy study;
            Mate::GpsDfpn::ZeroPrefixSample sample;
            const auto status = study.run(*root, history, depth, limit, 1024, nullptr, wantSample ? &sample : nullptr);
            if (root->sfen() != before || status == Mate::GpsDfpn::RestrictedRootBoundStatus::Invalid)
                std::cout << "invalid\t-\t" << study.nodes_searched() << '\n';
            else if (status == Mate::GpsDfpn::RestrictedRootBoundStatus::Established) {
                std::cout << "established\t" << USIEngine::move(study.first_move()) << '\t' << study.nodes_searched();
                if (wantSample) {
                    const auto kind = sample.end == Mate::GpsDfpn::ZeroPrefixSampleEnd::OrdinaryMate ? "ordinary"
                                    : sample.end == Mate::GpsDfpn::ZeroPrefixSampleEnd::RecursiveZero ? "recursive" : "invalid";
                    std::cout << '\t' << kind << '\t' << USIEngine::move(sample.moves);
                }
                std::cout << '\n';
            }
            else
                std::cout << "unknown\t-\t" << study.nodes_searched() << '\n';
        }
        return 0;
    }

    if ((argc == 4 || argc == 5) && std::string(argv[1]) == "--gps-root-meaningful-lower") {
        int depth = 0;
        std::uint64_t limit = 0;
        std::istringstream d(argv[2]), n(argv[3]);
        if (argv[3][0] == '-' || !(d >> depth) || !(n >> limit) || depth < 1 || depth > 17
            || !(depth & 1) || !limit || !(d >> std::ws).eof() || !(n >> std::ws).eof()) return 2;
        const bool wantResponses = argc == 5 && std::string(argv[4]) == "responses";
        if (argc == 5 && !wantResponses) return 2;
        std::string sfen;
        while (std::getline(std::cin, sfen)) {
            auto root = std::make_unique<Position>();
            if (root->set(sfen)) { std::cout << "invalid\t0\t0\n"; continue; }
            const auto before = root->sfen();
            const std::vector<Mate::GpsDfpn::ExactHistoryPosition> history{Mate::GpsDfpn::ExactHistoryPosition(*root)};
            Mate::GpsDfpn::MeaningfulRootLowerStudy lower;
            std::vector<Mate::GpsDfpn::MeaningfulRootResponse> responses;
            const auto status = lower.run(*root, history, depth, limit, 1024, nullptr,
                                          wantResponses ? &responses : nullptr);
            const char* text = root->sfen() != before || status == Mate::GpsDfpn::MeaningfulLowerStatus::Invalid ? "invalid"
                : status == Mate::GpsDfpn::MeaningfulLowerStatus::Proven ? "proven"
                : status == Mate::GpsDfpn::MeaningfulLowerStatus::Limit ? "limit" : "unknown";
            std::cout << text << '\t' << lower.nodes_searched() << '\t' << lower.checks_examined();
            if (wantResponses && status == Mate::GpsDfpn::MeaningfulLowerStatus::Proven) {
                std::cout << '\t';
                for (const auto& response : responses)
                    std::cout << ' ' << USIEngine::move(response.attack) << ':' << USIEngine::move(response.defense);
            }
            std::cout << '\n';
        }
        return 0;
    }

    // 同じ試験solverを再利用し、SFEN以降の履歴と共通APIを通して検証する。
    if ((argc == 4 || argc == 5) && std::string(argv[1]) == "--gps-recursive-solver-corpus") {
        int depth = 0;
        std::uint64_t limit = 0;
        std::istringstream d(argv[2]), n(argv[3]);
        if (argv[3][0] == '-' || !(d >> depth) || !(n >> limit) || depth < 1 || depth > 19 || !limit
            || !(d >> std::ws).eof() || !(n >> std::ws).eof()) return 2;
        Mate::GpsDfpn::RecursiveWitnessSolver solver;
        Mate::Dfpn::MateConfig config;
        config.max_depth = depth;
        config.max_nodes = limit;
        if (argc == 5) {
            const std::string goal(argv[4]);
            if (goal == "short") config.goal = Mate::Dfpn::MateGoal::PreferShort;
            else if (goal == "optimal") config.goal = Mate::Dfpn::MateGoal::OptimalLine;
            else if (goal != "any") return 2;
        }
        solver.set_config(config);
        std::string line;
        while (std::getline(std::cin, line)) {
            const auto tab = line.find('\t');
            const auto sfen = line.substr(0, tab);
            auto root = std::make_unique<Position>();
            if (root->set(sfen)) { std::cout << "invalid\t-\t-\n"; continue; }
            std::vector<Move> history;
            bool valid = true;
            if (tab != std::string::npos) {
                std::istringstream input(line.substr(tab + 1));
                std::string token;
                while (input >> token) {
                    Move move = Move::none();
                    for (const Move candidate : MoveList<LEGAL_ALL>(*root))
                        if (USIEngine::move(candidate) == token) { move = candidate; break; }
                    if (!move.is_ok() || !root->remaining_state_capacity()) { valid = false; break; }
                    root->do_move(move);
                    history.push_back(move);
                }
            }
            if (!valid) { std::cout << "invalid\t-\t-\n"; continue; }
            const auto before = root->sfen();
            solver.set_history(false, sfen, history, true);
            const Move first = solver.mate_dfpn(*root);
            const auto pv = solver.get_pv();
            if (root->sfen() != before || solver.get_nodes_searched() > limit
                || (first.is_ok() && (pv.empty() || pv.front() != first))
                || (!first.is_ok() && !pv.empty()))
                std::cout << "invalid\t-\t-\n";
            else if (first.is_ok())
                std::cout << "complete\t" << USIEngine::move(first) << '\t' << USIEngine::move(pv) << '\n';
            else
                std::cout << "unknown\t-\t-\n";
        }
        return 0;
    }

    // 履歴を持たないSFEN根の、初手証明と通常手順の復元を外部から検証する。
    if ((argc == 5 || argc == 6) && std::string(argv[1]) == "--gps-root-witness-corpus") {
        int depth = 0, witnessDepth = 0;
        std::uint64_t limit = 0;
        std::istringstream d(argv[2]), w(argv[3]), n(argv[4]);
        if (argv[4][0] == '-' || !(d >> depth) || !(w >> witnessDepth) || !(n >> limit)
            || depth < 1 || depth > 19 || witnessDepth < 1 || witnessDepth > 19 || !limit
            || !(d >> std::ws).eof() || !(w >> std::ws).eof() || !(n >> std::ws).eof()) return 2;
        const bool excludeZero = argc == 6 && std::string(argv[5]) == "exclude-zero";
        if (argc == 6 && !excludeZero) return 2;
        std::string inputLine;
        while (std::getline(std::cin, inputLine)) {
            const auto tab = inputLine.find('\t');
            const auto sfen = inputLine.substr(0, tab);
            auto root = std::make_unique<Position>();
            if (root->set(sfen)) { std::cout << "invalid\t-\t-\n"; continue; }
            Move first = Move::none();
            if (tab != std::string::npos) {
                for (const Move candidate : MoveList<LEGAL_ALL>(*root))
                    if (USIEngine::move(candidate) == inputLine.substr(tab + 1)) { first = candidate; break; }
                if (!first.is_ok()) { std::cout << "invalid\t-\t-\n"; continue; }
            }
            const auto result = Mate::GpsDfpn::run_recursive_root_with_ordinary_witness(
                false, sfen, {}, *root, depth, witnessDepth, limit, 1024, nullptr, true,
                first, nullptr, nullptr, excludeZero);
            if (result.proof.status != Mate::GpsDfpn::ZeroPrefixStatus::MateWithinBound) {
                std::cout << "unknown\t-\t-\n";
            } else if (result.witness.status == Mate::GpsDfpn::OrdinaryWitnessStatus::Complete) {
                std::cout << "complete\t" << USIEngine::move(result.proof.first_move) << '\t'
                          << USIEngine::move(result.witness.moves) << '\n';
            } else {
                std::cout << "incomplete\t" << USIEngine::move(result.proof.first_move) << "\t-\n";
            }
        }
        return 0;
    }

    if (argc == 4 && std::string(argv[1]) == "--gps-ordinary-witness") {
        int depth = 0;
        std::uint64_t limit = 0;
        std::istringstream depthInput(argv[2]), limitInput(argv[3]);
        if (argv[3][0] == '-' || !(depthInput >> depth) || !(limitInput >> limit) || depth < 1 || depth > 19
            || !limit || !(depthInput >> std::ws).eof() || !(limitInput >> std::ws).eof()) return 2;
        std::string line;
        while (std::getline(std::cin, line)) {
            const auto tab = line.find('\t');
            auto root = std::make_unique<Position>();
            if (tab == std::string::npos || root->set(line.substr(0, tab))) {
                std::cout << "invalid\t-\t0\n";
                continue;
            }
            Move first = Move::none();
            for (const Move candidate : MoveList<LEGAL_ALL>(*root))
                if (USIEngine::move(candidate) == line.substr(tab + 1)) { first = candidate; break; }
            const std::vector<Mate::GpsDfpn::ExactHistoryPosition> history{Mate::GpsDfpn::ExactHistoryPosition(*root)};
            const auto result = Mate::GpsDfpn::ordinary_first_move_witness(*root, history, first, depth, limit, 64);
            if (result.status == Mate::GpsDfpn::OrdinaryWitnessStatus::Complete)
                std::cout << "complete\t" << USIEngine::move(result.moves) << '\t' << result.nodes << '\n';
            else
                std::cout << "unknown\t-\t" << result.nodes << '\n';
        }
        return 0;
    }

    // 試験用バイナリから問題集の各局面を読み、初手だけを返して独立検証する。
    if ((argc == 2 || argc == 4 || argc == 5) && std::string(argv[1]) == "--gps-root-corpus") {
        int depth = 1;
        int interpositions = 0;
        std::uint64_t limit = 20000;
        if (argc >= 4) {
            std::istringstream depthInput(argv[2]), limitInput(argv[3]);
            if (argv[3][0] == '-' || !(depthInput >> depth) || !(limitInput >> limit) || depth < 1 || depth > 19 || !limit
                || !(depthInput >> std::ws).eof() || !(limitInput >> std::ws).eof()) return 2;
        }
        if (argc == 5) {
            std::istringstream modeInput(argv[4]);
            if (!(modeInput >> interpositions) || interpositions < 0 || interpositions > 3
                || !(modeInput >> std::ws).eof()) return 2;
#if !defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
            if (interpositions > 1) return 2;
#endif // !defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
        }
        std::string line;
        while (std::getline(std::cin, line)) {
            const auto separator = line.find('\t');
            const auto sfen = line.substr(0, separator);
            auto root = std::make_unique<Position>();
            if (root->set(sfen)) { std::cout << "invalid\t-\t0\n"; continue; }
            std::vector<Move> history;
            bool valid = true;
            if (separator != std::string::npos) {
                std::istringstream moves(line.substr(separator + 1));
                std::string token;
                while (moves >> token) {
                    Move move = Move::none();
                    for (const Move candidate : MoveList<LEGAL_ALL>(*root))
                        if (USIEngine::move(candidate) == token) { move = candidate; break; }
                    if (!move.is_ok() || !root->remaining_state_capacity()) { valid = false; break; }
                    root->do_move(move);
                    history.push_back(move);
                }
            }
            if (!valid) { std::cout << "invalid\t-\t0\n"; continue; }
            const auto before = root->sfen();
            const auto proof = Mate::GpsDfpn::run_recursive_root_study(false, sfen, history, *root, depth, limit,
                                                                        1024, nullptr, true, interpositions >= 1
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                                          , interpositions >= 2, interpositions >= 3
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                                          );
            const auto result = proof.status;
            const Move move = proof.first_move;
            const auto replay = proof.history;
            if (root->sfen() != before || result == Mate::GpsDfpn::ZeroPrefixStatus::Invalid
                || (replay != Mate::GpsDfpn::ReplayHistoryStatus::Complete
                    && replay != Mate::GpsDfpn::ReplayHistoryStatus::Fourfold
                    && replay != Mate::GpsDfpn::ReplayHistoryStatus::Limit)
                || (result == Mate::GpsDfpn::ZeroPrefixStatus::MateWithinBound
                    && (!move.is_ok() || !root->legal(move) || !root->gives_check(move)))
                || (result != Mate::GpsDfpn::ZeroPrefixStatus::MateWithinBound && move.is_ok()))
                std::cout << "invalid\t-\t" << proof.nodes << '\n';
            else if (result == Mate::GpsDfpn::ZeroPrefixStatus::MateWithinBound)
                std::cout << "mate\t" << USIEngine::move(move) << '\t' << proof.nodes << '\n';
            else if (result == Mate::GpsDfpn::ZeroPrefixStatus::Limit || replay == Mate::GpsDfpn::ReplayHistoryStatus::Limit)
                std::cout << "limit\t-\t" << proof.nodes << '\n';
            else
                std::cout << "unknown\t-\t" << proof.nodes << '\n';
        }
        return 0;
    }

    // ラッパー経由の停止・解除が探索本体まで伝わることを確認する。
    Mate::Dfpn::MateDfpnSolver solver(Mate::Dfpn::DfpnSolverType::Node32bit);
    solver.alloc(8);
    Position position;
    position.set("3sks3/9/4+P4/9/9/+B8/9/9/9 b S2rb4gs4n4l17p 1");
    {
        using namespace Mate::GpsDfpn;
        auto actual = std::make_unique<Position>();
        auto hypothetical = std::make_unique<Position>();
        if (actual->set("k8/9/9/9/9/9/R8/9/8K w P 1")) return 1;
        const auto before = actual->sfen();
        const auto virtualSfen = virtual_return_sfen(*actual, BLACK, PAWN);
        if (!virtualSfen || *virtualSfen != "k8/9/9/9/9/9/R8/9/8K w p 1"
            || hypothetical->set(*virtualSfen) || actual->sfen() != before
            || hypothetical->board_key() != actual->board_key()
            || hypothetical->side_to_move() != actual->side_to_move()
            || hypothetical->game_ply() != actual->game_ply()
            || hand_count(actual->hand_of(BLACK), PAWN) != 1 || hand_count(actual->hand_of(WHITE), PAWN) != 0
            || hand_count(hypothetical->hand_of(BLACK), PAWN) != 0 || hand_count(hypothetical->hand_of(WHITE), PAWN) != 1)
            return 1;
        // 返した歩を玉方が打てる。予約するだけではこの応手を調べられない。
        const Move block = USIEngine::to_move(*hypothetical, "P*9f");
        const MoveList<LEGAL_ALL> virtualMoves(*hypothetical);
        const MoveList<LEGAL_ALL> actualMoves(*actual);
        if (!block.is_ok() || std::find(virtualMoves.begin(), virtualMoves.end(), block) == virtualMoves.end()
            || std::find(actualMoves.begin(), actualMoves.end(), block) != actualMoves.end()
            || virtual_return_sfen(*actual, WHITE, PAWN) || virtual_return_sfen(*actual, BLACK, KING)
            || actual->sfen() != before) return 1;
        // 実局面の履歴を仮想局面の履歴として使い回すことはできない。
        const std::vector<ExactHistoryPosition> actualHistory{ExactHistoryPosition(*actual)};
        HistorySearchContext wrongHistory(0, 0);
        if (ExactHistoryPosition(*actual) == ExactHistoryPosition(*hypothetical)
            || wrongHistory.start(*hypothetical, actualHistory, BLACK, 16, 2) == HistoryStatus::Ready)
            return 1;
        // 同種が複数ある場合も、移すのはちょうど1枚。
        if (actual->set("k8/9/9/9/9/9/R8/9/8K w 3P2p 42")) return 1;
        const auto multiple = virtual_return_sfen(*actual, BLACK, PAWN);
        if (!multiple || *multiple != "k8/9/9/9/9/9/R8/9/8K w 2P3p 42"
            || actual->sfen() != "k8/9/9/9/9/9/R8/9/8K w 3P2p 42") return 1;
        // 複数回の返却をまとめて表現する。駒種と色が混ざっても元局面は変わらない。
        for (const Color owner : {BLACK, WHITE}) {
            const std::string hands = owner == BLACK ? "R3P2p" : "2Pr3p";
            if (actual->set("k8/9/9/9/9/9/R8/9/8K w " + hands + " 42")) return 1;
            const auto original = actual->sfen();
            VirtualHandTransfers transfers;
            if (virtual_return_sfen(*actual, owner, transfers) || transfers.add(KING)
                || !transfers.add(PAWN) || !transfers.add(PAWN) || !transfers.add(ROOK)
                || transfers.count(PAWN) != 2 || transfers.count(ROOK) != 1) return 1;
            const auto combined = virtual_return_sfen(*actual, owner, transfers);
            if (!combined || hypothetical->set(*combined) || actual->sfen() != original
                || hypothetical->board_key() != actual->board_key()
                || hypothetical->side_to_move() != actual->side_to_move()
                || hypothetical->game_ply() != actual->game_ply()) return 1;
            for (const Color color : {BLACK, WHITE})
                for (const PieceType piece : {PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP, ROOK}) {
                    const int expected = hand_count(actual->hand_of(color), piece)
                                       + transfers.count(piece) * (color == owner ? -1 : 1);
                    if (hand_count(hypothetical->hand_of(color), piece) != expected) return 1;
                }
            if (!transfers.add(ROOK) || virtual_return_sfen(*actual, owner, transfers)
                || actual->sfen() != original) return 1;
        }
        // 両色・全駒種でちょうど1枚ずつ移し、残る駒数や手番を維持する。
        for (const Color owner : {BLACK, WHITE}) {
            const std::string allHands = owner == BLACK ? "2R2B4G4S4N4L18P" : "2r2b4g4s4n4l18p";
            if (actual->set("k8/9/9/9/9/9/9/9/8K b " + allHands + " 42")) return 1;
            const auto original = actual->sfen();
            for (const PieceType piece : {PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP, ROOK}) {
                const auto adjusted = virtual_return_sfen(*actual, owner, piece);
                if (!adjusted || hypothetical->set(*adjusted) || actual->sfen() != original
                    || hypothetical->board_key() != actual->board_key()
                    || hypothetical->side_to_move() != actual->side_to_move()
                    || hypothetical->game_ply() != actual->game_ply()) return 1;
                for (const Color color : {BLACK, WHITE})
                    for (const PieceType type : {PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP, ROOK}) {
                        const int expected = hand_count(actual->hand_of(color), type)
                                           + (type == piece ? (color == owner ? -1 : 1) : 0);
                        if (hand_count(hypothetical->hand_of(color), type) != expected) return 1;
                    }
            }
        }
    }
    {
        using namespace Mate::GpsDfpn;
        auto actual = std::make_unique<Position>();
        auto before = std::make_unique<Position>();
        auto after = std::make_unique<Position>();
        if (actual->set("k8/9/9/9/4R4/9/9/9/8K b 3P 1")) return 1;
        const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*actual)};
        const auto first = virtual_return_sfen(*actual, BLACK, PAWN);
        if (!first || before->set(*first)) return 1;
        VirtualRepetitionHistory path;
        if (path.start(*actual, history, *before, BLACK, PAWN, 16, 5) != HistoryStatus::Ready) return 1;
        const Move a = USIEngine::to_move(*before, "1i1h");
        if (!a.is_ok() || !before->legal(a)) return 1;
        before->do_move(a);
        if (path.enter(*before) != HistoryStatus::Ready) return 1;
        const Move b = USIEngine::to_move(*before, "9a9b");
        if (!b.is_ok() || !before->legal(b)) return 1;
        before->do_move(b);
        if (path.enter(*before) != HistoryStatus::Ready) return 1;
        const auto second = virtual_return_sfen(*before, BLACK, PAWN);
        if (!second || after->set(*second)
            || path.enter_transfer(*actual, *after, BLACK, PAWN) != HistoryStatus::InvalidHistory
            || path.enter_transfer(*before, *before, BLACK, PAWN) != HistoryStatus::InvalidHistory
            || path.enter_transfer(*before, *after, BLACK, PAWN) != HistoryStatus::Ready
            || path.leave(*after) || path.leave_transfer(*actual, *after)) return 1;
        const Move c = USIEngine::to_move(*after, "1h1i");
        if (!c.is_ok() || !after->legal(c)) return 1;
        after->do_move(c);
        if (path.enter(*after) != HistoryStatus::Ready) return 1;
        const Move d = USIEngine::to_move(*after, "9b9a");
        if (!d.is_ok() || !after->legal(d)) return 1;
        after->do_move(d);
        if (path.enter(*after) != HistoryStatus::Ready) return 1;
        const Move e = USIEngine::to_move(*after, "1i1h");
        if (!e.is_ok() || !after->legal(e)) return 1;
        after->do_move(e);
        if (path.enter(*after) != HistoryStatus::PathLimit) return 1;
        after->undo_move(e);
        if (!path.leave(*after)) return 1;
        after->undo_move(d);
        if (!path.leave(*after)) return 1;
        after->undo_move(c);
        if (!path.leave_transfer(*before, *after) || !path.leave(*before)) return 1;
        before->undo_move(b);
        if (!path.leave(*before)) return 1;
        before->undo_move(a);
        if (!path.current(*before) || path.size() != history.size() + 1) return 1;
        // 仮想返却を往復させた場合も、一致を見落とさず未確定とする。
        VirtualRepetitionHistory repeats;
        if (repeats.start(*actual, history, *before, BLACK, PAWN, 16, 8) != HistoryStatus::Ready
            || repeats.enter_transfer(*before, *actual, WHITE, PAWN) != HistoryStatus::Ready
            || repeats.enter_transfer(*actual, *before, BLACK, PAWN) != HistoryStatus::Ready
            || repeats.enter_transfer(*before, *actual, WHITE, PAWN) != HistoryStatus::Ready
            || repeats.enter_transfer(*actual, *before, BLACK, PAWN) != HistoryStatus::Ready
            || repeats.enter_transfer(*before, *actual, WHITE, PAWN) != HistoryStatus::Fourfold
            || !repeats.leave_transfer(*actual, *before)
            || !repeats.leave_transfer(*before, *actual)
            || !repeats.leave_transfer(*actual, *before)
            || !repeats.leave_transfer(*before, *actual)
            || !repeats.current(*before)) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        auto actual = std::make_unique<Position>();
        auto before = std::make_unique<Position>();
        auto after = std::make_unique<Position>();
        auto nested = std::make_unique<Position>();
        if (actual->set("k8/9/9/9/4R4/9/9/9/8K b 3P 1")) return 1;
        const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*actual)};
        const auto first = virtual_return_sfen(*actual, BLACK, PAWN);
        if (!first || before->set(*first)) return 1;
        PairedVirtualHistory path;
        if (path.start(*actual, history, *before, BLACK, PAWN, 16, 8) != PairedHistoryStatus::Ready) return 1;
        const Move a = USIEngine::to_move(*actual, "1i1h");
        if (!a.is_ok() || !path.can_follow(*actual, *before, a)) return 1;
        actual->do_move(a);
        before->do_move(a);
        if (path.enter(*actual, *before) != PairedHistoryStatus::Ready) return 1;
        const Move b = USIEngine::to_move(*actual, "9a9b");
        if (!b.is_ok() || !path.can_follow(*actual, *before, b)) return 1;
        actual->do_move(b);
        before->do_move(b);
        if (path.enter(*actual, *before) != PairedHistoryStatus::Ready) return 1;
        const auto second = virtual_return_sfen(*before, BLACK, PAWN);
        if (!second || after->set(*second)
            || path.enter_transfer(*actual, *before, *after, ROOK) != PairedHistoryStatus::Unmapped
            || path.enter_transfer(*actual, *before, *after, PAWN) != PairedHistoryStatus::Ready
            || path.can_follow(*actual, *before, USIEngine::to_move(*actual, "1h1i"))) return 1;
        const auto third = virtual_return_sfen(*after, BLACK, PAWN);
        if (!third || nested->set(*third)
            || path.enter_transfer(*actual, *after, *nested, PAWN) != PairedHistoryStatus::Ready
            || path.leave_transfer(*actual, *before, *after)
            || !path.leave_transfer(*actual, *after, *nested)) return 1;
        const Move c = USIEngine::to_move(*actual, "1h1i");
        if (!c.is_ok() || !path.can_follow(*actual, *after, c)) return 1;
        actual->do_move(c);
        after->do_move(c);
        if (path.enter(*actual, *after) != PairedHistoryStatus::Ready
            || path.leave_transfer(*actual, *before, *after) || !path.leave(*actual, *after)) return 1;
        actual->undo_move(c);
        after->undo_move(c);
        if (!path.leave_transfer(*actual, *before, *after) || !path.leave(*actual, *before)) return 1;
        actual->undo_move(b);
        before->undo_move(b);
        if (!path.leave(*actual, *before)) return 1;
        actual->undo_move(a);
        before->undo_move(a);
        if (actual->sfen() != "k8/9/9/9/4R4/9/9/9/8K b 3P 1" || before->sfen() != *first
            || path.actual_size() != history.size() || path.virtual_size() != history.size() + 1) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        auto actual = std::make_unique<Position>();
        auto hypothetical = std::make_unique<Position>();
        if (actual->set("k8/9/9/9/4R4/9/9/9/8K b R2P 1")) return 1;
        const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*actual)};
        VirtualHandTransfers transfers, wrong;
        if (!transfers.add(PAWN) || !transfers.add(PAWN) || !transfers.add(ROOK)
            || !wrong.add(PAWN) || !wrong.add(ROOK)) return 1;
        const auto virtualSfen = virtual_return_sfen(*actual, BLACK, transfers);
        if (!virtualSfen || hypothetical->set(*virtualSfen)) return 1;
        PairedVirtualHistory path, rejected;
        if (rejected.start(*actual, history, *hypothetical, BLACK, wrong, 16, 12) != PairedHistoryStatus::Invalid
            || path.start(*actual, history, *hypothetical, BLACK, transfers, 16, 12) != PairedHistoryStatus::Ready)
            return 1;
        // 対応する着手を繰り返すと、双方の4回目を検出して経路を復元できる。
        const char* cycle[] = {"1i1h", "9a9b", "1h1i", "9b9a"};
        std::vector<Move> visited;
        for (int i = 0; i < 12; ++i) {
            const Move move = USIEngine::to_move(*actual, cycle[i % 4]);
            if (!move.is_ok() || !path.can_follow(*actual, *hypothetical, move)) return 1;
            actual->do_move(move);
            hypothetical->do_move(move);
            const auto status = path.enter(*actual, *hypothetical);
            if (i == 11) {
                if (status != PairedHistoryStatus::BothFourfold) return 1;
                actual->undo_move(move);
                hypothetical->undo_move(move);
            } else {
                if (status != PairedHistoryStatus::Ready) return 1;
                visited.push_back(move);
            }
        }
        while (!visited.empty()) {
            const Move move = visited.back();
            if (!path.leave(*actual, *hypothetical)) return 1;
            actual->undo_move(move);
            hypothetical->undo_move(move);
            visited.pop_back();
        }
        if (path.actual_size() != history.size() || path.virtual_size() != history.size() + 1
            || actual->sfen() != "k8/9/9/9/4R4/9/9/9/8K b R2P 1"
            || hypothetical->sfen() != *virtualSfen) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        auto actual = std::make_unique<Position>();
        auto hypothetical = std::make_unique<Position>();
        if (actual->set("k8/9/9/9/4R4/9/9/9/8K b P 1")) return 1;
        std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*actual)};
        const char* cycle[] = {"1i1h", "9a9b", "1h1i", "9b9a"};
        for (const char* token : cycle) {
            const Move move = USIEngine::to_move(*actual, token);
            if (!move.is_ok() || !actual->legal(move)) return 1;
            actual->do_move(move);
            history.emplace_back(*actual);
        }
        const auto actualSfen = actual->sfen();
        const auto virtualSfen = virtual_return_sfen(*actual, BLACK, PAWN);
        if (!virtualSfen || hypothetical->set(*virtualSfen)) return 1;
        VirtualRepetitionHistory path;
        if (path.start(*actual, history, *hypothetical, BLACK, PAWN, 16, 12) != HistoryStatus::Ready
            || path.size() != history.size() + 1) return 1;
        auto invalid = history;
        invalid.back().checked = !invalid.back().checked;
        VirtualRepetitionHistory rejected;
        if (rejected.start(*actual, invalid, *hypothetical, BLACK, PAWN, 16, 12) != HistoryStatus::InvalidHistory
            || rejected.start(*actual, history, *actual, BLACK, PAWN, 16, 12) != HistoryStatus::InvalidHistory
            || rejected.start(*actual, history, *hypothetical, BLACK, PAWN, 3, 12) != HistoryStatus::HistoryLimit)
            return 1;
        VirtualRepetitionHistory limited;
        if (limited.start(*actual, history, *hypothetical, BLACK, PAWN, 16, 0) != HistoryStatus::Ready) return 1;
        const Move first = USIEngine::to_move(*hypothetical, cycle[0]);
        hypothetical->do_move(first);
        if (limited.enter(*hypothetical) != HistoryStatus::PathLimit) return 1;
        hypothetical->undo_move(first);
        ExactRepetitionHistory actualPath;
        if (actualPath.start(*actual, history, 16, 8) != HistoryStatus::Ready) return 1;
        std::vector<Move> realVisited;
        std::vector<Move> visited;
        for (int i = 0; i < 12; ++i) {
            const Move move = USIEngine::to_move(*hypothetical, cycle[i % 4]);
            if (!move.is_ok() || !hypothetical->legal(move)) return 1;
            hypothetical->do_move(move);
            const auto status = path.enter(*hypothetical);
            // 同じ着手でも、実際の持駒では先に4回目となることがある。
            if (i < 8) {
                const Move realMove = USIEngine::to_move(*actual, cycle[i % 4]);
                if (!realMove.is_ok() || !actual->legal(realMove)) return 1;
                actual->do_move(realMove);
                const auto realStatus = actualPath.enter(*actual);
                if (i == 7) {
                    if (realStatus != HistoryStatus::Fourfold || status != HistoryStatus::Ready) return 1;
                    actual->undo_move(realMove);
                    while (!realVisited.empty()) {
                        if (!actualPath.leave()) return 1;
                        actual->undo_move(realVisited.back());
                        realVisited.pop_back();
                    }
                } else {
                    if (realStatus != HistoryStatus::Ready) return 1;
                    realVisited.push_back(realMove);
                }
            }
            if (i == 11) {
                if (status != HistoryStatus::Fourfold) return 1;
                hypothetical->undo_move(move);
            } else {
                if (status != HistoryStatus::Ready) return 1;
                visited.push_back(move);
            }
        }
        if (path.leave(*actual)) return 1;
        while (!visited.empty()) {
            if (!path.leave(*hypothetical)) return 1;
            hypothetical->undo_move(visited.back());
            visited.pop_back();
        }
        if (path.size() != history.size() + 1 || hypothetical->sfen() != *virtualSfen
            || actual->sfen() != actualSfen) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        auto actual = std::make_unique<Position>();
        auto hypothetical = std::make_unique<Position>();
        if (actual->set("k8/9/9/9/4R4/9/9/9/8K w p 1")) return 1;
        std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*actual)};
        for (const char* token : {"P*5d", "5e5d", "9a9b", "5d5f", "9b9a", "5f5e"}) {
            const Move move = USIEngine::to_move(*actual, token);
            if (!move.is_ok() || !actual->legal(move)) return 1;
            actual->do_move(move);
            history.emplace_back(*actual);
        }
        const auto virtualSfen = virtual_return_sfen(*actual, BLACK, PAWN);
        if (!virtualSfen || hypothetical->set(*virtualSfen)
            || !(history.front() == ExactHistoryPosition(*hypothetical))) return 1;
        VirtualRepetitionHistory path;
        if (path.start(*actual, history, *hypothetical, BLACK, PAWN, 16, 8) != HistoryStatus::Ready) return 1;
        // 仮想の根が実履歴の初形と一致するため、仮想経路を2周すると4回目になる。
        const char* cycle[] = {"9a9b", "1i1h", "9b9a", "1h1i"};
        std::vector<Move> visited;
        for (int i = 0; i < 8; ++i) {
            const Move move = USIEngine::to_move(*hypothetical, cycle[i % 4]);
            if (!move.is_ok() || !hypothetical->legal(move)) return 1;
            hypothetical->do_move(move);
            const auto status = path.enter(*hypothetical);
            if (i == 7) {
                if (status != HistoryStatus::Fourfold) return 1;
                hypothetical->undo_move(move);
            } else {
                if (status != HistoryStatus::Ready) return 1;
                visited.push_back(move);
            }
        }
        while (!visited.empty()) {
            if (!path.leave(*hypothetical)) return 1;
            hypothetical->undo_move(visited.back());
            visited.pop_back();
        }
        if (hypothetical->sfen() != *virtualSfen || path.size() != history.size() + 1) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        auto actual = std::make_unique<Position>();
        auto hypothetical = std::make_unique<Position>();
        auto testCycles = [&](const std::string& start, const std::vector<const char*>& prehistory,
                              const std::vector<const char*>& cycle, int count, PairedHistoryStatus expected) {
            if (actual->set(start)) return false;
            std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*actual)};
            for (const char* token : prehistory) {
                const Move move = USIEngine::to_move(*actual, token);
                if (!move.is_ok() || !actual->legal(move)) return false;
                actual->do_move(move);
                history.emplace_back(*actual);
            }
            const auto before = actual->sfen();
            const auto virtualSfen = virtual_return_sfen(*actual, BLACK, PAWN);
            if (!virtualSfen || hypothetical->set(*virtualSfen)) return false;
            PairedVirtualHistory pair;
            if (pair.start(*actual, history, *hypothetical, BLACK, PAWN, 32, 16) != PairedHistoryStatus::Ready)
                return false;
            const auto realSize = pair.actual_size(), virtualSize = pair.virtual_size();
            if (pair.can_follow(*actual, *hypothetical, Move::none()) || pair.leave(*actual, *hypothetical)) return false;
            std::vector<Move> visited;
            for (int i = 0; i < count; ++i) {
                const Move move = USIEngine::to_move(*hypothetical, cycle[i % cycle.size()]);
                if (!move.is_ok() || !pair.can_follow(*actual, *hypothetical, move)) return false;
                actual->do_move(move);
                hypothetical->do_move(move);
                const auto status = pair.enter(*actual, *hypothetical);
                if (i + 1 == count) {
                    if (status != expected || pair.actual_size() != realSize + visited.size()
                        || pair.virtual_size() != virtualSize + visited.size()) return false;
                    actual->undo_move(move);
                    hypothetical->undo_move(move);
                } else {
                    if (status != PairedHistoryStatus::Ready) return false;
                    visited.push_back(move);
                }
            }
            while (!visited.empty()) {
                if (!pair.leave(*actual, *hypothetical)) return false;
                actual->undo_move(visited.back());
                hypothetical->undo_move(visited.back());
                visited.pop_back();
            }
            return actual->sfen() == before && hypothetical->sfen() == *virtualSfen
                && pair.actual_size() == realSize && pair.virtual_size() == virtualSize;
        };
        const std::vector<const char*> blackCycle{"1i1h", "9a9b", "1h1i", "9b9a"};
        const std::vector<const char*> whiteCycle{"9a9b", "1i1h", "9b9a", "1h1i"};
        if (!testCycles("k8/9/9/9/4R4/9/9/9/8K b P 1", blackCycle, blackCycle, 8,
                        PairedHistoryStatus::ActualFourfold)
            || !testCycles("k8/9/9/9/4R4/9/9/9/8K w p 1",
                           {"P*5d", "5e5d", "9a9b", "5d5f", "9b9a", "5f5e"}, whiteCycle, 8,
                           PairedHistoryStatus::VirtualFourfold)
            || !testCycles("k8/9/9/9/4R4/9/9/9/8K b P 1", {}, blackCycle, 12,
                           PairedHistoryStatus::BothFourfold)) return 1;
        // 仮想側だけにある歩の合駒は、実局面に対応づけない。
        if (actual->set("k8/9/9/9/9/9/R8/9/8K w P 1")) return 1;
        const auto actualSfen = actual->sfen();
        const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*actual)};
        const auto virtualSfen = virtual_return_sfen(*actual, BLACK, PAWN);
        if (!virtualSfen || hypothetical->set(*virtualSfen)) return 1;
        PairedVirtualHistory pair;
        if (pair.start(*actual, history, *hypothetical, BLACK, PAWN, 16, 8) != PairedHistoryStatus::Ready
            || !pair.actual_defenses_covered(*actual, *hypothetical)
            || pair.can_follow(*actual, *hypothetical, USIEngine::to_move(*hypothetical, "P*9f"))
            || actual->sfen() != actualSfen || hypothetical->sfen() != *virtualSfen) return 1;
        const auto realSize = pair.actual_size(), virtualSize = pair.virtual_size();
        const Move virtualOnly = USIEngine::to_move(*hypothetical, "P*9f");
        hypothetical->do_move(virtualOnly);
        if (pair.enter(*actual, *hypothetical) != PairedHistoryStatus::Unmapped
            || pair.actual_size() != realSize || pair.virtual_size() != virtualSize) return 1;
        hypothetical->undo_move(virtualOnly);
        if (!pair.can_detach_defense(*actual, *hypothetical, virtualOnly)) return 1;
        hypothetical->do_move(virtualOnly);
        if (pair.enter_detached(*hypothetical) != HistoryStatus::Ready || pair.actual_size() != realSize
            || pair.virtual_size() != virtualSize + 1 || actual->sfen() != actualSfen) return 1;
        const Move capture = USIEngine::to_move(*hypothetical, "9g9f");
        if (!capture.is_ok() || !hypothetical->legal(capture)
            || pair.can_follow(*actual, *hypothetical, capture)) return 1;
        hypothetical->do_move(capture);
        if (pair.enter_detached(*hypothetical) != HistoryStatus::Ready
            || pair.actual_size() != realSize || pair.virtual_size() != virtualSize + 2) return 1;
        // 仮想側だけの合駒を取って返すと、同じ歩でさらに合駒できる。
        auto returned = std::make_unique<Position>();
        const auto returnedSfen = virtual_return_sfen(*hypothetical, BLACK, PAWN);
        if (!returnedSfen || returned->set(*returnedSfen)
            || pair.enter_detached_transfer(*actual, *hypothetical, *returned, ROOK) != HistoryStatus::InvalidHistory
            || pair.enter_detached_transfer(*actual, *hypothetical, *returned, PAWN) != HistoryStatus::Ready
            || pair.leave_detached(*returned) || actual->sfen() != actualSfen) return 1;
        const Move nextBlock = USIEngine::to_move(*returned, "P*9e");
        if (!nextBlock.is_ok() || !returned->legal(nextBlock)) return 1;
        returned->do_move(nextBlock);
        if (pair.enter_detached(*returned) != HistoryStatus::Ready
            || pair.leave_detached_transfer(*actual, *hypothetical, *returned)
            || !pair.leave_detached(*returned)) return 1;
        returned->undo_move(nextBlock);
        if (!pair.leave_detached_transfer(*actual, *hypothetical, *returned)
            || pair.actual_size() != realSize || pair.virtual_size() != virtualSize + 2) return 1;
        if (!pair.leave_detached(*hypothetical)) return 1;
        hypothetical->undo_move(capture);
        if (!pair.leave_detached(*hypothetical)) return 1;
        hypothetical->undo_move(virtualOnly);
        if (pair.actual_size() != realSize || pair.virtual_size() != virtualSize
            || pair.leave_detached(*hypothetical) || actual->sfen() != actualSfen
            || hypothetical->sfen() != *virtualSfen) return 1;
        // 仮想側だけの合駒の後に同じ局面を4回生じさせる人工的な合法手の列。
        PairedVirtualHistory detachedCycle;
        if (detachedCycle.start(*actual, history, *hypothetical, BLACK, PAWN, 16, 13) != PairedHistoryStatus::Ready
            || !detachedCycle.can_detach_defense(*actual, *hypothetical, virtualOnly)) return 1;
        hypothetical->do_move(virtualOnly);
        if (detachedCycle.enter_detached(*hypothetical) != HistoryStatus::Ready) return 1;
        std::vector<Move> detachedMoves{virtualOnly};
        const char* virtualCycle[] = {"1i1h", "9a8a", "1h1i", "8a9a"};
        for (int i = 0; i < 12; ++i) {
            const Move move = USIEngine::to_move(*hypothetical, virtualCycle[i % 4]);
            if (!move.is_ok() || !hypothetical->legal(move)) return 1;
            hypothetical->do_move(move);
            const auto status = detachedCycle.enter_detached(*hypothetical);
            if (i == 11) {
                if (status != HistoryStatus::Fourfold) return 1;
                hypothetical->undo_move(move);
            } else {
                if (status != HistoryStatus::Ready) return 1;
                detachedMoves.push_back(move);
            }
        }
        while (!detachedMoves.empty()) {
            if (!detachedCycle.leave_detached(*hypothetical)) return 1;
            hypothetical->undo_move(detachedMoves.back());
            detachedMoves.pop_back();
        }
        if (detachedCycle.actual_size() != realSize || detachedCycle.virtual_size() != virtualSize
            || actual->sfen() != actualSfen || hypothetical->sfen() != *virtualSfen
            || !detachedCycle.can_follow(*actual, *hypothetical, USIEngine::to_move(*hypothetical, "9a8a"))) return 1;
        PairedVirtualHistory limited;
        if (limited.start(*actual, history, *hypothetical, BLACK, PAWN, 16, 0) != PairedHistoryStatus::Ready
            || !limited.can_detach_defense(*actual, *hypothetical, virtualOnly)) return 1;
        hypothetical->do_move(virtualOnly);
        if (limited.enter_detached(*hypothetical) != HistoryStatus::PathLimit
            || limited.actual_size() != realSize || limited.virtual_size() != virtualSize) return 1;
        hypothetical->undo_move(virtualOnly);
        const Move escape = USIEngine::to_move(*hypothetical, "9a8a");
        if (!limited.can_follow(*actual, *hypothetical, escape)) return 1;
        actual->do_move(escape);
        hypothetical->do_move(escape);
        if (limited.enter(*actual, *hypothetical) != PairedHistoryStatus::Limit
            || limited.actual_size() != realSize || limited.virtual_size() != virtualSize) return 1;
        actual->undo_move(escape);
        hypothetical->undo_move(escape);
        if (actual->sfen() != actualSfen || hypothetical->sfen() != *virtualSfen) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        auto actual = std::make_unique<Position>();
        auto hypothetical = std::make_unique<Position>();
        auto prepare = [&](const std::string& sfen, Color attacker, PieceType captured) {
            if (actual->set(sfen)) return false;
            const auto virtualSfen = virtual_return_sfen(*actual, attacker, captured);
            return virtualSfen && !hypothetical->set(*virtualSfen);
        };
        // 金を返しても手元に1枚残る場合、G*7cまでの1手詰めを両経路で証明できる。
        if (!prepare("l4+R2l/5S3/p2k1pnpp/2Pppb3/6p1P/P2s5/NP2+nPPR1/2+bS2GK1/L6NL b 2GSPg4p 95", BLACK, GOLD)) return 1;
        auto history = std::vector<ExactHistoryPosition>{ExactHistoryPosition(*actual)};
        auto before = actual->sfen(), virtualBefore = hypothetical->sfen();
        PairedVirtualProof proof;
        if (proof.run(*actual, *hypothetical, history, BLACK, GOLD, 1, 1000, 16) != PairedProofStatus::Mate
            || actual->sfen() != before || hypothetical->sfen() != virtualBefore) return 1;
        const auto needed = proof.nodes_searched();
        if (needed < 2 || proof.run(*actual, *hypothetical, history, BLACK, GOLD, 1, needed - 1, 16) != PairedProofStatus::Limit
            || proof.run(*actual, *hypothetical, history, BLACK, GOLD, 1, needed, 16) != PairedProofStatus::Mate
            || actual->sfen() != before || hypothetical->sfen() != virtualBefore) return 1;
        std::atomic<bool> stoppedPair{true};
        if (proof.run(*actual, *hypothetical, history, BLACK, GOLD, 1, 1000, 16, &stoppedPair) != PairedProofStatus::Stopped
            || proof.nodes_searched() != 0 || actual->sfen() != before || hypothetical->sfen() != virtualBefore) return 1;
        auto invalidHistory = history;
        invalidHistory.back().checked = !invalidHistory.back().checked;
        if (proof.run(*actual, *hypothetical, invalidHistory, BLACK, GOLD, 1, 1000, 16) != PairedProofStatus::Invalid)
            return 1;
        // 唯一の金を玉方に返すとG*7cを指せない。
        if (!prepare("l4+R2l/5S3/p2k1pnpp/2Pppb3/6p1P/P2s5/NP2+nPPR1/2+bS2GK1/L6NL b GSP2g4p 95", BLACK, GOLD)) return 1;
        history = {ExactHistoryPosition(*actual)};
        before = actual->sfen(); virtualBefore = hypothetical->sfen();
        if (proof.run(*actual, *hypothetical, history, BLACK, GOLD, 1, 1000, 16) != PairedProofStatus::RefutedWithinDepth
            || actual->sfen() != before || hypothetical->sfen() != virtualBefore) return 1;
        // 玉方の全応手が必要な3手詰め。返した歩を含む両側の応手を対応づける。
        if (!prepare("l5+R1l/4kS3/p4pnpp/2Pppb3/6p1P/P2s5/NP2+nPPR1/2+bS2GK1/L6NL b 3GSP4p 93", BLACK, PAWN)) return 1;
        history = {ExactHistoryPosition(*actual)};
        before = actual->sfen(); virtualBefore = hypothetical->sfen();
        if (proof.run(*actual, *hypothetical, history, BLACK, PAWN, 1, 100000, 16) != PairedProofStatus::RefutedWithinDepth
            || proof.run(*actual, *hypothetical, history, BLACK, PAWN, 3, 100000, 16) != PairedProofStatus::Mate
            || actual->sfen() != before || hypothetical->sfen() != virtualBefore) return 1;
        // 返した歩の合駒が仮想側だけで合法。実側に対応できず、未確定とする。
        if (!prepare("2+N2l3/3Pn4/kSK6/9/2B2b3/p8/1g7/9/9 w P 20", BLACK, PAWN)) return 1;
        history = {ExactHistoryPosition(*actual)};
        before = actual->sfen(); virtualBefore = hypothetical->sfen();
        if (proof.run(*actual, *hypothetical, history, BLACK, PAWN, 2, 1000, 16) != PairedProofStatus::Unknown
            || actual->sfen() != before || hypothetical->sfen() != virtualBefore) return 1;
        // 仮想側だけの歩合を別枝で試すと、同角で直ちに詰む。
        if (proof.run(*actual, *hypothetical, history, BLACK, PAWN, 2, 1000, 16, nullptr, true) != PairedProofStatus::Mate
            || proof.detached_branches() != 1 || actual->sfen() != before || hypothetical->sfen() != virtualBefore)
            return 1;
        const auto detachedNodes = proof.nodes_searched();
        if (detachedNodes < 3
            || proof.run(*actual, *hypothetical, history, BLACK, PAWN, 2, detachedNodes - 1, 16, nullptr, true) != PairedProofStatus::Limit
            || actual->sfen() != before || hypothetical->sfen() != virtualBefore
            || proof.run(*actual, *hypothetical, history, BLACK, PAWN, 2, detachedNodes, 16, nullptr, true) != PairedProofStatus::Mate)
            return 1;
        // 問題集からの合法な1手の履歴。香を返すと、玉方に実側にはない2通りの合駒が増える。
        if (actual->set("lK1g1k1nl/g2+Bs1g2/2nSps1p1/pN6p/1+r7/P3P2GP/2PP1P3/6L2/+n5+r2 w 6Pbsl2p 114")) return 1;
        history = {ExactHistoryPosition(*actual)};
        const Move check = USIEngine::to_move(*actual, "8e8d");
        if (!check.is_ok() || !actual->legal(check) || !actual->gives_check(check)) return 1;
        actual->do_move(check);
        history.emplace_back(*actual);
        const auto returned = virtual_return_sfen(*actual, WHITE, LANCE);
        if (!returned || hypothetical->set(*returned)) return 1;
        before = actual->sfen(); virtualBefore = hypothetical->sfen();
        const auto conservative = proof.run(*actual, *hypothetical, history, WHITE, LANCE, 4, 100000, 16);
        const auto detached = proof.run(*actual, *hypothetical, history, WHITE, LANCE, 4, 100000, 16, nullptr, true);
        if (conservative != PairedProofStatus::Unknown || detached != PairedProofStatus::Mate
            || proof.detached_branches() < 2 || actual->sfen() != before || hypothetical->sfen() != virtualBefore) {
            std::cerr << "paired lance " << int(conservative) << " " << int(detached) << " branches "
                      << proof.detached_branches() << " nodes " << proof.nodes_searched() << '\n';
            return 1;
        }
        const auto lanceNodes = proof.nodes_searched();
        if (lanceNodes < 2
            || proof.run(*actual, *hypothetical, history, WHITE, LANCE, 4, lanceNodes - 1, 16, nullptr, true) != PairedProofStatus::Limit
            || actual->sfen() != before || hypothetical->sfen() != virtualBefore
            || proof.run(*actual, *hypothetical, history, WHITE, LANCE, 4, lanceNodes, 16, nullptr, true) != PairedProofStatus::Mate
            || actual->sfen() != before || hypothetical->sfen() != virtualBefore) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        auto actual = std::make_unique<Position>();
        InterpositionContinuation continuation;
        // 19手目の歩合を同角で取り、その歩を玉方へ返しても通常の詰み。
        if (actual->set("2+N2l3/3Pn4/kSK6/9/2B2b3/p8/1g7/9/9 w 2r3g3s2n3l16p 20")) return 1;
        auto history = std::vector<ExactHistoryPosition>{ExactHistoryPosition(*actual)};
        auto before = actual->sfen();
        const auto defense = USIEngine::to_move(*actual, "P*8d");
        if (!defense.is_ok() || continuation.run(*actual, history, defense, false, 0, 100, 16)
                                != InterpositionContinuationStatus::VirtualMateWithinBound
            || actual->sfen() != before) return 1;
        const auto needed = continuation.nodes_searched();
        if (needed < 4 || continuation.run(*actual, history, defense, false, 0, needed - 1, 16)
                              != InterpositionContinuationStatus::Limit
            || actual->sfen() != before
            || continuation.run(*actual, history, defense, false, 0, needed, 16)
                              != InterpositionContinuationStatus::VirtualMateWithinBound
            || continuation.run(*actual, history, defense, true, 0, 100, 16) != InterpositionContinuationStatus::Invalid
            || actual->sfen() != before) return 1;
        std::atomic<bool> stop{true};
        if (continuation.run(*actual, history, defense, false, 0, 100, 16, &stop)
                != InterpositionContinuationStatus::Stopped || continuation.nodes_searched() != 0) return 1;
        auto invalid = history;
        invalid.back().checked = !invalid.back().checked;
        if (continuation.run(*actual, invalid, defense, false, 0, 100, 16) != InterpositionContinuationStatus::Unknown
            || continuation.run(*actual, history, Move::none(), false, 0, 100, 16) != InterpositionContinuationStatus::Invalid
            || actual->sfen() != before) return 1;
        // 問題集の5手詰め。歩合を取って歩を返した後、通常の詰みにはさらに2手かかる。
        if (actual->set("lK1g1k1nl/g2+Bs1g2/2nSps1p1/pN6p/1+r7/P3P2GP/2PP1P3/6L2/+n5+r2 w 6Pbsl2p 114")) return 1;
        history = {ExactHistoryPosition(*actual)};
        const auto check = USIEngine::to_move(*actual, "8e8d");
        if (!check.is_ok() || !actual->legal(check) || !actual->gives_check(check)) return 1;
        actual->do_move(check);
        history.emplace_back(*actual);
        before = actual->sfen();
        const auto pawnBlock = USIEngine::to_move(*actual, "P*8c");
        if (!pawnBlock.is_ok()
            || continuation.run(*actual, history, pawnBlock, false, 0, 10000, 16)
                   != InterpositionContinuationStatus::NoVirtualProofWithinBound
            || continuation.run(*actual, history, pawnBlock, false, 2, 10000, 16, nullptr, true)
                   != InterpositionContinuationStatus::VirtualMateWithinBound
            || actual->sfen() != before) return 1;
        const auto twoPlyNodes = continuation.nodes_searched();
        if (twoPlyNodes < 4
            || continuation.run(*actual, history, pawnBlock, false, 2, twoPlyNodes - 1, 16, nullptr, true)
                   != InterpositionContinuationStatus::Limit
            || actual->sfen() != before
            || continuation.run(*actual, history, pawnBlock, false, 2, twoPlyNodes, 16, nullptr, true)
                   != InterpositionContinuationStatus::VirtualMateWithinBound
            || actual->sfen() != before) return 1;
        // 別の5手標本。角合を取る香は、成れば詰み、不成なら玉が逃げられる。
        if (actual->set("+P5k1l/2+R6/p2npggp1/3K1pL1p/3BP2P1/P1S1r3P/2PP1P1S1/3GGL3/9 b S3NL5Pbs 151")) return 1;
        history = {ExactHistoryPosition(*actual)};
        const auto lanceCheck = USIEngine::to_move(*actual, "3d3c");
        if (!lanceCheck.is_ok() || !actual->legal(lanceCheck) || !actual->gives_check(lanceCheck)) return 1;
        actual->do_move(lanceCheck);
        history.emplace_back(*actual);
        before = actual->sfen();
        const auto bishopBlock = USIEngine::to_move(*actual, "B*3b");
        if (!bishopBlock.is_ok()
            || continuation.run(*actual, history, bishopBlock, true, 0, 1000, 16)
                   != InterpositionContinuationStatus::VirtualMateWithinBound
            || continuation.run(*actual, history, bishopBlock, false, 0, 1000, 16)
                   != InterpositionContinuationStatus::NoVirtualProofWithinBound
            || actual->sfen() != before) return 1;
        // 盤上の銀を動かして合駒にする例。取った銀を玉方の持駒として返す。
        if (actual->set("lns4nl/1k1g3R1/p1pSG4/1S3pp1p/9/1PP3P2/P2PPP2P/6S2/1+b1GKG1NL b 4Prbnlp 55")) return 1;
        history = {ExactHistoryPosition(*actual)};
        const auto dragonCheck = USIEngine::to_move(*actual, "2b6b+");
        if (!dragonCheck.is_ok() || !actual->legal(dragonCheck) || !actual->gives_check(dragonCheck)) return 1;
        actual->do_move(dragonCheck);
        history.emplace_back(*actual);
        before = actual->sfen();
        const auto movingBlock = USIEngine::to_move(*actual, "7a7b");
        if (!movingBlock.is_ok() || movingBlock.is_drop()
            || continuation.run(*actual, history, movingBlock, false, 0, 1000, 16)
                   != InterpositionContinuationStatus::VirtualMateWithinBound
            || actual->sfen() != before) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        auto actual = std::make_unique<Position>();
        InterpositionBaseline baseline;
        InterpositionContinuation continuation;
        // 合駒以外に逃れがない。合駒を除けば0手が基準となる。
        if (actual->set("2+N2l3/3Pn4/kSK6/9/2B2b3/p8/1g7/9/9 w 2r3g3s2n3l16p 20")) return 1;
        auto history = std::vector<ExactHistoryPosition>{ExactHistoryPosition(*actual)};
        auto before = actual->sfen();
        if (baseline.run(*actual, history, 0, 10000, 16) != InterpositionBaselineStatus::ExactOrdinary
            || baseline.run(*actual, history, 2, 10000, 16) != InterpositionBaselineStatus::NotExactOrdinary
            || baseline.run(*actual, history, 1, 10000, 16) != InterpositionBaselineStatus::Invalid
            || baseline.run(*actual, history, 0, 0, 16) != InterpositionBaselineStatus::Limit
            || baseline.nodes_searched() != 0 || actual->sfen() != before) return 1;
        std::atomic<bool> stop{true};
        if (baseline.run(*actual, history, 0, 10000, 16, &stop) != InterpositionBaselineStatus::Stopped
            || baseline.nodes_searched() != 0 || actual->sfen() != before) return 1;
        auto invalid = history;
        invalid.back().checked = !invalid.back().checked;
        if (baseline.run(*actual, invalid, 0, 10000, 16) != InterpositionBaselineStatus::Unknown) return 1;
        // 問題集5手標本5行目。合駒を除いた玉の逃走には1手で詰みがあり、基準は2手。
        if (actual->set("l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88")) return 1;
        history = {ExactHistoryPosition(*actual)};
        auto check = USIEngine::to_move(*actual, "2i3i");
        if (!check.is_ok() || !actual->legal(check) || !actual->gives_check(check)) return 1;
        actual->do_move(check);
        history.emplace_back(*actual);
        before = actual->sfen();
        if (baseline.run(*actual, history, 0, 10000, 16) != InterpositionBaselineStatus::NotExactOrdinary
            || baseline.run(*actual, history, 2, 10000, 16) != InterpositionBaselineStatus::ExactOrdinary
            || actual->sfen() != before) return 1;
        const auto exactNodes = baseline.nodes_searched();
        if (baseline.run(*actual, history, 2, 10000, 1) != InterpositionBaselineStatus::Unknown
            || actual->sfen() != before) return 1;
        const auto needed = exactNodes;
        if (needed < 2 || baseline.run(*actual, history, 2, needed - 1, 16) != InterpositionBaselineStatus::Limit
            || actual->sfen() != before || baseline.run(*actual, history, 2, needed, 16) != InterpositionBaselineStatus::ExactOrdinary
            || baseline.run(*actual, history, 4, 10000, 16) != InterpositionBaselineStatus::NotExactOrdinary) return 1;
        const Move usefulBlock = USIEngine::to_move(*actual, "B*4i");
        if (!usefulBlock.is_ok() || continuation.run(*actual, history, usefulBlock, false, 2, 100000, 16, nullptr, true)
                != InterpositionContinuationStatus::NoVirtualProofWithinBound || actual->sfen() != before) return 1;
        // 別の標本では、歩合を取って歩を返した後も同じ2手以内に詰む。
        if (actual->set("6+Rnl/4pg3/p4S1kp/1pP1S1pp1/9/4L4/PPN1gPP1P/2K1S+r2L/L8 w 2BG2N2Pgs4p 110")) return 1;
        history = {ExactHistoryPosition(*actual)};
        check = USIEngine::to_move(*actual, "4h5h");
        if (!check.is_ok() || !actual->legal(check) || !actual->gives_check(check)) return 1;
        actual->do_move(check);
        history.emplace_back(*actual);
        before = actual->sfen();
        const Move pawnBlock = USIEngine::to_move(*actual, "P*6h");
        if (baseline.run(*actual, history, 0, 100000, 16) != InterpositionBaselineStatus::NotExactOrdinary
            || baseline.run(*actual, history, 2, 100000, 16) != InterpositionBaselineStatus::ExactOrdinary
            || baseline.run(*actual, history, 4, 100000, 16) != InterpositionBaselineStatus::NotExactOrdinary
            || !pawnBlock.is_ok()
            || continuation.run(*actual, history, pawnBlock, false, 2, 100000, 16, nullptr, true)
                   != InterpositionContinuationStatus::VirtualMateWithinBound
            || actual->sfen() != before) return 1;
    }
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
    {
        using namespace Mate::GpsDfpn;
        auto actual = std::make_unique<Position>();
        SimpleFutilityStudy study;
        // 末端0手の王手局面に残る合駒も、後続の合駒として検出する。
        if (actual->set("2+N2l3/3Pn4/kSK6/3B5/5b3/p8/1g7/9/9 b 2r3g3s2n3l16p 19")) return 1;
        auto boundaryHistory = std::vector<ExactHistoryPosition>{ExactHistoryPosition(*actual)};
        const auto boundaryMove = USIEngine::to_move(*actual, "6d7e");
        HistoryBoundedProof observer;
        const auto boundaryResult = observer.run(*actual, 1, 10000, 16, nullptr, &boundaryHistory,
                                                  false, nullptr, boundaryMove, nullptr, true);
        if (!boundaryMove.is_ok() || !observer.nested_interposition_seen()
            || boundaryResult.status == ProofLineStatus::NodeLimit || boundaryResult.status == ProofLineStatus::HistoryUnsupported)
            return 1;
        if (actual->set("2+N2l3/3Pn4/kSK6/9/2B2b3/p8/1g7/9/9 w 2r3g3s2n3l16p 20")) return 1;
        auto history = std::vector<ExactHistoryPosition>{ExactHistoryPosition(*actual)};
        auto before = actual->sfen();
        const Move block = USIEngine::to_move(*actual, "P*8d");
        if (study.run(*actual, history, block, false, 0, 10000, 16) != SimpleFutilityStatus::CertifiedRestricted
            || study.nested_interposition_seen() || actual->sfen() != before) return 1;
        const auto needed = study.nodes_searched();
        const MoveList<LEGAL_ALL> defenses(*actual);
        if (defenses.size() != 6) return 1;
        for (const Move move : defenses)
            if (!move.is_drop()
                || study.run(*actual, history, move, false, 0, 10000, 16) != SimpleFutilityStatus::CertifiedRestricted
                || study.nested_interposition_seen() || actual->sfen() != before) return 1;
        RecursiveZeroPrefixStudy cachedPrefix;
        const auto cachedStatus = cachedPrefix.run(*actual, history, BLACK, 2, 100000, 16,
                                                   nullptr, Move::none(), false, true);
        if ((cachedStatus != ZeroPrefixStatus::MateWithinBound && cachedStatus != ZeroPrefixStatus::Unknown)
            || cachedPrefix.baseline_preparations() != 1 || cachedPrefix.baseline_reuses() != 5
            || actual->sfen() != before) return 1;
        RecursiveZeroPrefixStudy uncachedPrefix;
        if (uncachedPrefix.run(*actual, history, BLACK, 2, 100000, 16,
                               nullptr, Move::none(), false, true, false, false) != cachedStatus
            || uncachedPrefix.root_excluded_interpositions() != cachedPrefix.root_excluded_interpositions()
            || uncachedPrefix.baseline_preparations() != 6 || uncachedPrefix.baseline_reuses()
            || cachedPrefix.nodes_searched() >= uncachedPrefix.nodes_searched() || actual->sfen() != before) return 1;
        // 同一局面・履歴の6種類の合駒は、基準を一度だけ証明して再利用できる。
        SimpleFutilityStudy prepared;
        if (prepared.prepare(*actual, history, 0, 10000, 16) != BaselinePreparationStatus::Ready) return 1;
        const auto preparationNodes = prepared.nodes_searched();
        std::uint64_t sharedNodes = preparationNodes, separateNodes = 0;
        for (const Move move : defenses) {
            if (prepared.check_prepared(*actual, history, move, false, 10000, 16)
                    != SimpleFutilityStatus::CertifiedRestricted) return 1;
            sharedNodes += prepared.nodes_searched();
            if (study.run(*actual, history, move, false, 0, 10000, 16)
                    != SimpleFutilityStatus::CertifiedRestricted) return 1;
            separateNodes += study.nodes_searched();
        }
        auto wrongHistory = history;
        wrongHistory.back().checked = !wrongHistory.back().checked;
        auto wrongPosition = std::make_unique<Position>();
        const auto otherPly = before.substr(0, before.rfind(' ') + 1) + "22";
        if (sharedNodes >= separateNodes || wrongPosition->set(otherPly)
            || prepared.check_prepared(*actual, wrongHistory, block, false, 10000, 16) != SimpleFutilityStatus::Invalid
            || prepared.check_prepared(*wrongPosition, history, block, false, 10000, 16) != SimpleFutilityStatus::Invalid
            || prepared.check_prepared(*actual, history, block, false, 10000, 15) != SimpleFutilityStatus::Invalid
            || prepared.prepare(*actual, history, 0, 0, 16) != BaselinePreparationStatus::Limit
            || prepared.check_prepared(*actual, history, block, false, 10000, 16) != SimpleFutilityStatus::Invalid
            || actual->sfen() != before) return 1;
        if (needed < 2 || study.run(*actual, history, block, false, 0, needed - 1, 16) != SimpleFutilityStatus::Limit
            || actual->sfen() != before || study.run(*actual, history, block, false, 0, needed, 16) != SimpleFutilityStatus::CertifiedRestricted)
            return 1;
        if (study.run(*actual, history, Move::none(), false, 0, 10000, 16) != SimpleFutilityStatus::Invalid
            || study.run(*actual, history, block, false, 1, 10000, 16) != SimpleFutilityStatus::Invalid
            || actual->sfen() != before) return 1;
        // 合駒を返すと再び合駒できる場合は、再帰終端の証明として区別する。
        if (actual->set("k8/2G6/1G7/9/9/9/9/9/R7K w p 1")) return 1;
        history = {ExactHistoryPosition(*actual)};
        before = actual->sfen();
        const Move repeatedBlock = USIEngine::to_move(*actual, "P*9h");
        if (!repeatedBlock.is_ok()
            || study.run(*actual, history, repeatedBlock, false, 0, 10000, 16)
                   != SimpleFutilityStatus::NotEstablished
            || study.run(*actual, history, repeatedBlock, false, 0, 10000, 16, nullptr, true)
                   != SimpleFutilityStatus::CertifiedRecursiveVirtual || actual->sfen() != before) return 1;
        // 基準2手で、返却後は玉の逃走と王手を経てから再帰終端になる。
        if (actual->set("1kB6/3G5/1L7/1N7/9/9/9/1R7/8K w p 1")) return 1;
        history = {ExactHistoryPosition(*actual)};
        before = actual->sfen();
        const Move twoBlock = USIEngine::to_move(*actual, "P*8b");
        if (!twoBlock.is_ok()
            || study.run(*actual, history, twoBlock, false, 2, 100000, 16)
                   != SimpleFutilityStatus::NotEstablished
            || study.run(*actual, history, twoBlock, false, 2, 100000, 16, nullptr, true)
                   != SimpleFutilityStatus::CertifiedRecursiveVirtual
            || actual->sfen() != before) return 1;
        RecursiveZeroPrefixStudy recursiveBoundedPrefix;
        const auto nonrecursiveBounded = recursiveBoundedPrefix.run(*actual, history, BLACK, 2, 100000, 16,
                                                                   nullptr, Move::none(), false, true, false);
        const bool excludedWithoutRecursive = std::find(recursiveBoundedPrefix.root_excluded_interpositions().begin(),
                                                       recursiveBoundedPrefix.root_excluded_interpositions().end(), twoBlock)
                                            != recursiveBoundedPrefix.root_excluded_interpositions().end();
        const auto recursiveBounded = recursiveBoundedPrefix.run(*actual, history, BLACK, 2, 100000, 16,
                                                                nullptr, Move::none(), false, true, true);
        if (nonrecursiveBounded != ZeroPrefixStatus::MateWithinBound || !excludedWithoutRecursive
            || recursiveBounded != ZeroPrefixStatus::MateWithinBound
            || recursiveBoundedPrefix.excluded_recursive_virtual() != 1
            || std::find(recursiveBoundedPrefix.root_excluded_interpositions().begin(),
                         recursiveBoundedPrefix.root_excluded_interpositions().end(), twoBlock)
                   == recursiveBoundedPrefix.root_excluded_interpositions().end()
            || actual->sfen() != before) {
            std::cerr << "recursive bounded status " << int(nonrecursiveBounded) << ' ' << int(recursiveBounded)
                      << " excluded " << recursiveBoundedPrefix.excluded_recursive_virtual() << '\n';
            return 1;
        }
        const auto recursiveBoundedNodes = recursiveBoundedPrefix.nodes_searched();
        if (recursiveBoundedNodes < 2
            || recursiveBoundedPrefix.run(*actual, history, BLACK, 2, recursiveBoundedNodes - 1, 16,
                                          nullptr, Move::none(), false, true, true) != ZeroPrefixStatus::Limit
            || actual->sfen() != before) return 1;
        std::atomic<bool> stopped{true};
        if (study.run(*actual, history, block, false, 0, 10000, 16, &stopped) != SimpleFutilityStatus::Stopped
            || actual->sfen() != before) return 1;
        // 基準2手の例。歩合を取って歩を返しても2手以内に詰む。
        if (actual->set("6+Rnl/4pg3/p4S1kp/1pP1S1pp1/9/4L4/PPN1gPP1P/2K1S+r2L/L8 w 2BG2N2Pgs4p 110")) return 1;
        history = {ExactHistoryPosition(*actual)};
        const auto check = USIEngine::to_move(*actual, "4h5h");
        if (!check.is_ok() || !actual->legal(check) || !actual->gives_check(check)) return 1;
        actual->do_move(check);
        history.emplace_back(*actual);
        before = actual->sfen();
        const auto pawnBlock = USIEngine::to_move(*actual, "P*6h");
        SimpleFutilityStudy historyBound;
        auto reloaded = std::make_unique<Position>();
        if (historyBound.prepare(*actual, history, 2, 100000, 16) != BaselinePreparationStatus::Ready
            || reloaded->set(before)
            || historyBound.check_prepared(*reloaded, history, pawnBlock, false, 100000, 16)
                   != SimpleFutilityStatus::Unknown) return 1;
        const auto candidate = study.run(*actual, history, pawnBlock, false, 2, 100000, 16);
        if (candidate != SimpleFutilityStatus::CertifiedRestricted || !study.nested_interposition_seen()
            || actual->sfen() != before) return 1;
        const auto nestedNodes = study.nodes_searched();
        if (nestedNodes < 2 || study.run(*actual, history, pawnBlock, false, 2, nestedNodes - 1, 16)
                                   != SimpleFutilityStatus::Limit
            || actual->sfen() != before || study.run(*actual, history, pawnBlock, false, 2, nestedNodes, 16)
                                             != SimpleFutilityStatus::CertifiedRestricted) return 1;
        RecursiveZeroPrefixStudy nestedBaseline;
        const auto nestedResult = nestedBaseline.run(*actual, history, WHITE, 2, 1000000, 16,
                                                     nullptr, Move::none(), false, true);
        if ((nestedResult != ZeroPrefixStatus::MateWithinBound && nestedResult != ZeroPrefixStatus::Unknown)
            || std::find(nestedBaseline.root_excluded_interpositions().begin(),
                         nestedBaseline.root_excluded_interpositions().end(), pawnBlock)
                   == nestedBaseline.root_excluded_interpositions().end() || actual->sfen() != before) return 1;
        // 5手標本1行目の別の王手。玉の逃走を使って、合駒を除く基準の下限4手を証明する。
        if (actual->set("l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K5/PP2PSG2/2+b3S2/5Nr2 w B5Pr2gsnl3p 114"))
            return 1;
        history = {ExactHistoryPosition(*actual)};
        const Move fourCheck = USIEngine::to_move(*actual, "6c6d");
        if (!fourCheck.is_ok() || !actual->legal(fourCheck) || !actual->gives_check(fourCheck)) return 1;
        actual->do_move(fourCheck);
        history.emplace_back(*actual);
        before = actual->sfen();
        InterpositionBaseline fourBaseline;
        const auto fourStatus = fourBaseline.run(*actual, history, 4, 1000000, 16);
        FourPlyLowerBoundStudy fourLower;
        const auto fourLowerStatus = fourLower.run(*actual, history, 1000000, 16);
        if (fourStatus != InterpositionBaselineStatus::ExactOrdinary
            || fourLowerStatus != FourPlyLowerStatus::AtLeastFour || actual->sfen() != before) return 1;
        const auto fourBlock = USIEngine::to_move(*actual, "P*6e");
        const auto fourCandidate = study.run(*actual, history, fourBlock, false, 4, 1000000, 16, nullptr, true);
        if (fourCandidate != SimpleFutilityStatus::Unknown || !study.nested_interposition_seen()
            || !study.four_ply_lower_proven() || actual->sfen() != before) return 1;
        const auto fourNodes = study.nodes_searched();
        if (fourNodes < 2 || study.run(*actual, history, fourBlock, false, 4, fourNodes - 1, 16, nullptr, true)
                                 != SimpleFutilityStatus::Limit || actual->sfen() != before) return 1;
        // 別の5手標本では基準4手・後続合駒ありでも、桂合を返した局面が4手以内に詰む。
        if (actual->set("+R4g2l/6s2/p1+P1pp3/2RP2k2/PN1SP3p/B4SnpP/3+p+pP1PK/9/L+p3L1NL w 2GSN2Pbgp 158"))
            return 1;
        history = {ExactHistoryPosition(*actual)};
        const Move bishopCheck = USIEngine::to_move(*actual, "B*3i");
        if (!bishopCheck.is_ok() || !actual->legal(bishopCheck) || !actual->gives_check(bishopCheck)) return 1;
        actual->do_move(bishopCheck);
        history.emplace_back(*actual);
        before = actual->sfen();
        const Move knightBlock = USIEngine::to_move(*actual, "N*2h");
        if (!knightBlock.is_ok()
            || study.run(*actual, history, knightBlock, true, 4, 1000000, 16)
                   != SimpleFutilityStatus::CertifiedRestricted
            || !study.nested_interposition_seen() || !study.four_ply_lower_proven() || actual->sfen() != before)
            return 1;
        const auto knightNodes = study.nodes_searched();
        if (knightNodes < 2 || study.run(*actual, history, knightBlock, true, 4, knightNodes - 1, 16)
                                   != SimpleFutilityStatus::Limit || actual->sfen() != before
            || study.run(*actual, history, knightBlock, true, 4, knightNodes, 16)
                   != SimpleFutilityStatus::CertifiedRestricted) return 1;
        RecursiveZeroPrefixStudy fourPrefix;
        const auto fourPrefixStatus = fourPrefix.run(*actual, history, WHITE, 4, 1000000, 16,
                                                    nullptr, Move::none(), false, true);
        if ((fourPrefixStatus != ZeroPrefixStatus::MateWithinBound && fourPrefixStatus != ZeroPrefixStatus::Unknown)
            || std::find(fourPrefix.root_excluded_interpositions().begin(),
                         fourPrefix.root_excluded_interpositions().end(), knightBlock)
                   == fourPrefix.root_excluded_interpositions().end() || !fourPrefix.baseline_reuses()
            || actual->sfen() != before) return 1;
        RecursiveZeroPrefixStudy uncachedFour;
        if (uncachedFour.run(*actual, history, WHITE, 4, 1000000, 16,
                             nullptr, Move::none(), false, true, false, false) != fourPrefixStatus
            || uncachedFour.root_excluded_interpositions() != fourPrefix.root_excluded_interpositions()
            || uncachedFour.nodes_searched() <= fourPrefix.nodes_searched() || actual->sfen() != before) return 1;
        // 7手標本19行目。王手駒の捕獲と後続の玉の逃走で、基準の下限6手を証明する。
        if (actual->set("l3k4/2r1ppS2/3pL1+P1n/p3PP1s1/1pP4p1/4R4/PP1PK1N2/1B7/LN7 b B4G2SNL4Pp 149"))
            return 1;
        history = {ExactHistoryPosition(*actual)};
        const Move sixCheck = USIEngine::to_move(*actual, "B*7c");
        if (!sixCheck.is_ok() || !actual->legal(sixCheck) || !actual->gives_check(sixCheck)) return 1;
        actual->do_move(sixCheck);
        history.emplace_back(*actual);
        before = actual->sfen();
        const Move sixWitness = USIEngine::to_move(*actual, "7b7c");
        MeaningfulLowerBoundStudy sixLower;
        if (!sixWitness.is_ok() || sixLower.run(*actual, history, 4, 1000000, 16, nullptr, sixWitness)
                                        != MeaningfulLowerStatus::Proven
            || sixLower.witness() != sixWitness || actual->sfen() != before) return 1;
        const auto sixNodes = sixLower.nodes_searched();
        if (sixNodes < 2 || sixLower.run(*actual, history, 4, sixNodes - 1, 16, nullptr, sixWitness)
                                != MeaningfulLowerStatus::Limit
            || actual->sfen() != before || sixLower.run(*actual, history, 4, sixNodes, 16, nullptr, sixWitness)
                                               != MeaningfulLowerStatus::Proven
            || sixLower.run(*actual, history, 3, 1000000, 16) != MeaningfulLowerStatus::Invalid) return 1;
        InterpositionBaseline sixBaseline;
        if (sixBaseline.run(*actual, history, 6, 1000000, 16) != InterpositionBaselineStatus::ExactOrdinary
            || !sixBaseline.nested_interposition_seen()) return 1;
        const auto sixBlock = USIEngine::to_move(*actual, "7b6b");
        const auto sixCandidate = study.run(*actual, history, sixBlock, false, 6, 1000000, 16, nullptr, true);
        if (sixCandidate != SimpleFutilityStatus::Unknown || !study.six_ply_lower_proven()
            || actual->sfen() != before) return 1;
        // 7手標本21行目では基準6手に対して返却後も詰みを証明できる。
        if (actual->set("lr1k4l/6g2/2S1nsP2/p2gp2SP/1Nps5/PP6K/1G2+pPpg1/6+r1L/LN7 w BN6Pb2p 156"))
            return 1;
        history = {ExactHistoryPosition(*actual)};
        const Move sixProvenCheck = USIEngine::to_move(*actual, "3h1h");
        if (!sixProvenCheck.is_ok() || !actual->legal(sixProvenCheck) || !actual->gives_check(sixProvenCheck)) return 1;
        actual->do_move(sixProvenCheck);
        history.emplace_back(*actual);
        before = actual->sfen();
        const Move sixProvenBlock = USIEngine::to_move(*actual, "B*1g");
        if (!sixProvenBlock.is_ok()
            || study.run(*actual, history, sixProvenBlock, false, 6, 1000000, 16)
                   != SimpleFutilityStatus::CertifiedRestricted
            || !study.nested_interposition_seen() || !study.six_ply_lower_proven() || actual->sfen() != before)
            return 1;
        const auto sixCandidateNodes = study.nodes_searched();
        if (sixCandidateNodes < 2
            || study.run(*actual, history, sixProvenBlock, false, 6, sixCandidateNodes - 1, 16)
                   != SimpleFutilityStatus::Limit
            || actual->sfen() != before || study.run(*actual, history, sixProvenBlock, false, 6,
                                                     sixCandidateNodes, 16) != SimpleFutilityStatus::CertifiedRestricted)
            return 1;
        RecursiveZeroPrefixStudy sixPrefix;
        const auto sixPrefixStatus = sixPrefix.run(*actual, history, WHITE, 6, 1000000, 16,
                                                   nullptr, Move::none(), false, true);
        if ((sixPrefixStatus != ZeroPrefixStatus::MateWithinBound && sixPrefixStatus != ZeroPrefixStatus::Unknown)
            || std::find(sixPrefix.root_excluded_interpositions().begin(), sixPrefix.root_excluded_interpositions().end(),
                         sixProvenBlock) == sixPrefix.root_excluded_interpositions().end()
            || actual->sfen() != before) return 1;
        // 9手標本5行目。合駒以外の応手について基準の上限・下限8手を検証する。
        if (actual->set("ln4k1l/6s2/p2p1+Bpp1/4p4/2r2nP1p/1P4R2/P1PPG4/3G5/L1K2G1NL b BG3SN2P5p 97"))
            return 1;
        history = {ExactHistoryPosition(*actual)};
        const Move eightCheck = USIEngine::to_move(*actual, "4c5c");
        if (!eightCheck.is_ok() || !actual->legal(eightCheck) || !actual->gives_check(eightCheck)) return 1;
        actual->do_move(eightCheck);
        history.emplace_back(*actual);
        before = actual->sfen();
        const Move eightWitness = USIEngine::to_move(*actual, "3a2a");
        MeaningfulLowerBoundStudy eightLower;
        if (!eightWitness.is_ok() || eightLower.run(*actual, history, 6, 1000000, 16)
                                         != MeaningfulLowerStatus::Proven
            || eightLower.witness() != eightWitness || actual->sfen() != before) return 1;
        const auto eightLowerNodes = eightLower.nodes_searched();
        InterpositionBaseline eightBaseline;
        if (eightBaseline.run(*actual, history, 8, 1000000, 16) != InterpositionBaselineStatus::ExactOrdinary
            || !eightBaseline.nested_interposition_seen() || actual->sfen() != before) return 1;
        const auto eightBaselineNodes = eightBaseline.nodes_searched();
        const Move eightBlock = USIEngine::to_move(*actual, "P*4b");
        if (!eightBlock.is_ok()
            || study.run(*actual, history, eightBlock, false, 8, eightBaselineNodes + eightLowerNodes + 1, 16,
                         nullptr, true) != SimpleFutilityStatus::Limit
            || study.recursive_lower_baseline() != 8 || actual->sfen() != before) return 1;
        // 同じ標本の角打ちによる王手では、基準8手と歩合返却後をともに証明できる。
        actual->undo_move(eightCheck);
        history.pop_back();
        const Move eightDropCheck = USIEngine::to_move(*actual, "B*5c");
        if (!eightDropCheck.is_ok() || !actual->legal(eightDropCheck) || !actual->gives_check(eightDropCheck)) return 1;
        actual->do_move(eightDropCheck);
        history.emplace_back(*actual);
        before = actual->sfen();
        const Move eightProvenBlock = USIEngine::to_move(*actual, "P*4b");
        if (!eightProvenBlock.is_ok()
            || study.run(*actual, history, eightProvenBlock, true, 8, 200000, 16)
                   != SimpleFutilityStatus::CertifiedRestricted
            || !study.nested_interposition_seen() || study.recursive_lower_baseline() != 8
            || actual->sfen() != before) return 1;
        const auto eightCandidateNodes = study.nodes_searched();
        if (eightCandidateNodes < 2
            || study.run(*actual, history, eightProvenBlock, true, 8, eightCandidateNodes - 1, 16)
                   != SimpleFutilityStatus::Limit || actual->sfen() != before
            || study.run(*actual, history, eightProvenBlock, true, 8, eightCandidateNodes, 16)
                   != SimpleFutilityStatus::CertifiedRestricted) return 1;
        RecursiveZeroPrefixStudy eightPrefix;
        const auto eightPrefixStatus = eightPrefix.run(*actual, history, BLACK, 8, 2000000, 16,
                                                      nullptr, Move::none(), false, true);
        if ((eightPrefixStatus != ZeroPrefixStatus::MateWithinBound && eightPrefixStatus != ZeroPrefixStatus::Unknown)
            || std::find(eightPrefix.root_excluded_interpositions().begin(), eightPrefix.root_excluded_interpositions().end(),
                         eightProvenBlock) == eightPrefix.root_excluded_interpositions().end()
            || actual->sfen() != before) return 1;
        RecursiveZeroPrefixStudy uncachedEight;
        if (uncachedEight.run(*actual, history, BLACK, 8, 4000000, 16,
                              nullptr, Move::none(), false, true, false, false) != eightPrefixStatus
            || uncachedEight.root_excluded_interpositions() != eightPrefix.root_excluded_interpositions()
            || uncachedEight.nodes_searched() < eightPrefix.nodes_searched() || actual->sfen() != before) return 1;
        // 別の5手標本では、2手の基準証明に後続の合駒がなく、飛合も同じ基準内に詰む。
        if (actual->set("3g4l/2s4+R1/2spp1G2/p1n+blk3/3N1pp1p/2l6/PP1PPP3/LpSK5/3G1G1N1 b SN4Prb2p 119")) return 1;
        history = {ExactHistoryPosition(*actual)};
        const auto secondCheck = USIEngine::to_move(*actual, "2b2d");
        if (!secondCheck.is_ok() || !actual->legal(secondCheck) || !actual->gives_check(secondCheck)) return 1;
        actual->do_move(secondCheck);
        history.emplace_back(*actual);
        before = actual->sfen();
        const auto rookBlock = USIEngine::to_move(*actual, "R*3d");
        if (study.run(*actual, history, rookBlock, false, 2, 100000, 16) != SimpleFutilityStatus::CertifiedRestricted
            || study.nested_interposition_seen() || actual->sfen() != before) return 1;
        // 基準2手の限定証明を、手数上限付き探索の合駒判定にも使う。
        RecursiveZeroPrefixStudy boundedPrefix;
        const auto boundedResult = boundedPrefix.run(*actual, history, BLACK, 2, 1000000, 16,
                                                     nullptr, Move::none(), false, true);
        if ((boundedResult != ZeroPrefixStatus::MateWithinBound && boundedResult != ZeroPrefixStatus::Unknown)
            || !boundedPrefix.excluded_bounded_interpositions()
            || std::find(boundedPrefix.root_excluded_interpositions().begin(),
                         boundedPrefix.root_excluded_interpositions().end(), rookBlock)
                   == boundedPrefix.root_excluded_interpositions().end() || actual->sfen() != before) return 1;
        const auto boundedNodes = boundedPrefix.nodes_searched();
        if (boundedNodes < 2
            || boundedPrefix.run(*actual, history, BLACK, 2, boundedNodes - 1, 16,
                                 nullptr, Move::none(), false, true) != ZeroPrefixStatus::Limit
            || actual->sfen() != before
            || boundedPrefix.run(*actual, history, BLACK, 2, boundedNodes, 16,
                                 nullptr, Move::none(), false, true) != boundedResult) return 1;
        const auto fullNodes = study.nodes_searched();
        if (fullNodes < 2 || study.run(*actual, history, rookBlock, false, 2, fullNodes - 1, 16) != SimpleFutilityStatus::Limit
            || actual->sfen() != before || study.run(*actual, history, rookBlock, false, 2, fullNodes, 16) != SimpleFutilityStatus::CertifiedRestricted)
            return 1;
        // 基準2手より先が必要な角合を、無駄合と決めつけない。
        if (actual->set("l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88")) return 1;
        history = {ExactHistoryPosition(*actual)};
        const auto thirdCheck = USIEngine::to_move(*actual, "2i3i");
        if (!thirdCheck.is_ok() || !actual->legal(thirdCheck) || !actual->gives_check(thirdCheck)) return 1;
        actual->do_move(thirdCheck);
        history.emplace_back(*actual);
        before = actual->sfen();
        const auto bishopBlock = USIEngine::to_move(*actual, "B*4i");
        if (study.run(*actual, history, bishopBlock, false, 2, 100000, 16) != SimpleFutilityStatus::NotEstablished
            || actual->sfen() != before) return 1;
        const auto usefulResult = boundedPrefix.run(*actual, history, WHITE, 2, 1000000, 16,
                                                    nullptr, Move::none(), false, true);
        if ((usefulResult != ZeroPrefixStatus::MateWithinBound && usefulResult != ZeroPrefixStatus::Unknown)
            || std::find(boundedPrefix.root_excluded_interpositions().begin(),
                         boundedPrefix.root_excluded_interpositions().end(), bishopBlock)
                   != boundedPrefix.root_excluded_interpositions().end() || actual->sfen() != before) return 1;
    }
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
    {
        using namespace Mate::GpsDfpn;
        // 指定問題集の5手標本。玉の逃走後、すべての王手に別の玉の逃走がある。
        auto actual = std::make_unique<Position>();
        if (actual->set("l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K5/PP2PSG2/2+b3S2/5Nr2 w B5Pr2gsnl3p 114"))
            return 1;
        std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*actual)};
        const auto check = USIEngine::to_move(*actual, "P*6e");
        if (!check.is_ok() || !actual->legal(check) || !actual->gives_check(check)) return 1;
        actual->do_move(check);
        history.emplace_back(*actual);
        const auto before = actual->sfen();
        FourPlyLowerBoundStudy lower;
        if (lower.run(*actual, history, 100000, 16) != FourPlyLowerStatus::AtLeastFour
            || USIEngine::move(lower.witness()) != "6f5e" || lower.checking_moves() == 0
            || actual->sfen() != before) return 1;
        const auto needed = lower.nodes_searched();
        if (needed < 2 || lower.run(*actual, history, needed - 1, 16) != FourPlyLowerStatus::Limit
            || actual->sfen() != before || lower.run(*actual, history, needed, 16) != FourPlyLowerStatus::AtLeastFour)
            return 1;
        auto invalid = history;
        invalid.back().checked = !invalid.back().checked;
        std::atomic<bool> stopped{true};
        if (lower.run(*actual, invalid, 100000, 16) != FourPlyLowerStatus::Unknown
            || lower.run(*actual, history, 100000, 16, &stopped) != FourPlyLowerStatus::Stopped
            || actual->sfen() != before) return 1;
        actual->undo_move(check);
        history.erase(history.begin() + 1, history.end());
        const auto rookCheck = USIEngine::to_move(*actual, "R*2f");
        if (!rookCheck.is_ok() || !actual->legal(rookCheck) || !actual->gives_check(rookCheck)) return 1;
        actual->do_move(rookCheck);
        history.emplace_back(*actual);
        const auto captureBefore = actual->sfen();
        const auto checkerCapture = USIEngine::to_move(*actual, "3g2f");
        if (!checkerCapture.is_ok() || !actual->legal(checkerCapture)
            || lower.run(*actual, history, 100000, 16, nullptr, checkerCapture) != FourPlyLowerStatus::AtLeastFour
            || lower.witness() != checkerCapture || lower.checking_moves() != 19 || actual->sfen() != captureBefore)
            return 1;
        actual->undo_move(rookCheck);
        // 別の標本では、王手に対する唯一の応手が玉ではなく王手駒の捕獲となる。
        if (actual->set("2b3nnl/5k3/3G1s1+R1/2p1p1p1p/4Lp3/1P1P4P/2P1GPS2/1+pb6/+l4K1NL b 2G2S2Prn5p 119"))
            return 1;
        history = {ExactHistoryPosition(*actual)};
        const auto goldCheck = USIEngine::to_move(*actual, "G*4a");
        if (!goldCheck.is_ok() || !actual->legal(goldCheck) || !actual->gives_check(goldCheck)) return 1;
        actual->do_move(goldCheck);
        history.emplace_back(*actual);
        const auto goldBefore = actual->sfen();
        const auto kingCapture = USIEngine::to_move(*actual, "4b4a");
        if (!kingCapture.is_ok() || lower.run(*actual, history, 100000, 16, nullptr, kingCapture)
                                       != FourPlyLowerStatus::AtLeastFour
            || lower.witness() != kingCapture || lower.checking_moves() != 10 || actual->sfen() != goldBefore)
            return 1;
        actual->undo_move(goldCheck);
        if (actual->set("k8/2G6/1G7/9/9/9/9/9/R7K w p 1")) return 1;
        history = {ExactHistoryPosition(*actual)};
        if (lower.run(*actual, history, 100000, 16) != FourPlyLowerStatus::Unknown
            || lower.witness().is_ok()) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        auto actual = std::make_unique<Position>();
        KakinokiZeroTerminalStudy terminal;
        // 6種類の合駒をそれぞれ取って返しても通常の詰み。
        if (actual->set("2+N2l3/3Pn4/kSK6/9/2B2b3/p8/1g7/9/9 w 2r3g3s2n3l16p 20")) return 1;
        auto history = std::vector<ExactHistoryPosition>{ExactHistoryPosition(*actual)};
        auto before = actual->sfen();
        if (terminal.run(*actual, history, 10000, 16) != ZeroTerminalStatus::ReturnedPieceMate
            || actual->sfen() != before) return 1;
        const auto needed = terminal.nodes_searched();
        if (needed < 2 || terminal.run(*actual, history, needed - 1, 16) != ZeroTerminalStatus::Limit
            || actual->sfen() != before || terminal.run(*actual, history, needed, 16) != ZeroTerminalStatus::ReturnedPieceMate)
            return 1;
        std::atomic<bool> stopped{true};
        if (terminal.run(*actual, history, 10000, 16, &stopped) != ZeroTerminalStatus::Stopped
            || terminal.nodes_searched() != 0 || actual->sfen() != before) return 1;
        auto invalid = history;
        invalid.back().checked = !invalid.back().checked;
        if (terminal.run(*actual, invalid, 10000, 16) != ZeroTerminalStatus::Unknown) return 1;
        // 合駒を取れば通常は詰むが、駒を返すと再び合駒できる。確定しない。
        if (actual->set("k8/2G6/1G7/9/9/9/9/9/R7K w p 1")) return 1;
        history = {ExactHistoryPosition(*actual)};
        before = actual->sfen();
        HistoryImmediateCaptureStudy immediate;
        if (immediate.run(*actual, history, 16, 10000) != ImmediateCaptureStatus::AllCapturedMate
            || terminal.run(*actual, history, 10000, 16) != ZeroTerminalStatus::Unknown
            || actual->sfen() != before) return 1;
        const Move repeatedBlock = USIEngine::to_move(*actual, "P*9h");
        InterpositionContinuation recursiveContinuation;
        if (!repeatedBlock.is_ok()
            || recursiveContinuation.run(*actual, history, repeatedBlock, false, 0, 10000, 16, nullptr, true)
                   != InterpositionContinuationStatus::NoVirtualProofWithinBound
            || recursiveContinuation.run(*actual, history, repeatedBlock, false, 0, 10000, 16,
                                         nullptr, true, false, true)
                   != InterpositionContinuationStatus::RecursiveTerminalMate
            || actual->sfen() != before) return 1;
        const auto recursiveContinuationNodes = recursiveContinuation.nodes_searched();
        if (recursiveContinuationNodes < 2
            || recursiveContinuation.run(*actual, history, repeatedBlock, false, 0,
                                         recursiveContinuationNodes - 1, 16, nullptr, true, false, true)
                   != InterpositionContinuationStatus::Limit || actual->sfen() != before) return 1;
        // 再帰を指定すると、返した歩による後続の合駒も含めて全応手を調べる。
        if (terminal.run(*actual, history, 10000, 16, nullptr, true) != ZeroTerminalStatus::RecursiveReturnedPieceMate
            || actual->sfen() != before) return 1;
        const auto recursiveNodes = terminal.nodes_searched();
        if (recursiveNodes < 2
            || terminal.run(*actual, history, recursiveNodes - 1, 16, nullptr, true) != ZeroTerminalStatus::Limit
            || actual->sfen() != before
            || terminal.run(*actual, history, recursiveNodes, 16, nullptr, true)
                   != ZeroTerminalStatus::RecursiveReturnedPieceMate) return 1;
        // 指定問題集の3手標本320行目。初手後の飛合を取って返すと銀合が残る。
        if (actual->set("l3p1Bnl/8k/p4R1p1/1p+B2Lp1p/2p1P1P2/3P3sP/PP3PN2/3S1GK2/3G4L b 2G2NPr2s3p 135"))
            return 1;
        history = {ExactHistoryPosition(*actual)};
        const Move sourceCheck = USIEngine::to_move(*actual, "4c4b+");
        if (!sourceCheck.is_ok() || !actual->legal(sourceCheck) || !actual->gives_check(sourceCheck)) return 1;
        // 合駒を含む通常の手順と区別しつつ、初手から試験的な0手終端まで証明する。
        const auto sourceBefore = actual->sfen();
        // 試験上の1手証明と通常の詰み手順では、必要な手数が異なる。
        const auto combinedShort = run_recursive_root_with_ordinary_witness(
            false, sourceBefore, {}, *actual, 1, 3, 100000, 16, nullptr, true, sourceCheck);
        if (combinedShort.proof.status != ZeroPrefixStatus::MateWithinBound
            || combinedShort.proof.first_move != sourceCheck
            || combinedShort.witness_history != ReplayHistoryStatus::Complete
            || combinedShort.witness.status != OrdinaryWitnessStatus::Unknown
            || !combinedShort.witness.moves.empty() || actual->sfen() != sourceBefore) return 1;
        const auto combinedFull = run_recursive_root_with_ordinary_witness(
            false, sourceBefore, {}, *actual, 1, 5, 100000, 16, nullptr, true, sourceCheck);
        if (combinedFull.proof.status != ZeroPrefixStatus::MateWithinBound
            || combinedFull.proof.first_move != sourceCheck
            || combinedFull.witness.status != OrdinaryWitnessStatus::Complete
            || combinedFull.witness.moves.size() != 5 || combinedFull.witness.moves.front() != sourceCheck
            || actual->sfen() != sourceBefore) return 1;
        const auto excludedWitness = run_recursive_root_with_ordinary_witness(
            false, sourceBefore, {}, *actual, 3, 5, 100000, 16, nullptr, true, sourceCheck, nullptr, nullptr, true);
        if (excludedWitness.proof.status != ZeroPrefixStatus::MateWithinBound
            || excludedWitness.proof.first_move != sourceCheck
            || excludedWitness.proof.excluded_interpositions != 4
            || excludedWitness.witness.status != OrdinaryWitnessStatus::Complete
            || excludedWitness.witness.moves != combinedFull.witness.moves || actual->sfen() != sourceBefore) return 1;
        const auto excludedTotal = excludedWitness.proof.nodes + excludedWitness.witness.nodes;
        if (excludedWitness.proof.nodes == 0 || excludedTotal <= excludedWitness.proof.nodes) return 1;
        const auto excludedExact = run_recursive_root_with_ordinary_witness(
            false, sourceBefore, {}, *actual, 3, 5, excludedTotal, 16, nullptr, true,
            sourceCheck, nullptr, nullptr, true);
        const auto excludedShort = run_recursive_root_with_ordinary_witness(
            false, sourceBefore, {}, *actual, 3, 5, excludedTotal - 1, 16, nullptr, true,
            sourceCheck, nullptr, nullptr, true);
        if (excludedExact.witness.status != OrdinaryWitnessStatus::Complete
            || excludedExact.witness.moves != excludedWitness.witness.moves
            || excludedShort.witness.status != OrdinaryWitnessStatus::Limit || !excludedShort.witness.moves.empty()
            || excludedShort.proof.first_move != sourceCheck || actual->sfen() != sourceBefore) return 1;
        const auto combinedUnlimited = run_recursive_root_with_ordinary_witness(
            false, sourceBefore, {}, *actual, 1, 5, 0, 16, nullptr, true, sourceCheck);
        if (combinedUnlimited.witness.status != OrdinaryWitnessStatus::Complete
            || combinedUnlimited.witness.moves != combinedFull.witness.moves || actual->sfen() != sourceBefore)
            return 1;
        // 他の3手詰めがあっても、指定した5手の初手と取り違えない。
        const auto shortWitness = ordinary_first_move_witness(*actual, history, sourceCheck, 3, 100000, 16);
        if (shortWitness.status != OrdinaryWitnessStatus::Unknown || !shortWitness.moves.empty()
            || actual->sfen() != sourceBefore) return 1;
        // 制限しない探索は別の3手詰めを見つける。固定初手の探索ではその枝を調べない。
        HistoryBoundedProof unrestricted;
        const auto alternate = unrestricted.run(*actual, 3, 100000, 16, nullptr, &history, false, nullptr,
                                                 sourceCheck, nullptr, true);
        if (alternate.status != ProofLineStatus::Complete || alternate.moves.empty()
            || alternate.moves.front() == sourceCheck || unrestricted.nodes_searched() <= shortWitness.nodes
            || actual->sfen() != sourceBefore) return 1;
        const auto fullWitness = ordinary_first_move_witness(*actual, history, sourceCheck, 5, 100000, 16);
        if (fullWitness.status != OrdinaryWitnessStatus::Complete || fullWitness.moves.size() != 5
            || fullWitness.moves.front() != sourceCheck || actual->sfen() != sourceBefore) return 1;
        auto witnessPosition = std::make_unique<Position>();
        if (witnessPosition->set(sourceBefore)) return 1;
        for (const Move move : fullWitness.moves) {
            const MoveList<LEGAL_ALL> legal(*witnessPosition);
            if (std::find(legal.begin(), legal.end(), move) == legal.end()) return 1;
            witnessPosition->do_move(move);
        }
        if (!witnessPosition->checkers() || MoveList<LEGAL_ALL>(*witnessPosition).size()) return 1;
        if (!fullWitness.nodes || ordinary_first_move_witness(*actual, history, sourceCheck, 5,
                                                              fullWitness.nodes - 1, 16).status != OrdinaryWitnessStatus::Limit
            || actual->sfen() != sourceBefore) return 1;
        RecursiveZeroPrefixStudy prefix;
        if (prefix.run(*actual, history, BLACK, 1, 10000, 16, nullptr, sourceCheck)
                != ZeroPrefixStatus::MateWithinBound || !prefix.recursive_terminals()
            || prefix.proven_root_move() != sourceCheck || !actual->legal(prefix.proven_root_move())
            || actual->sfen() != sourceBefore) return 1;
        ZeroPrefixSample recursiveSample;
        if (prefix.run(*actual, history, BLACK, 1, 10000, 16, nullptr, sourceCheck, false
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                       , false, false, true
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                       , nullptr, &recursiveSample) != ZeroPrefixStatus::MateWithinBound
            || recursiveSample.moves != std::vector<Move>{sourceCheck}
            || recursiveSample.end != ZeroPrefixSampleEnd::RecursiveZero) return 1;
        const auto prefixNodes = prefix.nodes_searched();
        if (prefixNodes < 2 || prefix.run(*actual, history, BLACK, 1, prefixNodes - 1, 16, nullptr, sourceCheck)
                                  != ZeroPrefixStatus::Limit
            || actual->sfen() != sourceBefore
            || prefix.proven_root_move().is_ok()
            || prefix.run(*actual, history, BLACK, 0, 10000, 16, nullptr, sourceCheck) != ZeroPrefixStatus::Unknown
            || prefix.proven_root_move().is_ok())
            return 1;
        if (prefix.run(*actual, history, BLACK, 3, 100000, 16, nullptr, sourceCheck)
                != ZeroPrefixStatus::MateWithinBound || !prefix.recursive_terminals()
            || actual->sfen() != sourceBefore) return 1;
        if (prefix.run(*actual, history, BLACK, 3, 100000, 16, nullptr, sourceCheck, true)
                != ZeroPrefixStatus::MateWithinBound || prefix.excluded_interpositions() != 4
            || prefix.proven_root_move() != sourceCheck
            || actual->sfen() != sourceBefore) return 1;
        const auto excludedNodes = prefix.nodes_searched();
        if (excludedNodes < 2
            || prefix.run(*actual, history, BLACK, 3, excludedNodes - 1, 16, nullptr, sourceCheck, true)
                   != ZeroPrefixStatus::Limit || actual->sfen() != sourceBefore) return 1;
        if (prefix.run(*actual, history, BLACK, 1, 10000, 16, &stopped, sourceCheck) != ZeroPrefixStatus::Stopped
            || prefix.nodes_searched() != 0 || prefix.proven_root_move().is_ok()
            || prefix.run(*actual, history, BLACK, -1, 10000, 16, nullptr, sourceCheck) != ZeroPrefixStatus::Invalid
            || actual->sfen() != sourceBefore) return 1;
        actual->do_move(sourceCheck);
        history.emplace_back(*actual);
        before = actual->sfen();
        ZeroPrefixSample excludedSample;
        if (prefix.run(*actual, history, BLACK, 2, 100000, 16, nullptr, Move::none(), true
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                       , false, false, true
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                       , nullptr, &excludedSample) != ZeroPrefixStatus::MateWithinBound
            || !excludedSample.moves.empty() || excludedSample.end != ZeroPrefixSampleEnd::ExcludedDefenses) return 1;
        if (terminal.run(*actual, history, 10000, 16) != ZeroTerminalStatus::Unknown
            || terminal.run(*actual, history, 10000, 16, nullptr, true) != ZeroTerminalStatus::RecursiveReturnedPieceMate
            || prefix.run(*actual, history, BLACK, 0, 10000, 16) != ZeroPrefixStatus::MateWithinBound
            || prefix.proven_root_move().is_ok()
            || actual->sfen() != before) return 1;
        actual->undo_move(sourceCheck);
        // 別の3手標本では合駒を王手駒で取ると玉がその駒を取れる。再帰でも確定しない。
        if (actual->set("lk6l/3p1+R3/+S1pGpp1p1/8p/pNS2g1N1/1p1R4P/2PP1Ss2/4GP3/L1+p1K3L b 2NP2bg4p 115"))
            return 1;
        history = {ExactHistoryPosition(*actual)};
        const Move unsafeCheck = USIEngine::to_move(*actual, "4b3a");
        if (!unsafeCheck.is_ok() || !actual->legal(unsafeCheck) || !actual->gives_check(unsafeCheck)) return 1;
        actual->do_move(unsafeCheck);
        history.emplace_back(*actual);
        before = actual->sfen();
        const Move bishopBlock = USIEngine::to_move(*actual, "B*7a");
        InterpositionContinuation unsafeContinuation;
        if (!bishopBlock.is_ok()
            || unsafeContinuation.run(*actual, history, bishopBlock, false, 0, 10000, 16, nullptr, true, true)
                   != InterpositionContinuationStatus::Unknown
            || terminal.run(*actual, history, 10000, 16, nullptr, true) != ZeroTerminalStatus::Unknown
            || actual->sfen() != before) return 1;
        actual->undo_move(unsafeCheck);
        // 合駒3手と玉の逃走が共存する実問題。合駒だけを省き、逃走後も詰みを調べる。
        if (actual->set("l1+B2k1nl/4s1g2/p3G4/4p1p1p/PP1p1N1n1/2P1P1PSP/1G1P1P1s1/3+p5/LN1b3KL w 2RGS2P2p 116"))
            return 1;
        history = {ExactHistoryPosition(*actual)};
        const auto mixedBefore = actual->sfen();
        const Move mixedCheck = USIEngine::to_move(*actual, "6i4g+");
        if (!mixedCheck.is_ok() || !actual->legal(mixedCheck) || !actual->gives_check(mixedCheck)) return 1;
        if (prefix.run(*actual, history, WHITE, 1, 200000, 16, nullptr, mixedCheck, true)
                != ZeroPrefixStatus::Unknown
            || prefix.run(*actual, history, WHITE, 3, 200000, 16, nullptr, mixedCheck)
                != ZeroPrefixStatus::MateWithinBound || prefix.excluded_interpositions() != 0
            || prefix.run(*actual, history, WHITE, 3, 200000, 16, nullptr, mixedCheck, true)
                != ZeroPrefixStatus::MateWithinBound || prefix.excluded_interpositions() != 3
            || actual->sfen() != mixedBefore) return 1;
        // 玉の逃走があれば0手終端にはできない。
        if (actual->set("2+N2l3/3Pn4/k1K6/9/2B2b3/p8/1g7/9/9 w 2r3g3s2n3l16p 20")) return 1;
        history = {ExactHistoryPosition(*actual)};
        if (terminal.run(*actual, history, 10000, 16) != ZeroTerminalStatus::NonInterpositionDefense) return 1;
        // 通常の合法応手がない詰みは区別して返す。
        if (actual->set("2+N2l3/3Pn4/kSK6/1B7/5b3/p8/1g7/9/9 w P2r3g3s2n3l15p 22")) return 1;
        history = {ExactHistoryPosition(*actual)};
        if (terminal.run(*actual, history, 10000, 16) != ZeroTerminalStatus::OrdinaryMate) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        // 取った歩を返すと再び合駒できる。王手飛車が順に取り、返す経路を再帰的に調べる。
        auto actual = std::make_unique<Position>();
        auto hypothetical = std::make_unique<Position>();
        if (actual->set("k8/2G6/1G7/9/9/9/9/R8/8K w P 3")) return 1;
        const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*actual)};
        const auto sfen = virtual_return_sfen(*actual, BLACK, PAWN);
        if (!sfen || hypothetical->set(*sfen)) return 1;
        const auto actualSfen = actual->sfen();
        RecursiveZeroStudy study;
        if (study.run(*actual, *hypothetical, history, BLACK, PAWN, 10000, 16, 64) != RecursiveZeroStatus::Mate
            || actual->sfen() != actualSfen || hypothetical->sfen() != *sfen) return 1;
        PairedVirtualHistory shared;
        auto wrongPly = std::make_unique<Position>();
        const auto wrongPlySfen = sfen->substr(0, sfen->rfind(' ') + 1) + "5";
        if (wrongPly->set(wrongPlySfen)) return 1;
        if (shared.start(*actual, history, *hypothetical, BLACK, PAWN, 16, 64) != PairedHistoryStatus::Ready
            || shared.current(*actual, *wrongPly, BLACK, false)
            || study.run_on_path(*actual, *wrongPly, shared, BLACK, false, 10000) != RecursiveZeroStatus::Invalid
            || study.run_on_path(*actual, *hypothetical, shared, BLACK, false, 10000) != RecursiveZeroStatus::Mate
            || !shared.current(*actual, *hypothetical, BLACK, false)
            || study.run_on_path(*actual, *hypothetical, shared, BLACK, true, 10000) != RecursiveZeroStatus::Invalid
            || study.run_on_path(*actual, *hypothetical, shared, WHITE, false, 10000) != RecursiveZeroStatus::Invalid
            || actual->sfen() != actualSfen || hypothetical->sfen() != *sfen) return 1;
        if (study.run(*actual, *hypothetical, history, BLACK, PAWN, 10000, 16, 64) != RecursiveZeroStatus::Mate)
            return 1;
        // 仮想探索の手数境界から、その時点までの履歴を借りて再帰終端を調べる。
        PairedVirtualProof virtualProof;
        if (virtualProof.run(*actual, *hypothetical, history, BLACK, PAWN, 0, 10000, 16, nullptr, true)
                != PairedProofStatus::RefutedWithinDepth
            || virtualProof.run(*actual, *hypothetical, history, BLACK, PAWN, 0, 10000, 16, nullptr, true, true)
                   != PairedProofStatus::Mate || !virtualProof.recursive_terminals()
            || actual->sfen() != actualSfen || hypothetical->sfen() != *sfen) return 1;
        const auto virtualNodes = virtualProof.nodes_searched();
        if (virtualNodes < 2
            || virtualProof.run(*actual, *hypothetical, history, BLACK, PAWN, 0, virtualNodes - 1, 16,
                                nullptr, true, true) != PairedProofStatus::Limit
            || actual->sfen() != actualSfen || hypothetical->sfen() != *sfen) return 1;
        const auto needed = study.nodes_searched();
        if (needed < 2 || study.run(*actual, *hypothetical, history, BLACK, PAWN, needed - 1, 16, 64)
                              != RecursiveZeroStatus::Limit
            || actual->sfen() != actualSfen || hypothetical->sfen() != *sfen
            || study.run(*actual, *hypothetical, history, BLACK, PAWN, 10000, 16, 1) != RecursiveZeroStatus::Limit)
            return 1;
        std::atomic<bool> stopped{true};
        if (study.run(*actual, *hypothetical, history, BLACK, PAWN, 10000, 16, 64, &stopped)
                != RecursiveZeroStatus::Stopped || actual->sfen() != actualSfen || hypothetical->sfen() != *sfen)
            return 1;
        // 王が逃げられる局面は合駒だけの終端として認めない。
        if (actual->set("k8/9/1G7/9/9/9/9/R8/8K w P 3")) return 1;
        const std::vector<ExactHistoryPosition> escapeHistory{ExactHistoryPosition(*actual)};
        const auto escapeSfen = virtual_return_sfen(*actual, BLACK, PAWN);
        if (!escapeSfen || hypothetical->set(*escapeSfen)
            || study.run(*actual, *hypothetical, escapeHistory, BLACK, PAWN, 10000, 16, 64)
                   != RecursiveZeroStatus::Unknown) return 1;
        // 同種の歩を実側も持つ場合は、最初の合駒・捕獲を両側で追ってから返す。
        if (actual->set("k8/2G6/1G7/9/9/9/9/R8/8K w Pp 3")) return 1;
        const std::vector<ExactHistoryPosition> mappedHistory{ExactHistoryPosition(*actual)};
        const auto mappedSfen = virtual_return_sfen(*actual, BLACK, PAWN);
        if (!mappedSfen || hypothetical->set(*mappedSfen)
            || study.run(*actual, *hypothetical, mappedHistory, BLACK, PAWN, 10000, 16, 64)
                   != RecursiveZeroStatus::Mate || hypothetical->sfen() != *mappedSfen) return 1;
        // 1手進んだ仮想局面の終端でも、開始局面からの履歴を引き継ぐ。
        if (actual->set("k8/1L7/1G7/3L5/9/9/9/1R7/8K b P 1")) return 1;
        const std::vector<ExactHistoryPosition> prefixHistory{ExactHistoryPosition(*actual)};
        const auto prefixSfen = virtual_return_sfen(*actual, BLACK, PAWN);
        if (!prefixSfen || hypothetical->set(*prefixSfen)
            || virtualProof.run(*actual, *hypothetical, prefixHistory, BLACK, PAWN, 1, 10000, 16,
                                nullptr, true) != PairedProofStatus::RefutedWithinDepth
            || virtualProof.run(*actual, *hypothetical, prefixHistory, BLACK, PAWN, 1, 10000, 16,
                                nullptr, true, true) != PairedProofStatus::Mate
            || !virtualProof.recursive_terminals() || hypothetical->sfen() != *prefixSfen) return 1;
        // 玉の逃走と攻方の王手を2手進めた後に、歩合の再帰終端が必要な仮想局面。
        if (actual->set("1k7/1L7/1G1N5/3L5/9/9/9/1R7/8K w P 1")) return 1;
        const auto twoBefore = actual->sfen();
        const std::vector<ExactHistoryPosition> twoHistory{ExactHistoryPosition(*actual)};
        const auto twoSfen = virtual_return_sfen(*actual, BLACK, PAWN);
        if (!twoSfen || hypothetical->set(*twoSfen)
            || virtualProof.run(*actual, *hypothetical, twoHistory, BLACK, PAWN, 2, 100000, 16,
                                nullptr, true) != PairedProofStatus::RefutedWithinDepth
            || virtualProof.run(*actual, *hypothetical, twoHistory, BLACK, PAWN, 2, 100000, 16,
                                nullptr, true, true) != PairedProofStatus::Mate
            || !virtualProof.recursive_terminals() || actual->sfen() != twoBefore
            || hypothetical->sfen() != *twoSfen) return 1;
        const auto twoNodes = virtualProof.nodes_searched();
        if (twoNodes < 2 || virtualProof.run(*actual, *hypothetical, twoHistory, BLACK, PAWN, 2, twoNodes - 1, 16,
                                             nullptr, true, true) != PairedProofStatus::Limit
            || actual->sfen() != twoBefore || hypothetical->sfen() != *twoSfen
            || virtualProof.run(*actual, *hypothetical, twoHistory, BLACK, PAWN, 2, twoNodes, 16,
                                nullptr, true, true) != PairedProofStatus::Mate) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        // 仮想側だけの合駒の捕獲・返却後にも、分岐前の実履歴を保持したまま検証する。
        auto actual = std::make_unique<Position>();
        auto hypothetical = std::make_unique<Position>();
        auto returned = std::make_unique<Position>();
        if (actual->set("k8/2G6/1G7/9/9/9/9/9/R7K w P 1")) return 1;
        const auto actualSfen = actual->sfen();
        const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*actual)};
        const auto virtualSfen = virtual_return_sfen(*actual, BLACK, PAWN);
        if (!virtualSfen || hypothetical->set(*virtualSfen)) return 1;
        PairedVirtualHistory path;
        if (path.start(*actual, history, *hypothetical, BLACK, PAWN, 16, 64) != PairedHistoryStatus::Ready) return 1;
        const auto block = USIEngine::to_move(*hypothetical, "P*9h");
        if (!block.is_ok() || !path.can_detach_defense(*actual, *hypothetical, block)) return 1;
        hypothetical->do_move(block);
        if (path.enter_detached(*hypothetical) != HistoryStatus::Ready) return 1;
        const auto capture = USIEngine::to_move(*hypothetical, "9i9h");
        if (!capture.is_ok() || !hypothetical->legal(capture)) return 1;
        hypothetical->do_move(capture);
        if (path.enter_detached(*hypothetical) != HistoryStatus::Ready) return 1;
        const auto returnedSfen = virtual_return_sfen(*hypothetical, BLACK, PAWN);
        if (!returnedSfen || returned->set(*returnedSfen)
            || path.enter_detached_transfer(*actual, *hypothetical, *returned, PAWN) != HistoryStatus::Ready) return 1;
        RecursiveZeroStudy borrowed;
        const auto realSize = path.actual_size(), virtualSize = path.virtual_size();
        if (borrowed.run_on_path(*actual, *returned, path, BLACK, true, 10000) != RecursiveZeroStatus::Mate
            || !path.current(*actual, *returned, BLACK, true) || path.actual_size() != realSize
            || path.virtual_size() != virtualSize || actual->sfen() != actualSfen || returned->sfen() != *returnedSfen
            || !path.leave_detached_transfer(*actual, *hypothetical, *returned)
            || !path.leave_detached(*hypothetical)) return 1;
        hypothetical->undo_move(capture);
        if (!path.leave_detached(*hypothetical)) return 1;
        hypothetical->undo_move(block);
        if (!path.current(*actual, *hypothetical, BLACK, false) || actual->sfen() != actualSfen
            || hypothetical->sfen() != *virtualSfen) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        // 全初手に対して、明らかに有効な玉方応手で3手以内の詰みを否定する。
        const std::string sfen = "7+Pl/3g2s2/3p1kp2/1pLrpb2p/PnP1spP2/1GNsP2nP/1P5p1/1G1K5/+lN2B3L w Grs4p 144";
        auto root = std::make_unique<Position>();
        if (root->set(sfen)) return 1;
        const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*root)};
        MeaningfulRootLowerStudy lower;
        if (lower.run(*root, history, 3, 100000, 16) != MeaningfulLowerStatus::Proven
            || lower.checks_examined() != 21 || root->sfen() != sfen) return 1;
        const auto needed = lower.nodes_searched();
        std::vector<MeaningfulRootResponse> responses;
        if (lower.run(*root, history, 3, needed, 16, nullptr, &responses) != MeaningfulLowerStatus::Proven
            || lower.nodes_searched() != needed || responses.size() != 21 || root->sfen() != sfen) return 1;
        for (const auto& response : responses) {
            const MoveList<LEGAL_ALL> attacks(*root);
            if (std::find(attacks.begin(), attacks.end(), response.attack) == attacks.end()
                || !root->gives_check(response.attack)) return 1;
            root->do_move(response.attack);
            auto childHistory = history;
            childHistory.emplace_back(*root);
            MeaningfulLowerBoundStudy child;
            const auto status = child.run(*root, childHistory, 2, 100000, 16, nullptr, response.defense);
            root->undo_move(response.attack);
            if (status != MeaningfulLowerStatus::Proven || child.witness() != response.defense) return 1;
        }
        if (lower.run(*root, history, 3, needed - 1, 16, nullptr, &responses) != MeaningfulLowerStatus::Limit
            || !responses.empty()) return 1;
        if (needed < 2 || lower.run(*root, history, 3, needed - 1, 16) != MeaningfulLowerStatus::Limit
            || lower.run(*root, history, 3, needed, 16) != MeaningfulLowerStatus::Proven
            || lower.run(*root, history, 2, 100000, 16) != MeaningfulLowerStatus::Invalid) return 1;
        auto wrongHistory = history;
        wrongHistory.back().checked = !wrongHistory.back().checked;
        if (lower.run(*root, wrongHistory, 3, 100000, 16) != MeaningfulLowerStatus::Unknown) return 1;
        std::atomic<bool> stopped{true};
        responses.push_back({Move::none(), Move::none()});
        if (lower.run(*root, history, 3, 100000, 16, &stopped, &responses) != MeaningfulLowerStatus::Stopped
            || !responses.empty()) return 1;
        if (lower.run(*root, history, 3, 100000, 16, &stopped) != MeaningfulLowerStatus::Stopped
            || lower.nodes_searched() || root->sfen() != sfen) return 1;
        RecursiveZeroPrefixStudy upper;
        if (upper.run(*root, history, WHITE, 5, 100000, 16) != ZeroPrefixStatus::MateWithinBound
            || !upper.proven_root_move().is_ok() || root->sfen() != sfen) return 1;
        RestrictedRootBoundStudy bounded;
        if (bounded.run(*root, history, 5, 100000, 16) != RestrictedRootBoundStatus::Established
            || bounded.lower_nodes() != needed || !bounded.upper_nodes() || !bounded.first_move().is_ok()
            || bounded.nodes_searched() != bounded.lower_nodes() + bounded.upper_nodes() || root->sfen() != sfen)
            return 1;
        const auto boundedNodes = bounded.nodes_searched();
        const auto boundedFirst = bounded.first_move();
        std::vector<MeaningfulRootResponse> certificateResponses;
        if (bounded.run(*root, history, 5, boundedNodes, 16, nullptr, nullptr, &certificateResponses)
                != RestrictedRootBoundStatus::Established || bounded.nodes_searched() != boundedNodes
            || bounded.first_move() != boundedFirst || certificateResponses.size() != 21) return 1;
        RestrictedRootCertificate certificate{5, boundedFirst, certificateResponses};
        RestrictedRootCertificateVerifier verifier;
        if (verifier.run(*root, history, certificate, 100000, 16) != RestrictedCertificateStatus::Verified
            || root->sfen() != sfen) return 1;
        const auto verifyNodes = verifier.nodes_searched();
        if (verifyNodes < 2 || verifier.run(*root, history, certificate, verifyNodes - 1, 16)
                                  != RestrictedCertificateStatus::Limit
            || verifier.run(*root, history, certificate, verifyNodes, 16) != RestrictedCertificateStatus::Verified
            || verifier.run(*root, wrongHistory, certificate, 100000, 16) != RestrictedCertificateStatus::Unknown
            || verifier.run(*root, history, certificate, 100000, 16, &stopped) != RestrictedCertificateStatus::Stopped)
            return 1;
        auto malformed = certificate;
        malformed.responses.pop_back();
        if (verifier.run(*root, history, malformed, 100000, 16) != RestrictedCertificateStatus::Invalid) return 1;
        malformed = certificate;
        malformed.responses.back().attack = malformed.responses.front().attack;
        if (verifier.run(*root, history, malformed, 100000, 16) != RestrictedCertificateStatus::Invalid) return 1;
        malformed = certificate;
        malformed.responses.front().defense = Move::none();
        if (verifier.run(*root, history, malformed, 100000, 16) != RestrictedCertificateStatus::Invalid
            || root->sfen() != sfen) return 1;
        ZeroPrefixSample sample;
        if (bounded.run(*root, history, 5, boundedNodes, 16, nullptr, &sample) != RestrictedRootBoundStatus::Established
            || bounded.nodes_searched() != boundedNodes || bounded.first_move() != boundedFirst
            || sample.moves.empty() || sample.moves.front() != boundedFirst || sample.moves.size() > 5
            || sample.end == ZeroPrefixSampleEnd::None || sample.end == ZeroPrefixSampleEnd::ExcludedDefenses) return 1;
        auto sampleRoot = std::make_unique<Position>();
        if (sampleRoot->set(sfen)) return 1;
        std::vector<ExactHistoryPosition> sampleHistory{ExactHistoryPosition(*sampleRoot)};
        for (const Move move : sample.moves) {
            const MoveList<LEGAL_ALL> legal(*sampleRoot);
            if (std::find(legal.begin(), legal.end(), move) == legal.end()
                || (sampleRoot->side_to_move() == WHITE && !sampleRoot->gives_check(move))) return 1;
            sampleRoot->do_move(move);
            sampleHistory.emplace_back(*sampleRoot);
        }
        if (sample.end == ZeroPrefixSampleEnd::OrdinaryMate) {
            if (!sampleRoot->checkers() || MoveList<LEGAL_ALL>(*sampleRoot).size()) return 1;
        } else {
            KakinokiZeroTerminalStudy terminal;
            if (sample.end != ZeroPrefixSampleEnd::RecursiveZero
                || terminal.run(*sampleRoot, sampleHistory, 100000, 16, nullptr, true)
                       != ZeroTerminalStatus::RecursiveReturnedPieceMate) return 1;
        }
        if (bounded.run(*root, history, 5, boundedNodes - 1, 16, nullptr, &sample) != RestrictedRootBoundStatus::Limit
            || !sample.moves.empty() || sample.end != ZeroPrefixSampleEnd::None) return 1;
        if (bounded.run(*root, history, 5, needed, 16) != RestrictedRootBoundStatus::Limit
            || bounded.lower_nodes() != needed || bounded.upper_nodes() != 0 || bounded.first_move().is_ok()
            || bounded.run(*root, history, 5, 0, 16) != RestrictedRootBoundStatus::Limit
            || bounded.first_move().is_ok()
            || bounded.run(*root, history, 5, boundedNodes - 1, 16) != RestrictedRootBoundStatus::Limit
            || bounded.first_move().is_ok()
            || bounded.run(*root, history, 5, boundedNodes, 16) != RestrictedRootBoundStatus::Established
            || bounded.first_move() != boundedFirst
            || bounded.run(*root, wrongHistory, 5, 100000, 16) != RestrictedRootBoundStatus::Unknown
            || bounded.first_move().is_ok()
            || bounded.run(*root, history, 4, 100000, 16) != RestrictedRootBoundStatus::Invalid
            || bounded.run(*root, history, 5, 100000, 16, &stopped) != RestrictedRootBoundStatus::Stopped
            || bounded.first_move().is_ok() || root->sfen() != sfen) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        // 19手問題を共通APIの3種類の要求で探索する。
        const std::string sfen = "7k+p/8P/6K2/7N1/9/6S2/6S2/9/8+p b 2r2b4g2s3n4l15p 1";
        auto root = std::make_unique<Position>();
        if (root->set(sfen)) return 1;
        RecursiveWitnessSolver adapter;
        adapter.set_history(false, sfen, {}, true);
        Mate::Dfpn::MateConfig config;
        config.max_depth = 19;
        config.max_nodes = 100000;
        std::vector<Move> optimal;
        std::uint64_t optimalNodes = 0;
        for (const auto goal : {Mate::Dfpn::MateGoal::AnyMate, Mate::Dfpn::MateGoal::PreferShort,
                                Mate::Dfpn::MateGoal::OptimalLine}) {
            config.goal = goal;
            adapter.set_config(config);
            const Move move = adapter.mate_dfpn(*root);
            const auto pv = adapter.get_pv();
            if (!move.is_ok() || pv.size() != 19 || pv.front() != move || root->sfen() != sfen
                || !adapter.get_nodes_searched() || adapter.get_nodes_searched() > config.max_nodes) return 1;
            if (goal == Mate::Dfpn::MateGoal::OptimalLine) {
                optimal = pv;
                optimalNodes = adapter.get_nodes_searched();
            }
        }
        config.max_nodes = optimalNodes;
        adapter.set_config(config);
        if (!adapter.mate_dfpn(*root).is_ok() || adapter.get_pv() != optimal) return 1;
        config.max_nodes = optimalNodes - 1;
        adapter.set_config(config);
        if (adapter.mate_dfpn(*root) != Move::none() || !adapter.get_pv().empty()) return 1;
        config.goal = Mate::Dfpn::MateGoal::AnyMate;
        config.max_nodes = 100000;
        config.max_depth = 17;
        adapter.set_config(config);
        if (adapter.mate_dfpn(*root) != Move::none() || !adapter.get_pv().empty()) return 1;
        config.max_depth = 0;
        adapter.set_config(config);
        if (!adapter.mate_dfpn(*root).is_ok() || adapter.get_pv().size() != 19 || root->sfen() != sfen) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        // 同じ局面でも、連続王手を含む履歴では別の結果になる例。
        const std::string start = "ln1B3nl/5S1+P1/1sk2sp2/p1p+B5/3G4L/1P1r5/P1NpPp1p1/2KSR4/L4P3 w GN5P2g2p 136";
        auto actual = std::make_unique<Position>();
        if (actual->set(start)) return 1;
        std::vector<ExactHistoryPosition> actualHistory{ExactHistoryPosition(*actual)};
        for (const char* token : {"7c6b", "6d5c", "6b7c", "5c6d", "7c6b", "6d5c",
                                  "6b7c", "5c6d", "7c6b", "6d5c", "6b7c"}) {
            const Move move = USIEngine::to_move(*actual, token);
            const MoveList<LEGAL_ALL> legal(*actual);
            if (!move.is_ok() || std::find(legal.begin(), legal.end(), move) == legal.end()) return 1;
            actual->do_move(move);
            actualHistory.emplace_back(*actual);
        }
        const auto before = actual->sfen();
        auto fresh = std::make_unique<Position>();
        if (fresh->set(before)) return 1;
        const std::vector<ExactHistoryPosition> freshHistory{ExactHistoryPosition(*fresh)};
        RestrictedRootBoundStudy study;
        std::vector<MeaningfulRootResponse> responses;
        if (study.run(*fresh, freshHistory, 7, 1000000, 64, nullptr, nullptr, &responses)
                != RestrictedRootBoundStatus::Established || USIEngine::move(study.first_move()) != "5c6d") return 1;
        RestrictedRootCertificate certificate{7, study.first_move(), responses};
        RestrictedRootCertificateVerifier verifier;
        if (verifier.run(*fresh, freshHistory, certificate, 1000000, 64) != RestrictedCertificateStatus::Verified
            || verifier.run(*actual, actualHistory, certificate, 1000000, 64) != RestrictedCertificateStatus::Unknown
            || verifier.nodes_searched() != 1
            || verifier.run(*actual, freshHistory, certificate, 1000000, 64) != RestrictedCertificateStatus::Unknown
            || fresh->sfen() != before || actual->sfen() != before) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        // 同じ盤面・手数に異なる合法履歴で到達し、各履歴で証明を再検証する。
        const std::string start = "7+Pl/3g2s2/3p1kp2/1pLrpb2p/PnP1spP2/1GNsP2nP/1P5p1/1G1K5/+lN2B3L w Grs4p 144";
        auto a = std::make_unique<Position>();
        auto b = std::make_unique<Position>();
        if (a->set(start) || b->set(start)) return 1;
        std::vector<ExactHistoryPosition> aHistory{ExactHistoryPosition(*a)}, bHistory{ExactHistoryPosition(*b)};
        auto replay = [](Position& pos, std::vector<ExactHistoryPosition>& history,
                         std::initializer_list<const char*> tokens) {
            for (const char* token : tokens) {
                const Move move = USIEngine::to_move(pos, token);
                const MoveList<LEGAL_ALL> legal(pos);
                if (!move.is_ok() || std::find(legal.begin(), legal.end(), move) == legal.end()) return false;
                pos.do_move(move);
                history.emplace_back(pos);
            }
            return true;
        };
        if (!replay(*a, aHistory, {"3b2c", "5i3g", "2c3b", "3g5i"})
            || !replay(*b, bHistory, {"3b2c", "5i4h", "2c3b", "4h5i"})
            || a->sfen() != b->sfen() || same_exact_history_context(aHistory, bHistory)) return 1;
        const auto before = a->sfen();
        RestrictedRootBoundStudy study;
        std::vector<MeaningfulRootResponse> responses;
        if (study.run(*a, aHistory, 5, 100000, 32, nullptr, nullptr, &responses)
                != RestrictedRootBoundStatus::Established || responses.empty()) return 1;
        RestrictedRootCertificate cert{5, study.first_move(), responses};
        RestrictedRootCertificateVerifier verifier;
        if (verifier.run(*a, aHistory, cert, 100000, 32) != RestrictedCertificateStatus::Verified
            || verifier.run(*b, bHistory, cert, 100000, 32) != RestrictedCertificateStatus::Verified
            || verifier.run(*b, aHistory, cert, 100000, 32) != RestrictedCertificateStatus::Unknown
            || a->sfen() != before || b->sfen() != before) return 1;
        auto reloaded = std::make_unique<Position>();
        if (reloaded->set(before)
            || verifier.run(*reloaded, aHistory, cert, 100000, 32) != RestrictedCertificateStatus::Unknown) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        // 試験上の5手と、実際の合駒を含む7手の通常手順を混同しない。
        const std::string sfen = "+R4g2l/6s2/p1+P1pp3/2RP2k2/PN1SP3p/B4SnpP/3+p+pP1PK/9/L+p3L1NL w 2GSN2Pbgp 158";
        auto root = std::make_unique<Position>();
        if (root->set(sfen)) return 1;
        const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*root)};
        const auto shortLine = run_restricted_root_witness_study(*root, history, 5, 5, 200000, 16);
        if (shortLine.bound != RestrictedRootBoundStatus::Established || USIEngine::move(shortLine.first) != "1e1f"
            || shortLine.witness.status != OrdinaryWitnessStatus::Unknown || !shortLine.witness.moves.empty()
            || root->sfen() != sfen) return 1;
        const auto full = run_restricted_root_witness_study(*root, history, 5, 7, 200000, 16);
        if (full.bound != RestrictedRootBoundStatus::Established || full.first != shortLine.first
            || full.witness.status != OrdinaryWitnessStatus::Complete || full.witness.moves.size() != 7
            || full.witness.moves.front() != full.first || root->sfen() != sfen) return 1;
        RestrictedRootBoundStudy bound;
        ZeroPrefixSample sample;
        if (bound.run(*root, history, 5, full.bound_nodes, 16, nullptr, &sample) != RestrictedRootBoundStatus::Established
            || bound.nodes_searched() != full.bound_nodes || sample.moves.size() != 5
            || sample.moves.front() != full.first || sample.end != ZeroPrefixSampleEnd::OrdinaryMate
            || sample.moves.size() >= full.witness.moves.size() || root->sfen() != sfen) return 1;
        const auto withSample = run_restricted_root_witness_study(*root, history, 5, 7, 200000, 16, nullptr, true);
        const auto shortWithSample = run_restricted_root_witness_study(*root, history, 5, 5, 200000, 16, nullptr, true);
        if (withSample.bound != full.bound || withSample.first != full.first || withSample.bound_nodes != full.bound_nodes
            || withSample.proof_sample.moves != sample.moves || withSample.proof_sample.end != sample.end
            || withSample.witness.moves != full.witness.moves || withSample.witness.nodes != full.witness.nodes
            || shortWithSample.bound != shortLine.bound || shortWithSample.first != shortLine.first
            || shortWithSample.proof_sample.moves != sample.moves || shortWithSample.proof_sample.end != sample.end
            || shortWithSample.witness.status != OrdinaryWitnessStatus::Unknown || !shortWithSample.witness.moves.empty()) return 1;
        const auto total = full.bound_nodes + full.witness.nodes;
        if (total <= full.bound_nodes) return 1;
        const auto exact = run_restricted_root_witness_study(*root, history, 5, 7, total, 16);
        const auto shortBudget = run_restricted_root_witness_study(*root, history, 5, 7, total - 1, 16);
        const auto exhausted = run_restricted_root_witness_study(*root, history, 5, 7, full.bound_nodes, 16);
        const auto sampledExhausted = run_restricted_root_witness_study(*root, history, 5, 7, full.bound_nodes, 16, nullptr, true);
        const auto sampledNoBound = run_restricted_root_witness_study(*root, history, 5, 7, full.bound_nodes - 1, 16, nullptr, true);
        auto wrongHistory = history;
        wrongHistory.back().checked = !wrongHistory.back().checked;
        const auto wrong = run_restricted_root_witness_study(*root, wrongHistory, 5, 7, 200000, 16);
        std::atomic<bool> stopped{true};
        const auto interrupted = run_restricted_root_witness_study(*root, history, 5, 7, 200000, 16, &stopped);
        if (exact.witness.status != OrdinaryWitnessStatus::Complete || exact.witness.moves != full.witness.moves
            || shortBudget.bound != RestrictedRootBoundStatus::Established || shortBudget.first != full.first
            || shortBudget.witness.status != OrdinaryWitnessStatus::Limit || !shortBudget.witness.moves.empty()
            || exhausted.bound != RestrictedRootBoundStatus::Established || exhausted.first != full.first
            || exhausted.witness.status != OrdinaryWitnessStatus::Limit
            || sampledExhausted.bound != RestrictedRootBoundStatus::Established
            || sampledExhausted.witness.status != OrdinaryWitnessStatus::Limit
            || sampledExhausted.proof_sample.moves != sample.moves || sampledExhausted.proof_sample.end != sample.end
            || sampledNoBound.bound != RestrictedRootBoundStatus::Limit || !sampledNoBound.proof_sample.moves.empty()
            || sampledNoBound.proof_sample.end != ZeroPrefixSampleEnd::None
            || wrong.bound != RestrictedRootBoundStatus::Unknown || wrong.first.is_ok()
            || interrupted.bound != RestrictedRootBoundStatus::Stopped || interrupted.first.is_ok()
            || root->sfen() != sfen) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        // 初手の合法な王手がなければ、同じ初手集合を通常探索で再走査しない。
        const std::string noCheck = "k8/9/9/9/9/9/9/9/8K b - 1";
        auto root = std::make_unique<Position>();
        if (root->set(noCheck)) return 1;
        const auto proof = run_recursive_root_study(false, noCheck, {}, *root, 3, 100, 16, nullptr, true);
        if (proof.status != ZeroPrefixStatus::Unknown || !proof.no_root_checks || proof.nodes != 1) return 1;
        RecursiveZeroPrefixStudy restricted;
        const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*root)};
        const auto legal = MoveList<LEGAL_ALL>(*root);
        if (!legal.size() || restricted.run(*root, history, BLACK, 3, 100, 16, nullptr, *legal.begin())
                                 != ZeroPrefixStatus::Unknown || restricted.no_root_checks()) return 1;
        RecursiveWitnessSolver adapter;
        adapter.set_history(false, noCheck, {}, true);
        Mate::Dfpn::MateConfig config;
        config.max_depth = 3;
        config.max_nodes = 100;
        adapter.set_config(config);
        if (adapter.mate_dfpn(*root) != Move::none() || !adapter.get_pv().empty()
            || adapter.get_nodes_searched() != proof.nodes || root->sfen() != noCheck) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        // 共通の履歴再生入口を通し、初手だけを証明する試験用API。
        const std::string start = "l1+B2k1nl/4s1g2/p3G4/4p1p1p/PP1p1N1n1/2P1P1PSP/1G1P1P1s1/3+p5/LN1b3KL w 2RGS2P2p 116";
        auto actual = std::make_unique<Position>();
        if (actual->set(start)) return 1;
        std::vector<Move> moves;
        for (const char* token : {"6i4g+", "2i3i"}) {
            const Move move = USIEngine::to_move(*actual, token);
            if (!move.is_ok() || !actual->legal(move)) return 1;
            actual->do_move(move);
            moves.push_back(move);
        }
        const auto before = actual->sfen();
        const auto proof = run_recursive_root_study(false, start, moves, *actual, 1, 20000, 16, nullptr, true);
        if (proof.history != ReplayHistoryStatus::Complete || proof.status != ZeroPrefixStatus::MateWithinBound
            || !proof.first_move.is_ok() || !actual->legal(proof.first_move) || !actual->gives_check(proof.first_move)
            || actual->sfen() != before) return 1;
        const auto withWitness = run_recursive_root_with_ordinary_witness(false, start, moves, *actual,
                                                                            1, 9, 20000, 16, nullptr, true);
        if (withWitness.proof.status != ZeroPrefixStatus::MateWithinBound
            || withWitness.proof.first_move != proof.first_move
            || withWitness.witness_history != ReplayHistoryStatus::Complete
            || withWitness.witness.status != OrdinaryWitnessStatus::Complete
            || withWitness.witness.moves.empty() || withWitness.witness.moves.front() != proof.first_move
            || actual->sfen() != before) return 1;
        std::atomic<std::uint64_t> proofProgress{99}, witnessProgress{99};
        const auto observed = run_recursive_root_with_ordinary_witness(false, start, moves, *actual,
            1, 9, 20000, 16, nullptr, true, Move::none(), &proofProgress, &witnessProgress);
        if (observed.proof.status != withWitness.proof.status || observed.witness.moves != withWitness.witness.moves
            || proofProgress.load() != observed.proof.nodes || witnessProgress.load() != observed.witness.nodes)
            return 1;
        const auto exhausted = run_recursive_root_with_ordinary_witness(false, start, moves, *actual,
                                                                        1, 9, proof.nodes, 16, nullptr, true);
        if (exhausted.proof.status != ZeroPrefixStatus::MateWithinBound
            || exhausted.witness.status != OrdinaryWitnessStatus::Limit || !exhausted.witness.moves.empty()) return 1;
        const auto exactBudget = withWitness.proof.nodes + withWitness.witness.nodes;
        if (exactBudget <= withWitness.proof.nodes) return 1;
        const auto exact = run_recursive_root_with_ordinary_witness(false, start, moves, *actual,
                                                                     1, 9, exactBudget, 16, nullptr, true);
        const auto oneShort = run_recursive_root_with_ordinary_witness(false, start, moves, *actual,
                                                                        1, 9, exactBudget - 1, 16, nullptr, true);
        if (exact.witness.status != OrdinaryWitnessStatus::Complete
            || exact.witness.moves != withWitness.witness.moves
            || oneShort.witness.status != OrdinaryWitnessStatus::Limit || !oneShort.witness.moves.empty()
            || oneShort.proof.first_move != proof.first_move || actual->sfen() != before) return 1;
        // 共通solver APIでは、完全な通常手順がない初手を成功として返さない。
        RecursiveWitnessSolver adapter;
        adapter.set_history(false, start, moves, true);
        Mate::Dfpn::MateConfig config;
        config.max_depth = 3;
        config.max_nodes = 20000;
        adapter.set_config(config);
        const Move found = adapter.mate_dfpn(*actual);
        const auto pv = adapter.get_pv();
        const auto anyNodes = adapter.get_nodes_searched();
        if (!found.is_ok() || pv.empty() || pv.front() != found || adapter.get_mate_ply() != int(pv.size())
            || adapter.get_current_pv() != pv || !adapter.get_nodes_searched() || actual->sfen() != before) return 1;
        auto verifyPv = std::make_unique<Position>();
        if (verifyPv->set(before)) return 1;
        for (const Move move : pv) {
            const MoveList<LEGAL_ALL> legal(*verifyPv);
            if (std::find(legal.begin(), legal.end(), move) == legal.end()) return 1;
            verifyPv->do_move(move);
        }
        if (!verifyPv->checkers() || MoveList<LEGAL_ALL>(*verifyPv).size()) return 1;
        config.max_nodes = 1;
        adapter.set_config(config);
        if (adapter.mate_dfpn(*actual) != Move::none() || !adapter.get_pv().empty()
            || !adapter.get_current_pv().empty() || !adapter.incomplete_reason()
            || std::string(adapter.incomplete_reason()) != "recursive witness node limit reached") return 1;
        config.max_nodes = 20000;
        config.goal = Mate::Dfpn::MateGoal::OptimalLine;
        adapter.set_config(config);
        const auto optimalMove = adapter.mate_dfpn(*actual);
        const auto optimalPv = adapter.get_pv();
        const auto optimalNodes = adapter.get_nodes_searched();
        if (!optimalMove.is_ok() || optimalPv.empty() || optimalPv.front() != optimalMove
            || optimalNodes <= anyNodes || optimalPv.size() > pv.size() || adapter.incomplete_reason()) return 1;
        config.max_nodes = optimalNodes;
        adapter.set_config(config);
        if (adapter.mate_dfpn(*actual) != optimalMove || adapter.get_pv() != optimalPv) return 1;
        config.max_nodes = optimalNodes - 1;
        adapter.set_config(config);
        if (adapter.mate_dfpn(*actual) != Move::none() || !adapter.get_pv().empty()) return 1;
        config.max_nodes = anyNodes;
        adapter.set_config(config);
        if (adapter.mate_dfpn(*actual) != Move::none() || !adapter.get_pv().empty()
            || !adapter.incomplete_reason()) return 1;
        config.goal = Mate::Dfpn::MateGoal::PreferShort;
        adapter.set_config(config);
        if (!adapter.mate_dfpn(*actual).is_ok() || adapter.get_pv().empty()) return 1;
        config.max_nodes = 20000;
        config.goal = Mate::Dfpn::MateGoal::AnyMate;
        adapter.set_config(config);
        adapter.dfpn_stop(true);
        if (adapter.mate_dfpn(*actual) != Move::none() || !adapter.get_pv().empty()) return 1;
        adapter.dfpn_stop(false);
        adapter.set_history(false, start, {}, true);
        if (adapter.mate_dfpn(*actual) != Move::none() || !adapter.get_pv().empty()
            || !adapter.incomplete_reason()
            || std::string(adapter.incomplete_reason()) != "recursive witness could not validate input history") return 1;
        adapter.set_history(false, start, moves, true);
        config.max_game_ply = actual->game_ply() - 1;
        adapter.set_config(config);
        if (adapter.mate_dfpn(*actual) != Move::none() || !adapter.get_pv().empty()
            || !adapter.incomplete_reason()
            || std::string(adapter.incomplete_reason()) != "recursive witness depth limit reached") return 1;
        config.max_game_ply = 0;
        config.max_depth = 3;
        adapter.set_config(config);
        if (adapter.mate_dfpn(*actual) != found || adapter.get_pv() != pv || adapter.incomplete_reason()
            || actual->sfen() != before) return 1;
        // 時間制限後、停止を解除して再利用できる。
        config.max_depth = 9;
        config.max_nodes = 0;
        config.max_time_ms = 1;
        adapter.set_config(config);
        const Move timed = adapter.mate_dfpn(*actual);
        if (timed == Move::none()) {
            if (!adapter.config_error() || !adapter.get_pv().empty()) return 1;
        } else if (!timed.is_ok() || adapter.get_pv().empty() || adapter.get_pv().front() != timed) return 1;
        adapter.dfpn_stop(false);
        config.max_depth = 3;
        config.max_nodes = 20000;
        config.max_time_ms = 0;
        adapter.set_config(config);
        if (adapter.mate_dfpn(*actual) != found || adapter.get_pv() != pv || adapter.incomplete_reason()) return 1;
        config.max_depth = 9;
        config.max_nodes = 0;
        RecursiveWitnessSolver observer;
        observer.set_history(false, start, moves, true);
        observer.set_config(config);
        std::atomic<bool> searchDone{false};
        std::thread observerSearch([&] { observer.mate_dfpn(*actual); searchDone.store(true, std::memory_order_release); });
        while (!observer.get_nodes_searched() && !searchDone.load(std::memory_order_acquire)) std::this_thread::yield();
        const auto observedNodes = observer.get_nodes_searched();
        observer.dfpn_stop(true);
        observerSearch.join();
        if (!observedNodes || observer.get_nodes_searched() < observedNodes) return 1;
        const auto unlimited = run_recursive_root_study(false, start, moves, *actual, 1, 0, 16, nullptr, true);
        const auto limited = run_recursive_root_study(false, start, moves, *actual, 1, 1, 16, nullptr, true);
        const auto unsupported = run_recursive_root_study(false, start, moves, *actual, 1, 20000, 16);
        std::atomic<bool> stopped{true};
        const auto interrupted = run_recursive_root_study(false, start, moves, *actual, 1, 20000, 16, &stopped, true);
        auto reloaded = std::make_unique<Position>();
        if (reloaded->set(before)) return 1;
        const auto lost = run_recursive_root_study(false, start, moves, *reloaded, 1, 20000, 16, nullptr, true);
        auto badMoves = moves;
        badMoves[0] = Move::null();
        const auto invalidMoves = run_recursive_root_study(false, start, badMoves, *actual, 1, 20000, 16, nullptr, true);
        if (unlimited.status != ZeroPrefixStatus::MateWithinBound || unlimited.first_move != proof.first_move
            || limited.status != ZeroPrefixStatus::Limit || limited.first_move.is_ok()
            || unsupported.history != ReplayHistoryStatus::UnsupportedOrigin || unsupported.first_move.is_ok()
            || interrupted.history != ReplayHistoryStatus::Stopped || interrupted.first_move.is_ok()
            || lost.history == ReplayHistoryStatus::Complete || lost.first_move.is_ok()
            || invalidMoves.history != ReplayHistoryStatus::InvalidMove || invalidMoves.first_move.is_ok()
            || actual->sfen() != before) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        // 掲載19手問題の19手目。玉方の6種類の合駒は、王手駒が取ると即詰み。
        auto tested = std::make_unique<Position>();
        if (tested->set("2+N2l3/3Pn4/kSK6/9/2B2b3/p8/1g7/9/9 w 2r3g3s2n3l16p 20")) return 1;
        std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*tested)};
        const auto before = tested->sfen();
        HistoryImmediateCaptureStudy probe;
        if (tested->is_mated()) return 1; // 通常の将棋では合法な合駒がある。
        if (probe.run(*tested, history, 16, 100) != ImmediateCaptureStatus::AllCapturedMate || tested->sfen() != before)
            return 1;
        const auto needed = probe.nodes_searched();
        if (needed < 2 || probe.run(*tested, history, 16, needed - 1) != ImmediateCaptureStatus::Limit
            || tested->sfen() != before || probe.run(*tested, history, 16, needed) != ImmediateCaptureStatus::AllCapturedMate)
            return 1;
        std::atomic<bool> stopProbe{true};
        if (probe.run(*tested, history, 16, 100, &stopProbe) != ImmediateCaptureStatus::Stopped
            || probe.nodes_searched() != 0 || tested->sfen() != before) return 1;
        auto invalid = history;
        invalid.back().checked = !invalid.back().checked;
        if (probe.run(*tested, invalid, 16, 100) != ImmediateCaptureStatus::HistoryUnsupported
            || tested->sfen() != before) return 1;
        // 同じ局面を根から19手進め、全履歴を残した状態でも確認する。
        if (tested->set("2k2l3/3Pn4/2Kp5/3B5/2N2b3/p1g6/5+R3/9/9 b LPr3g4s2n2l14p 1")) return 1;
        history = {ExactHistoryPosition(*tested)};
        for (const char* token : {"7e6c", "7a8a", "4g8g", "7f8g", "L*8d", "S*8c", "P*8b", "8a9a",
                                  "P*9b", "8c9b", "8b8a+", "9b8a", "8d8a+", "9a8a", "6c7a+", "8a9b",
                                  "S*8c", "9b9c", "6d7e"}) {
            const auto move = USIEngine::to_move(*tested, token);
            if (!move.is_ok() || !tested->legal(move)) return 1;
            tested->do_move(move);
            history.emplace_back(*tested);
        }
        if (tested->sfen() != before || probe.run(*tested, history, 32, 100) != ImmediateCaptureStatus::AllCapturedMate
            || tested->sfen() != before) return 1;
        // 8三銀を除くと玉に逃げ道が生じる。合駒だけの終端としては認めない。
        if (tested->set("2+N2l3/3Pn4/k1K6/9/2B2b3/p8/1g7/9/9 w 2r3g3s2n3l16p 20")) return 1;
        history = {ExactHistoryPosition(*tested)};
        const auto escape = tested->sfen();
        if (probe.run(*tested, history, 16, 100) != ImmediateCaptureStatus::NotProven
            || tested->sfen() != escape) return 1;
        if (tested->set("2+N2l3/3Pn4/kSK6/1B7/5b3/p8/1g7/9/9 w P2r3g3s2n3l15p 22")) return 1;
        history = {ExactHistoryPosition(*tested)};
        if (probe.run(*tested, history, 16, 100) != ImmediateCaptureStatus::AlreadyMated) return 1;
    }
#if defined(GPS_DFPN_RESERVE_STUDY)
    {
        using namespace Mate::GpsDfpn;
        auto tested = std::make_unique<Position>();
        const auto run = [&](PieceType reserved, std::uint64_t limit, int depth = 1) {
            const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*tested)};
            HistoryBoundedProof proof;
            return proof.run(*tested, depth, limit, 16, nullptr, &history, true, nullptr,
                             Move::none(), nullptr, false, nullptr, nullptr, reserved);
        };
        // 1手詰めの唯一の手はG*7c。1枚しかない金を予約すると使えない。
        if (tested->set("l4+R2l/5S3/p2k1pnpp/2Pppb3/6p1P/P2s5/NP2+nPPR1/2+bS2GK1/L6NL b GSP2g4p 95")) return 1;
        const auto before = tested->sfen();
        const auto free = run(NO_PIECE_TYPE, 1000);
        const auto held = run(GOLD, 1000);
        if (free.status != ProofLineStatus::Complete || free.moves.size() != 1
            || USIEngine::move(free.moves.front()) != "G*7c" || held.status != ProofLineStatus::MissingProof
            || tested->sfen() != before) return 1;
        // 同種2枚なら1枚を予約したまま、残る1枚を使える。
        if (tested->set("l4+R2l/5S3/p2k1pnpp/2Pppb3/6p1P/P2s5/NP2+nPPR1/2+bS2GK1/L6NL b 2GSPg4p 95")) return 1;
        const auto two = tested->sfen();
        const auto spare = run(GOLD, 1000);
        if (spare.status != ProofLineStatus::Complete || spare.moves.size() != 1
            || USIEngine::move(spare.moves.front()) != "G*7c" || tested->sfen() != two
            || run(GOLD, 1).status != ProofLineStatus::NodeLimit) return 1;
        // 予約なし探索の記録は使えない。全候補を不詰とする模擬記録があっても詰みを得る。
        const std::vector<ExactHistoryPosition> trace{ExactHistoryPosition(*tested)};
        HistoryProofReuse unrelated;
        unrelated.root = &unrelated;
        unrelated.child = [](const void* node, Move) { return node; };
        unrelated.refuted = [](const void*) { return true; };
        unrelated.proof_depth = 1;
        HistoryBoundedProof isolated;
        const auto noReuse = isolated.run(*tested, 1, 1000, 16, nullptr, &trace, true, nullptr,
                                          Move::none(), nullptr, false, nullptr, &unrelated, GOLD);
        if (noReuse.status != ProofLineStatus::Complete || noReuse.moves.size() != 1
            || isolated.refuted_attacks_skipped() != 0 || tested->sfen() != two) return 1;
        // 持っていない駒や持駒にならない駒は予約できない。
        if (run(ROOK, 1000).status != ProofLineStatus::HistoryUnsupported
            || run(KING, 1000).status != ProofLineStatus::HistoryUnsupported
            || tested->sfen() != two) return 1;
        // 問題集の5手詰め。金2枚を途中で使うため、1枚残す条件では5手以内に詰まない。
        if (tested->set("ln1g4l/1r2P4/p2p2kPP/2p6/1p2NP2p/2P4b1/PP1P+p2s1/KS2+r4/LNg5L w SPb2gsn3p 114")) return 1;
        const auto five = tested->sfen();
        const auto ordinary = run(NO_PIECE_TYPE, 100000, 5);
        const auto reserved = run(GOLD, 100000, 5);
        if (ordinary.status != ProofLineStatus::Complete || ordinary.moves.size() != 5
            || reserved.status != ProofLineStatus::MissingProof || tested->sfen() != five) return 1;
    }
#endif // defined(GPS_DFPN_RESERVE_STUDY)
    {
        using namespace Mate::GpsDfpn;
        auto rootStorage = std::make_unique<Position>();
        Position& root = *rootStorage;
        if (root.set("l5+R1l/4kS3/p4pnpp/2Pppb3/6p1P/P2s5/NP2+nPPR1/2+bS2GK1/L6NL b 3GSP4p 93")) return 1;
        std::vector<HistoryMateCertificateNode> cert(6);
        cert[0].children = {1};
        cert[1].move = USIEngine::to_move(root, "3a4a");
        root.do_move(cert[1].move);
        cert[1].children = {2, 4};
        cert[2].move = USIEngine::to_move(root, "5b6c");
        root.do_move(cert[2].move);
        cert[2].children = {3};
        cert[3].move = USIEngine::to_move(root, "G*7c");
        root.undo_move(cert[2].move);
        cert[4].move = USIEngine::to_move(root, "5b6b");
        root.do_move(cert[4].move);
        cert[4].children = {5};
        cert[5].move = USIEngine::to_move(root, "G*7c");
        root.undo_move(cert[4].move);
        root.undo_move(cert[1].move);
        std::vector<ExactHistoryPosition> trace{ExactHistoryPosition(root)};
        HistoryMateCertificateVerifier verifier;
        HistorySearchContext traversed(0, 0);
        if (traversed.start(root, trace, root.side_to_move(), 16, 3) != HistoryStatus::Ready) return 1;
        root.do_move(cert[1].move);
        trace.emplace_back(root);
        if (traversed.enter(root) != HistoryStatus::Ready) return 1;
        root.do_move(cert[2].move);
        trace.emplace_back(root);
        if (traversed.enter(root) != HistoryStatus::Ready) return 1;
        std::vector<HistoryMateCertificateNode> onePly(2);
        onePly[0].children = {1};
        onePly[1].move = USIEngine::to_move(root, "G*7c");
        const auto oneView = HistoryMateCertificateVectorView{onePly};
        if (verifier.run_view_in_context(root, traversed, oneView, 1, 2) != HistoryMateCertificateStatus::Verified
            || verifier.nodes_searched() != 2 || verifier.mate_bound() != 1 || traversed.path_size() != 3
            || !traversed.can_verify_certificate(root, 1)) return 1;
        HistoryCertificateTable onePlyTable(1, 2, 1);
        const auto oneStored = onePlyTable.store(root, trace, onePly, 1, 2, 16);
        const auto oneHit = onePlyTable.probe(root, trace, 1, 2, 16);
        if (oneStored.status != HistoryCertificateTableStatus::Stored || !oneStored.mate_in_one || oneStored.mate_bound != 1
            || oneHit.status != HistoryCertificateTableStatus::Hit || !oneHit.mate_in_one || oneHit.mate_bound != 1
            || oneHit.proven_move != onePly[1].move) return 1;
        std::vector<HistoryMateCertificateNode> oneCopy;
        if (onePlyTable.probe(root, trace, 1, 2, 16, nullptr, &oneCopy, HistoryCertificateCopyPolicy::NonTrivial).status
                != HistoryCertificateTableStatus::Hit || !oneCopy.empty()
            || onePlyTable.probe(root, trace, 1, 2, 16, nullptr, &oneCopy).status
                != HistoryCertificateTableStatus::Hit || oneCopy.size() != 2) return 1;
        BoundedArena oneArena(4096);
        BoundedHistoryCertificateTable oneBounded(oneArena);
        if (oneBounded.store(root, trace, onePly, 1, 2, 16).status != HistoryCertificateTableStatus::Stored
            || oneBounded.probe(root, trace, 1, 2, 16, nullptr, &oneCopy, HistoryCertificateCopyPolicy::NonTrivial).status
                != HistoryCertificateTableStatus::Hit || !oneCopy.empty()
            || oneBounded.probe(root, trace, 1, 2, 16, nullptr, &oneCopy).status
                != HistoryCertificateTableStatus::Hit || oneCopy.size() != 2) return 1;
        int callbackCount = 0;
        bool callbackValid = false;
        const auto callback = [&](const auto& view, int bound) {
            ++callbackCount;
            callbackValid = bound == 1 && view.size() == 2 && view.child_count(0) == 1
                         && view.move(view.child(0, 0)) == onePly[1].move;
        };
        if (oneBounded.probe_verified(root, trace, 1, 1, 16, nullptr, callback).status != HistoryCertificateTableStatus::NodeLimit
            || callbackCount
            || oneBounded.probe_verified(root, trace, 1, 2, 16, nullptr, callback).status != HistoryCertificateTableStatus::Hit
            || callbackCount != 1 || !callbackValid) return 1;
#if defined(GPS_DFPN_CERTIFICATE_STUDY)
        // 借用できるのはcontextそのものの履歴だけ。値が同じ別コピーは拒否する。
        const auto& borrowedTrace = traversed.study_history();
        if (oneBounded.probe_verified(root, borrowedTrace, 1, 2, 16, nullptr, callback, &traversed).status
                != HistoryCertificateTableStatus::Hit || callbackCount != 2
            || oneBounded.probe_verified(root, trace, 1, 2, 16, nullptr, callback, &traversed).status
                != HistoryCertificateTableStatus::Rejected || callbackCount != 2
            || oneBounded.probe_verified(root, borrowedTrace, 1, 2, 1, nullptr, callback, &traversed).status
                != HistoryCertificateTableStatus::Rejected || callbackCount != 2
            || traversed.path_size() != 3 || !traversed.can_verify_certificate(root, 1)) return 1;
        const auto originalCount = oneBounded.size();
        if (oneBounded.store(root, trace, onePly, 1, 2, 16, nullptr, &traversed).status
                != HistoryCertificateTableStatus::Rejected
            || oneBounded.store(root, borrowedTrace, onePly, 1, 2, 1, nullptr, &traversed).status
                != HistoryCertificateTableStatus::Rejected
            || oneBounded.store(root, borrowedTrace, onePly, 1, 1, 16, nullptr, &traversed).status
                != HistoryCertificateTableStatus::NodeLimit || oneBounded.size() != originalCount
            || oneBounded.store(root, borrowedTrace, onePly, 1, 2, 16, nullptr, &traversed).status
                != HistoryCertificateTableStatus::Stored || oneBounded.size() != originalCount + 1
            || traversed.path_size() != 3 || !traversed.can_verify_certificate(root, 1)) return 1;
#endif // defined(GPS_DFPN_CERTIFICATE_STUDY)
        std::atomic<bool> stoppedProbe{true};
        const int beforeStopped = callbackCount;
        if (oneBounded.probe_verified(root, trace, 1, 2, 16, &stoppedProbe, callback).status
                != HistoryCertificateTableStatus::Stopped || callbackCount != beforeStopped) return 1;
        if (!traversed.leave(root)) return 1;
        root.undo_move(cert[2].move);
        if (!traversed.leave(root)) return 1;
        root.undo_move(cert[1].move);
        trace.erase(trace.begin() + 1, trace.end());
        const auto original = root.sfen();
        // 独立したバイト制限表: 証明の保存・再検証と容量不足からの復帰。
        std::size_t minimumBytes = 0;
        for (std::size_t bytes = 32; bytes <= 8192; bytes += 32) {
            std::atomic<std::size_t> usage{0};
            BoundedArena arena(bytes, &usage);
            {
                BoundedHistoryCertificateTable bounded(arena, 256);
                auto invalidCertificate = cert;
                invalidCertificate[1].children.pop_back();
                const auto limitedStatus = arena.capacity() ? HistoryCertificateTableStatus::NodeLimit : HistoryCertificateTableStatus::Capacity;
                const auto invalidStatus = arena.capacity() ? HistoryCertificateTableStatus::Rejected : HistoryCertificateTableStatus::Capacity;
                if (bounded.store(root, trace, cert, 3, 5, 16).status != limitedStatus
                    || bounded.store(root, trace, invalidCertificate, 3, 100, 16).status != invalidStatus
                    || bounded.size() || usage.load()) return 1;
                const auto stored = bounded.store(root, trace, cert, 3, 100, 16);
                if (stored.status == HistoryCertificateTableStatus::Stored) {
                    minimumBytes = bytes;
                    std::vector<HistoryMateCertificateNode> copy;
                    const auto hit = bounded.probe(root, trace, 3, 6, 16, nullptr, &copy);
                    if (bounded.indexed() || bounded.size() != 1 || !bounded.contains_key(static_cast<u64>(root.key()))
                        || hit.status != HistoryCertificateTableStatus::Hit
                        || hit.proven_move != cert[1].move || hit.mate_bound != 3 || copy.size() != cert.size()
                        || verifier.run(root, trace, copy, 3, 6, 16) != HistoryMateCertificateStatus::Verified
                        || bounded.probe(root, trace, 3, 5, 16).status != HistoryCertificateTableStatus::NodeLimit
                        || bounded.probe(root, trace, 2, 100, 16).status != HistoryCertificateTableStatus::Rejected)
                        return 1;
                    if (bounded.probe(root, trace, 3, 6, 16, nullptr, &copy, HistoryCertificateCopyPolicy::NonTrivial).status
                            != HistoryCertificateTableStatus::Hit || copy.size() != cert.size()) return 1;
                    const auto retainedUsage = usage.load();
                    if (bounded.store(root, trace, cert, 3, 100, 16).status != HistoryCertificateTableStatus::Capacity
                        || bounded.size() != 1 || usage.load() != retainedUsage
                        || bounded.probe(root, trace, 3, 6, 16).status != HistoryCertificateTableStatus::Hit)
                        return 1;
                    std::atomic<bool> stopped{true};
                    if (bounded.probe(root, trace, 3, 100, 16, &stopped).status != HistoryCertificateTableStatus::Stopped
                        || bounded.store(root, trace, cert, 3, 100, 16, &stopped).status != HistoryCertificateTableStatus::Stopped)
                        return 1;
                    bounded.clear();
                    if (bounded.size() || usage.load() || bounded.probe(root, trace, 3, 100, 16).status != HistoryCertificateTableStatus::Miss
                        || bounded.store(root, trace, cert, 3, 100, 16).status != HistoryCertificateTableStatus::Stored)
                        return 1;
                } else if (stored.status != HistoryCertificateTableStatus::Capacity || bounded.size() || usage.load())
                    return 1;
            }
            if (usage.load() || root.sfen() != original) return 1;
            if (minimumBytes) break;
        }
        if (!minimumBytes || minimumBytes <= 32) return 1;
        auto verify = [&](std::uint64_t limit) { return verifier.run(root, trace, cert, 3, limit, 16); };
        HistorySearchContext sharedContext(0, 0);
        if (sharedContext.start(root, trace, root.side_to_move(), 16, 3) != HistoryStatus::Ready) return 1;
        const auto savedPathSize = sharedContext.path_size();
        const auto view = HistoryMateCertificateVectorView{cert};
        if (verifier.run_view_in_context(root, sharedContext, view, 3, 6) != HistoryMateCertificateStatus::Verified
            || verifier.nodes_searched() != 6 || verifier.mate_bound() != 3
            || sharedContext.path_size() != savedPathSize || !sharedContext.can_verify_certificate(root, 3)
            || verifier.run_view_in_context(root, sharedContext, view, 3, 5) != HistoryMateCertificateStatus::NodeLimit
            || verifier.mate_bound() != -1 || sharedContext.path_size() != savedPathSize
            || verifier.run_view_in_context(root, sharedContext, view, 4, 100) != HistoryMateCertificateStatus::HistoryUnsupported
            || root.sfen() != original) return 1;
        std::atomic<bool> sharedStopped{true};
        if (verifier.run_view_in_context(root, sharedContext, view, 3, 100, &sharedStopped) != HistoryMateCertificateStatus::Stopped
            || sharedContext.path_size() != savedPathSize) return 1;
        root.do_move(cert[1].move);
        const auto mismatched = verifier.run_view_in_context(root, sharedContext, view, 3, 100);
        root.undo_move(cert[1].move);
        if (mismatched != HistoryMateCertificateStatus::HistoryUnsupported || root.sfen() != original
            || !sharedContext.can_verify_certificate(root, 3)) return 1;
        auto duplicateDefense = cert;
        duplicateDefense[1].children[1] = duplicateDefense[1].children[0];
        auto invalidChild = cert;
        invalidChild[1].children[1] = invalidChild.size();
        if (verifier.run(root, trace, duplicateDefense, 3, 100, 16) != HistoryMateCertificateStatus::Invalid
            || verifier.run(root, trace, invalidChild, 3, 100, 16) != HistoryMateCertificateStatus::Invalid
            || root.sfen() != original) return 1;
        if (verify(100) != HistoryMateCertificateStatus::Verified || verifier.nodes_searched() != 6 || verifier.mate_bound() != 3
            || verifier.run(root, trace, cert, 2, 100, 16) != HistoryMateCertificateStatus::PlyLimit
            || verifier.mate_bound() != -1
            || verify(5) != HistoryMateCertificateStatus::NodeLimit || verifier.mate_bound() != -1
            || root.sfen() != original) {
            std::cerr << "mate certificate validation or node limit failed\n"; return 1;
        }
#if defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
        HistoryDfpnPrototype materializer;
        const auto installed = materializer.test_three_materialization(cert, cert[1].move, 6, 1024 * 1024);
        const FlatCertificateTestView flatThreeView(cert);
        const auto flatThree = materializer.test_three_materialization_view(flatThreeView, cert[1].move, 6, 1024 * 1024);
        // 平坦なビューを履歴借用で直接保存し、元のvectorと同じ証明を取得する。
        std::atomic<std::size_t> flatUsage{0};
        BoundedArena flatArena(1024 * 1024, &flatUsage);
        {
            BoundedHistoryCertificateTable flatTable(flatArena, 16);
            const auto& sharedTrace = sharedContext.study_history();
            auto malformedViewSource = cert;
            malformedViewSource[1].children.pop_back();
            const FlatCertificateTestView malformedView(malformedViewSource);
            if (flatTable.store_view(root, sharedTrace, malformedView, 3, 6, 16, nullptr, &sharedContext).status
                    != HistoryCertificateTableStatus::Rejected || flatTable.size() || flatUsage.load()
                || flatTable.store_view(root, sharedTrace, flatThreeView, 3, 5, 16, nullptr, &sharedContext).status
                    != HistoryCertificateTableStatus::NodeLimit || flatTable.size() || flatUsage.load()
                || flatTable.store_view(root, trace, flatThreeView, 3, 6, 16, nullptr, &sharedContext).status
                    != HistoryCertificateTableStatus::Rejected || flatTable.size() || flatUsage.load()) return 1;
            const auto flatStored = flatTable.store_view(root, sharedTrace, flatThreeView, 3, 6, 16, nullptr, &sharedContext);
            std::vector<HistoryMateCertificateNode> flatCopy;
            const auto flatHit = flatTable.probe(root, trace, 3, 6, 16, nullptr, &flatCopy);
            if (flatStored.status != HistoryCertificateTableStatus::Stored || flatStored.proven_move != cert[1].move
                || flatHit.status != HistoryCertificateTableStatus::Hit || flatHit.mate_bound != 3
                || verifier.run(root, trace, flatCopy, 3, 6, 16) != HistoryMateCertificateStatus::Verified
                || !sharedContext.can_verify_certificate(root, 3) || root.sfen() != original) return 1;
        }
        if (flatUsage.load()) return 1;
        // 一時証明を同じarena内で構築し、破棄後も保存済み証明が使える。
        std::atomic<std::size_t> scratchUsage{0};
        BoundedArena scratchArena(1024 * 1024, &scratchUsage);
        {
            BoundedHistoryCertificateTable scratchTable(scratchArena, 16);
            {
                BoundedCertificateScratch scratch(scratchTable.scratch_arena(), cert.size(), cert.size() - 1);
                if (!scratch.available() || scratch.complete()) return 1;
                for (std::size_t i = 0; i < cert.size(); ++i) {
                    std::size_t index = 99;
                    if (!scratch.append(cert[i].move, cert[i].children.size(), index) || index != i) return 1;
                }
                const auto temporaryUsage = scratchUsage.load();
                if (scratch.complete() || scratch.set_child(cert.size(), 0, 0)
                    || scratchTable.store_view(root, sharedContext.study_history(), scratch, 3, 6, 16, nullptr, &sharedContext).status
                        != HistoryCertificateTableStatus::Rejected || scratchTable.size() || scratchUsage.load() != temporaryUsage)
                    return 1;
                for (std::size_t i = 0; i < cert.size(); ++i)
                    for (std::size_t j = 0; j < cert[i].children.size(); ++j)
                        if (!scratch.set_child(i, j, cert[i].children[j])) return 1;
                if (!scratch.complete() || scratch.set_child(0, 0, 1)) return 1;
                const auto scratchBeforeAdopt = scratchUsage.load();
                BoundedArena foreignArena(1024 * 1024);
                BoundedHistoryCertificateTable foreign(foreignArena);
                std::atomic<bool> stopAdoption{true};
                if (foreign.adopt_scratch(root, trace, scratch, 3, 6, 16).status != HistoryCertificateTableStatus::Rejected
                    || scratchTable.adopt_scratch(root, trace, scratch, 3, 6, 16, &stopAdoption).status != HistoryCertificateTableStatus::Stopped
                    || scratchTable.adopt_scratch(root, sharedContext.study_history(), scratch, 3, 5, 16, nullptr, &sharedContext).status
                        != HistoryCertificateTableStatus::NodeLimit
                    || scratchTable.adopt_scratch(root, trace, scratch, 3, 6, 16, nullptr, &sharedContext).status
                        != HistoryCertificateTableStatus::Rejected
                    || !scratch.complete() || scratchUsage.load() != scratchBeforeAdopt || scratchTable.size()) return 1;
                const auto adopted = scratchTable.adopt_scratch(root, sharedContext.study_history(), scratch, 3, 6, 16, nullptr, &sharedContext);
                if (adopted.status != HistoryCertificateTableStatus::Stored || adopted.proven_move != cert[1].move
                    || adopted.mate_bound != 3 || scratch.available() || scratch.complete() || scratchTable.size() != 1) return 1;
            }
            if (scratchTable.probe(root, trace, 3, 6, 16).status != HistoryCertificateTableStatus::Hit) return 1;
        }
        if (scratchUsage.load()) return 1;
        // 辺の確保に失敗しても先に取った領域を返す。
        std::atomic<std::size_t> tinyUsage{0};
        BoundedArena tinyArena(BoundedArena::minimum_capacity(), &tinyUsage);
        {
            BoundedCertificateScratch tiny(tinyArena, 1, 1);
            if (tiny.available() || tinyUsage.load()) return 1;
        }
        // 一時木だけが収まる最小領域では、保存失敗後も一時木を保持する。
        bool testedAdoptCapacity = false;
        for (std::size_t bytes = 32; bytes <= 8192 && !testedAdoptCapacity; bytes += 32) {
            std::atomic<std::size_t> usage{0};
            BoundedArena limitedArena(bytes, &usage);
            {
                BoundedHistoryCertificateTable limitedTable(limitedArena);
                BoundedCertificateScratch scratch(limitedArena, cert.size(), cert.size() - 1);
                if (!scratch.available()) continue;
                for (std::size_t i = 0; i < cert.size(); ++i) {
                    std::size_t index = 0;
                    if (!scratch.append(cert[i].move, cert[i].children.size(), index) || index != i) return 1;
                }
                for (std::size_t i = 0; i < cert.size(); ++i)
                    for (std::size_t j = 0; j < cert[i].children.size(); ++j)
                        if (!scratch.set_child(i, j, cert[i].children[j])) return 1;
                const auto beforeAdopt = usage.load();
                if (limitedTable.adopt_scratch(root, trace, scratch, 3, 6, 16).status != HistoryCertificateTableStatus::Capacity
                    || !scratch.complete() || limitedTable.size() || usage.load() != beforeAdopt) return 1;
                testedAdoptCapacity = true;
            }
            if (usage.load()) return 1;
        }
        if (!testedAdoptCapacity) return 1;
        const auto treeLimited = materializer.test_three_materialization(cert, cert[1].move, 5, 1024 * 1024);
        const auto memoryLimited = materializer.test_three_materialization(cert, cert[1].move, 6, 0);
        std::atomic<bool> stoppedMaterialization{true};
        const auto stopped = materializer.test_three_materialization(cert, cert[1].move, 6, 1024 * 1024, &stoppedMaterialization);
        auto malformed = cert;
        malformed[1].children[0] = malformed.size();
        const auto invalid = materializer.test_three_materialization(malformed, cert[1].move, 6, 1024 * 1024);
        const auto invalidFlat = materializer.test_three_materialization_view(FlatCertificateTestView(malformed), cert[1].move, 6, 1024 * 1024);
        auto repeatedIndex = cert;
        repeatedIndex[1].children[1] = repeatedIndex[1].children[0];
        const auto repeatedThree = materializer.test_three_materialization(repeatedIndex, cert[1].move, 6, 1024 * 1024);
        // 形状検査用の人工証明。最大4096ノードの最後まで印を付けられることを調べる。
        std::vector<HistoryMateCertificateNode> maxShape(4096);
        maxShape[0].children = {1};
        maxShape[1].move = cert[1].move;
        for (std::size_t i = 2; i < maxShape.size(); i += 2) {
            maxShape[1].children.push_back(i);
            maxShape[i].move = cert[2].move;
            maxShape[i].children = {i + 1};
            maxShape[i + 1].move = cert[3].move;
        }
        const auto maxThree = materializer.test_three_materialization(maxShape, cert[1].move, 4096, 2 * 1024 * 1024);
        auto tooLargeShape = maxShape;
        tooLargeShape.resize(4098);
        const auto tooLargeThree = materializer.test_three_materialization(tooLargeShape, cert[1].move, 4098, 2 * 1024 * 1024);
        if (!installed.installed || !installed.witness_ok || installed.witness.size() != 3 || installed.optimal
            || installed.tree_nodes != 6 || installed.certificate.status != HistoryMateCertificateExportStatus::Complete
            || verifier.run(root, trace, installed.certificate.nodes, 3, 100, 16) != HistoryMateCertificateStatus::Verified
            || !flatThree.installed || flatThree.witness != installed.witness || flatThree.optimal != installed.optimal
            || verifier.run(root, trace, flatThree.certificate.nodes, 3, 100, 16) != HistoryMateCertificateStatus::Verified
            || treeLimited.installed || treeLimited.tree_nodes != 1 || memoryLimited.installed || memoryLimited.tree_nodes != 1
            || stopped.installed || stopped.tree_nodes != 1 || invalid.installed || invalid.tree_nodes != 1
            || invalidFlat.installed || invalidFlat.tree_nodes != 1
            || repeatedThree.installed || repeatedThree.tree_nodes != 1
            || !maxThree.installed || maxThree.tree_nodes != 4096 || tooLargeThree.installed)
            return 1;
#endif // defined(GPS_DFPN_CERTIFICATE_THREE_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
        {
            auto five = std::make_unique<Position>();
            if (five->set("6+Rnl/4pg3/p4S1kp/1pP1S1pp1/9/4L4/PPN1gPP1P/2K1S+r2L/L8 w 2BG2N2Pgs4p 110")) return 1;
            std::vector<ExactHistoryPosition> fiveTrace{ExactHistoryPosition(*five)};
            HistoryDfpnPrototype source;
            HistoryMateCertificateExport proof;
            proof.max_nodes = 4096;
            auto solved = source.run(*five, fiveTrace, 5, 1000000, 100000, 0, nullptr, false, false,
                                     std::numeric_limits<std::size_t>::max(), nullptr, nullptr, &proof);
            if (solved.status != HistoryDfpnStatus::Mate || proof.status != HistoryMateCertificateExportStatus::Complete
                || verifier.run(*five, fiveTrace, proof.nodes, 5, 100000, 16) != HistoryMateCertificateStatus::Verified
                || verifier.mate_bound() != 5 || proof.nodes.size() < 2) return 1;
            const auto count = proof.nodes.size();
            const auto move = proof.nodes[proof.nodes[0].children[0]].move;
            {
                BoundedArena fiveArena(1024 * 1024);
                BoundedHistoryCertificateTable fiveTable(fiveArena, 16);
                const FlatCertificateTestView fiveView(proof.nodes);
                if (fiveTable.store_view(*five, fiveTrace, fiveView, 5, 100000, 16).status
                        != HistoryCertificateTableStatus::Stored) return 1;
                std::vector<HistoryMateCertificateNode> fiveCopy;
                const auto hit = fiveTable.probe(*five, fiveTrace, 5, 100000, 16, nullptr, &fiveCopy);
                if (hit.status != HistoryCertificateTableStatus::Hit || hit.proven_move != move || hit.mate_bound != 5
                    || verifier.run(*five, fiveTrace, fiveCopy, 5, 100000, 16) != HistoryMateCertificateStatus::Verified)
                    return 1;
            }
            HistoryDfpnPrototype fiveMaterializer;
            const auto ok = fiveMaterializer.test_five_materialization(proof.nodes, move, count, 1024 * 1024);
            const auto flatFive = fiveMaterializer.test_five_materialization_view(FlatCertificateTestView(proof.nodes), move, count, 1024 * 1024);
            const auto treeLimit = fiveMaterializer.test_five_materialization(proof.nodes, move, count - 1, 1024 * 1024);
            const auto memoryLimit = fiveMaterializer.test_five_materialization(proof.nodes, move, count, 0);
            std::atomic<bool> stopFive{true};
            const auto stoppedFive = fiveMaterializer.test_five_materialization(proof.nodes, move, count, 1024 * 1024, &stopFive);
            auto bad = proof.nodes;
            bad[0].children[0] = bad.size();
            const auto invalidFive = fiveMaterializer.test_five_materialization(bad, move, count, 1024 * 1024);
            const auto invalidFlatFive = fiveMaterializer.test_five_materialization_view(FlatCertificateTestView(bad), move, count, 1024 * 1024);
            const auto repeatedFive = fiveMaterializer.test_five_materialization(repeatedIndex, cert[1].move, 6, 1024 * 1024);
            const auto maxFive = fiveMaterializer.test_five_materialization(maxShape, cert[1].move, 4096, 2 * 1024 * 1024);
            const auto tooLargeFive = fiveMaterializer.test_five_materialization(tooLargeShape, cert[1].move, 4098, 2 * 1024 * 1024);
            if (!ok.installed || !ok.witness_ok || ok.witness.size() != 5 || ok.optimal || ok.tree_nodes != count
                || ok.certificate.status != HistoryMateCertificateExportStatus::Complete
                || verifier.run(*five, fiveTrace, ok.certificate.nodes, 5, 100000, 16) != HistoryMateCertificateStatus::Verified
                || verifier.mate_bound() != 5 || !flatFive.installed || flatFive.witness != ok.witness || flatFive.optimal != ok.optimal
                || verifier.run(*five, fiveTrace, flatFive.certificate.nodes, 5, 100000, 16) != HistoryMateCertificateStatus::Verified
                || treeLimit.installed || treeLimit.tree_nodes != 1
                || memoryLimit.installed || memoryLimit.tree_nodes != 1 || stoppedFive.installed || stoppedFive.tree_nodes != 1
                || invalidFive.installed || invalidFive.tree_nodes != 1
                || invalidFlatFive.installed || invalidFlatFive.tree_nodes != 1
                || repeatedFive.installed || repeatedFive.tree_nodes != 1
                || !maxFive.installed || maxFive.tree_nodes != 4096 || tooLargeFive.installed) return 1;
        }
#endif // defined(GPS_DFPN_CERTIFICATE_FIVE_STUDY)
        HistoryDfpnPrototype prototype;
        HistoryMateCertificateExport captured;
        captured.max_nodes = 1000;
        const auto runCapture = [&] {
            return prototype.run(root, trace, 3, 100000, 100000, 16, nullptr, false, false,
                                 std::numeric_limits<std::size_t>::max(), nullptr, nullptr, &captured);
        };
        const auto proved = runCapture();
        const auto capturedSize = captured.nodes.size();
        if (proved.status != HistoryDfpnStatus::Mate || captured.status != HistoryMateCertificateExportStatus::Complete
            || capturedSize < 2 || verifier.run(root, trace, captured.nodes, 3, 1000, 16) != HistoryMateCertificateStatus::Verified)
            return 1;
        captured.max_nodes = capturedSize - 1;
        const auto limited = runCapture();
        if (limited.status != HistoryDfpnStatus::Mate || limited.witness != proved.witness
            || captured.status != HistoryMateCertificateExportStatus::NodeLimit || !captured.nodes.empty()) return 1;
        captured.max_nodes = capturedSize;
        const auto boundary = runCapture();
        if (boundary.status != HistoryDfpnStatus::Mate || captured.status != HistoryMateCertificateExportStatus::Complete
            || captured.nodes.size() != capturedSize) return 1;
        std::atomic<bool> stoppedExport{true};
        const auto stoppedBeforeSearch = prototype.run(
            root, trace, 3, 100000, 100000, 16, &stoppedExport, false, false,
            std::numeric_limits<std::size_t>::max(), nullptr, nullptr, &captured);
        if (stoppedBeforeSearch.status != HistoryDfpnStatus::Stopped
            || captured.status != HistoryMateCertificateExportStatus::NotAvailable || !captured.nodes.empty()
            || runCapture().status != HistoryDfpnStatus::Mate
            || captured.status != HistoryMateCertificateExportStatus::Complete) return 1;
        std::atomic<bool> stopAtWitness{false};
        const auto stopAfterWitness = [](void* context) {
            static_cast<std::atomic<bool>*>(context)->store(true, std::memory_order_relaxed);
        };
        const auto stoppedAfterProof = prototype.run(
            root, trace, 3, 100000, 100000, 16, &stopAtWitness, false, false,
            std::numeric_limits<std::size_t>::max(), stopAfterWitness, &stopAtWitness, &captured);
        if (stoppedAfterProof.status != HistoryDfpnStatus::Mate || stoppedAfterProof.witness != proved.witness
            || captured.status != HistoryMateCertificateExportStatus::NotAvailable || !captured.nodes.empty()
            || runCapture().status != HistoryDfpnStatus::Mate
            || captured.status != HistoryMateCertificateExportStatus::Complete) return 1;
        cert[1].children.pop_back();
        if (verify(100) != HistoryMateCertificateStatus::Invalid) return 1;
        cert[1].children = {2, 2};
        if (verify(100) != HistoryMateCertificateStatus::Invalid) return 1;
        cert[1].children = {2, cert.size()};
        if (verify(100) != HistoryMateCertificateStatus::Invalid) return 1;
        cert[1].children = {2, 4};
        const Move savedAttack = cert[1].move;
        cert[1].move = Move::none();
        if (verify(100) != HistoryMateCertificateStatus::Invalid) return 1;
        cert[1].move = savedAttack;
        auto invalidTrace = trace;
        invalidTrace.back().checked = !invalidTrace.back().checked;
        if (verifier.run(root, invalidTrace, cert, 3, 100, 16) != HistoryMateCertificateStatus::HistoryUnsupported
            || verify(100) != HistoryMateCertificateStatus::Verified) return 1;
        HistoryCertificateTable repeatedRoot(1, 1000, 1000);
        const auto cached = repeatedRoot.store(root, trace, captured.nodes, 3, 1000, 16);
        if (cached.status != HistoryCertificateTableStatus::Stored) return 1;
        const char* cycle[] = {"4b5a", "6f5e", "5a4b", "5e6f"};
        for (int i = 0; i < 12; ++i) {
            const Move move = USIEngine::to_move(root, cycle[i % 4]);
            if (!move.is_ok() || !root.legal(move)) return 1;
            root.do_move(move);
            trace.emplace_back(root);
            if (i == 7 && (verify(100) != HistoryMateCertificateStatus::Verified
                || verifier.run(root, trace, captured.nodes, 3, 1000, 16) != HistoryMateCertificateStatus::Verified
                || repeatedRoot.probe(root, trace, 3, 1000, 16).status != HistoryCertificateTableStatus::Hit)) return 1;
        }
        if (verify(100) != HistoryMateCertificateStatus::Cycle
            || repeatedRoot.probe(root, trace, 3, 1000, 16).status != HistoryCertificateTableStatus::Rejected) return 1;
        std::atomic<bool> stop{true};
        if (verifier.run(root, trace, cert, 3, 100, 16, &stop) != HistoryMateCertificateStatus::Stopped) return 1;
    }
    {
        ConfigProbeSolver probe;
        Mate::Dfpn::MateConfig config;
        config.max_nodes = 123;
        config.max_depth = 5;
        config.max_game_ply = position.game_ply() + 2;
        probe.set_config(config);
        if (probe.mate_dfpn(position) != Move::null() || probe.seen_nodes != 123
            || probe.horizon != position.game_ply() + 2 || probe.config_error()) {
            std::cerr << "mate config did not apply node and depth limits\n";
            return 1;
        }
        config.max_game_ply = 0;
        probe.set_config(config);
        if (probe.mate_dfpn(position) != Move::null() || probe.horizon != position.game_ply() + 4) return 1;
        config.max_depth = 0;
        probe.set_config(config);
        if (probe.mate_dfpn(position) != Move::null() || probe.horizon != 0) return 1;
        config.goal = Mate::Dfpn::MateGoal::OptimalLine;
        probe.set_config(config);
        if (probe.mate_dfpn(position) != Move::none() || !probe.config_error()) return 1;
        config.goal = Mate::Dfpn::MateGoal::AnyMate;
        config.max_time_ms = 5;
        probe.wait_for_stop = true;
        probe.set_config(config);
        if (probe.mate_dfpn(position) != Move::none() || !probe.config_error()) {
            std::cerr << "timed mate config did not stop safely\n";
            return 1;
        }
        probe.dfpn_stop(false);
        // 制限時間に達して停止しても、証明済みとして返された初手は失わない。
        config.goal = Mate::Dfpn::MateGoal::PreferShort;
        probe.set_config(config);
        probe.result = *MoveList<LEGAL_ALL>(position).begin();
        if (probe.mate_dfpn(position) != probe.result || probe.config_error()) {
            std::cerr << "timed mate config discarded a proven move\n";
            return 1;
        }
        probe.dfpn_stop(false);
        probe.result = Move::null();
        probe.wait_for_stop = false;
        config.max_time_ms = 0;
        config.goal = Mate::Dfpn::MateGoal::AnyMate;
        probe.set_config(config);
        if (probe.mate_dfpn(position) != Move::null() || probe.config_error()) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        // 同じ局面でも、初手が連続王手となる履歴では証明を再利用できない。
        auto historical = std::make_unique<Position>();
        if (historical->set("l+B1g1ks1l/1+P2g4/p3ppng1/3p1b2p/9/2p5P/PG1P5/5+r1K1/LN6L b R2SN3Psn5p 85")) return 1;
        std::vector<ExactHistoryPosition> trace{ExactHistoryPosition(*historical)};
        for (const char* token : {"2h2g", "4h5g", "2g2h", "5g4h", "2h2g", "4h5g",
                                  "2g2h", "5g4h", "2h2g", "4h5g", "2g2h"}) {
            const Move move = USIEngine::to_move(*historical, token);
            if (!move.is_ok() || !historical->legal(move)) return 1;
            historical->do_move(move);
            trace.emplace_back(*historical);
        }
        auto fresh = std::make_unique<Position>();
        if (fresh->set(historical->sfen())) return 1;
        const std::string rootSfen = fresh->sfen();
        const char* tree =
#include "data/gps_history_certificate.inc"
        ;
        std::istringstream input(tree);
        std::vector<HistoryMateCertificateNode> cert(1);
        std::vector<std::size_t> parents{0};
        std::size_t parent;
        std::string token;
        while (input >> parent >> token) {
            if (parent >= cert.size()) return 1;
            std::vector<Move> path;
            for (auto index = parent; index; index = parents[index]) path.push_back(cert[index].move);
            for (auto it = path.rbegin(); it != path.rend(); ++it) fresh->do_move(*it);
            const Move move = USIEngine::to_move(*fresh, token);
            if (!move.is_ok() || !fresh->legal(move)) return 1;
            for (Move old : path) fresh->undo_move(old);
            cert[parent].children.push_back(cert.size());
            cert.push_back({move, {}});
            parents.push_back(parent);
        }
        HistoryMateCertificateVerifier verifier;
        const std::vector<ExactHistoryPosition> freshTrace{ExactHistoryPosition(*fresh)};
        if (fresh->sfen() != rootSfen || cert.size() != 90
            || verifier.run(*fresh, freshTrace, cert, 7, 89, 32) != HistoryMateCertificateStatus::NodeLimit
            || fresh->sfen() != rootSfen
            || verifier.run(*fresh, freshTrace, cert, 7, 90, 32) != HistoryMateCertificateStatus::Verified
            || verifier.mate_bound() != 7
            || verifier.run(*historical, trace, cert, 7, 1000, 32) != HistoryMateCertificateStatus::Cycle
            || verifier.mate_bound() != -1
            || fresh->sfen() != rootSfen || historical->sfen() != rootSfen) {
            std::cerr << "history-sensitive certificate validation failed\n"; return 1;
        }
        HistorySearchContext sharedHistory(0, 0);
        if (sharedHistory.start(*historical, trace, historical->side_to_move(), 32, 7) != HistoryStatus::Ready) return 1;
        const auto pathSize = sharedHistory.path_size();
        const auto beforeFourfold = sharedHistory.last_fourfold_check();
        const auto view = HistoryMateCertificateVectorView{cert};
        if (verifier.run_view_in_context(*historical, sharedHistory, view, 7, 1000) != HistoryMateCertificateStatus::Cycle
            || sharedHistory.path_size() != pathSize || sharedHistory.last_fourfold_check() != beforeFourfold
            || !sharedHistory.can_verify_certificate(*historical, 7) || historical->sfen() != rootSfen) return 1;
        HistoryDfpnPrototype prototype;
        HistoryMateCertificateExport captured;
        captured.max_nodes = 10000;
        const auto result = prototype.run(*fresh, freshTrace, 7, 1000000, 100000, 32, nullptr, false, false,
                                          std::numeric_limits<std::size_t>::max(), nullptr, nullptr, &captured);
        if (result.status != HistoryDfpnStatus::Mate || captured.status != HistoryMateCertificateExportStatus::Complete
            || captured.nodes.empty() || captured.nodes[0].children.size() != 1
            || captured.nodes[0].children[0] >= captured.nodes.size()
            || captured.nodes[captured.nodes[0].children[0]].move != USIEngine::to_move(*fresh, "5g4h")
            || verifier.run(*fresh, freshTrace, captured.nodes, 7, 10000, 32) != HistoryMateCertificateStatus::Verified
            || verifier.run(*historical, trace, captured.nodes, 7, 10000, 32) != HistoryMateCertificateStatus::Cycle
            || fresh->sfen() != rootSfen || historical->sfen() != rootSfen) {
            std::cerr << "exported certificate was not safely revalidated\n"; return 1;
        }
        // 同じ局面でも履歴が違えば、制限付き表も現在の履歴で証明を再検証する。
        std::atomic<std::size_t> boundedUsage{0};
        BoundedArena boundedArena(128 * 1024, &boundedUsage);
        {
            BoundedHistoryCertificateTable bounded(boundedArena);
            int callbackCount = 0;
            const auto callback = [&](const auto&, int) { ++callbackCount; };
            if (bounded.store(*fresh, freshTrace, cert, 7, 90, 32).status != HistoryCertificateTableStatus::Stored
                || bounded.probe_verified(*historical, trace, 7, 1000, 32, nullptr, callback).status != HistoryCertificateTableStatus::Rejected
                || callbackCount
                || bounded.probe(*historical, trace, 7, 1000, 32).status != HistoryCertificateTableStatus::Rejected
                || bounded.probe(*fresh, freshTrace, 7, 90, 32).status != HistoryCertificateTableStatus::Hit
                || bounded.probe(*fresh, freshTrace, 7, 89, 32).status != HistoryCertificateTableStatus::NodeLimit
                || fresh->sfen() != rootSfen || historical->sfen() != rootSfen) return 1;
#if defined(GPS_DFPN_CERTIFICATE_STUDY)
            if (bounded.probe_verified(*historical, sharedHistory.study_history(), 7, 1000, 32, nullptr,
                                       callback, &sharedHistory).status != HistoryCertificateTableStatus::Rejected
                || bounded.store(*historical, sharedHistory.study_history(), cert, 7, 1000, 32, nullptr,
                                 &sharedHistory).status != HistoryCertificateTableStatus::Rejected
                || bounded.size() != 1 || callbackCount || sharedHistory.path_size() != pathSize
                || sharedHistory.last_fourfold_check() != beforeFourfold) return 1;
#endif // defined(GPS_DFPN_CERTIFICATE_STUDY)
        }
        if (boundedUsage.load()) return 1;
        HistoryCertificateTable table(2, 180, 178);
        const Move expected = USIEngine::to_move(*fresh, "5g4h");
        if (table.store(*fresh, freshTrace, cert, 7, 89, 32).status != HistoryCertificateTableStatus::NodeLimit
            || table.size() != 0) return 1;
        const auto stored = table.store(*fresh, freshTrace, cert, 7, 90, 32);
        if (stored.status != HistoryCertificateTableStatus::Stored || stored.proven_move != expected
            || stored.mate_in_one || stored.mate_bound != 7 || stored.verification_nodes != 90 || table.size() != 1 || table.certificate_nodes() != 90
            || table.certificate_edges() != 89) return 1;
        auto historicalResult = table.probe(*historical, trace, 7, 1000, 32);
        if (historicalResult.status != HistoryCertificateTableStatus::Rejected
            || historicalResult.proven_move != Move::none() || historicalResult.mate_bound != -1) return 1;
        if (table.probe(*fresh, freshTrace, 7, 89, 32).status != HistoryCertificateTableStatus::NodeLimit
            || table.probe(*fresh, freshTrace, 5, 90, 32).status != HistoryCertificateTableStatus::Rejected) return 1;
        auto invalidFreshTrace = freshTrace;
        invalidFreshTrace.back().checked = !invalidFreshTrace.back().checked;
        const std::vector<ExactHistoryPosition> otherTrace{ExactHistoryPosition(position)};
        if (table.probe(*fresh, invalidFreshTrace, 7, 90, 32).status != HistoryCertificateTableStatus::Rejected
            || table.probe(position, otherTrace, 7, 90, 32).status != HistoryCertificateTableStatus::Miss) return 1;
        // 保存側の変更が表内の証明書に影響しないことも確認する。
        const Move saved = cert[1].move;
        cert[1].move = Move::none();
        std::vector<HistoryMateCertificateNode> copied;
        const auto hit = table.probe(*fresh, freshTrace, 7, 90, 32, nullptr, &copied);
        if (hit.status != HistoryCertificateTableStatus::Hit || hit.proven_move != expected
            || hit.mate_bound != 7 || hit.verification_nodes != 90 || copied.size() != 90) return 1;
        if (table.probe(*fresh, freshTrace, 7, 89, 32, nullptr, &copied).status != HistoryCertificateTableStatus::NodeLimit
            || !copied.empty()) return 1;
        if (table.probe(*fresh, freshTrace, 7, 90, 32, nullptr, &copied).status != HistoryCertificateTableStatus::Hit
            || copied.size() != 90) return 1;
        if (table.probe(*historical, trace, 7, 1000, 32, nullptr, &copied).status != HistoryCertificateTableStatus::Rejected
            || !copied.empty()) return 1;
        cert[1].move = saved;
        if (table.store(*fresh, freshTrace, cert, 7, 90, 32).status != HistoryCertificateTableStatus::Stored
            || table.store(*fresh, freshTrace, cert, 7, 90, 32).status != HistoryCertificateTableStatus::Capacity)
            return 1;
        if (table.probe(*historical, trace, 7, 1, 32).status != HistoryCertificateTableStatus::NodeLimit
            || table.probe(*historical, trace, 7, 2, 32).status != HistoryCertificateTableStatus::Rejected) return 1;
        HistoryMateCertificateExport alternative;
        alternative.max_nodes = 10000;
        const auto historicalProof = prototype.run(
            *historical, trace, 17, 100000, 300000, 32, nullptr, false, true,
            std::numeric_limits<std::size_t>::max(), nullptr, nullptr, &alternative);
        if (historicalProof.status != HistoryDfpnStatus::Mate
            || alternative.status != HistoryMateCertificateExportStatus::Complete) return 1;
        HistoryCertificateTable alternatives(2, 20000, 20000);
        if (alternatives.store(*fresh, freshTrace, cert, 7, 10000, 32).status != HistoryCertificateTableStatus::Stored
            || alternatives.store(*historical, trace, alternative.nodes, 17, 10000, 32).status != HistoryCertificateTableStatus::Stored)
            return 1;
        const auto alternateHit = alternatives.probe(*historical, trace, 17, 10000, 32);
        if (alternateHit.status != HistoryCertificateTableStatus::Hit || !alternateHit.proven_move.is_ok()
            || alternateHit.proven_move == expected || alternateHit.verification_nodes <= 1) return 1;
        // 1バケットに両候補を保存し、履歴で先の証明が拒否されても次を調べる。
        std::atomic<std::size_t> indexUsage{0};
        BoundedArena indexArena(1024 * 1024, &indexUsage);
        {
            BoundedHistoryCertificateTable indexed(indexArena, 1);
            if (indexed.store(*fresh, freshTrace, cert, 7, 10000, 32).status != HistoryCertificateTableStatus::Stored
                || !indexed.indexed() || !indexed.contains_key(static_cast<u64>(fresh->key()))
                || indexed.store(*historical, trace, alternative.nodes, 17, 10000, 32).status != HistoryCertificateTableStatus::Stored)
                return 1;
            const auto boundedHit = indexed.probe(*historical, trace, 17, 10000, 32);
            if (boundedHit.status != HistoryCertificateTableStatus::Hit || boundedHit.proven_move != alternateHit.proven_move
                || boundedHit.verification_nodes != alternateHit.verification_nodes
                || indexed.contains_key(static_cast<u64>(fresh->key()) ^ 1)) return 1;
            indexed.clear();
            if (indexUsage.load() || indexed.indexed() || indexed.size()) return 1;
        }
        if (indexUsage.load()) return 1;
        HistoryCertificateTable nodeLimited(1, 89, 89), edgeLimited(1, 90, 88), rejected(1, 90, 89);
        if (nodeLimited.store(*fresh, freshTrace, cert, 7, 90, 32).status != HistoryCertificateTableStatus::Capacity
            || edgeLimited.store(*fresh, freshTrace, cert, 7, 90, 32).status != HistoryCertificateTableStatus::Capacity
            || rejected.store(*historical, trace, cert, 7, 90, 32).status != HistoryCertificateTableStatus::Rejected
            || rejected.size() != 0) return 1;
        std::atomic<bool> stopped{true};
        if (table.probe(*fresh, freshTrace, 7, 90, 32, &stopped).status != HistoryCertificateTableStatus::Stopped)
            return 1;
        table.clear();
        if (table.size() || table.certificate_nodes() || table.certificate_edges()
            || table.probe(*fresh, freshTrace, 7, 90, 32).status != HistoryCertificateTableStatus::Miss
            || fresh->sfen() != rootSfen || historical->sfen() != rootSfen) return 1;
    }
    solver.dfpn_stop(true);
    solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::None);
    solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::Node64bit);
    solver.alloc(8);
    solver.mate_dfpn(position, 100000);
    if (solver.get_nodes_searched() > 1) {
        std::cerr << "solver continued searching after a stopped type change: " << solver.get_nodes_searched() << '\n';
        return 1;
    }
    solver.dfpn_stop(false);
    solver.mate_dfpn(position, 100000);
    if (solver.get_nodes_searched() <= 1) {
        std::cerr << "solver did not resume searching\n";
        return 1;
    }
    solver.dfpn_stop(true);
    solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::GpsPreciseExperimental);
    solver.alloc(8);
    solver.mate_dfpn(position, 100000);
    if (solver.get_nodes_searched() > 1) {
        std::cerr << "GPS solver did not inherit stopped state\n";
        return 1;
    }
    solver.dfpn_stop(false);
    solver.mate_dfpn(position, 100000);
    if (solver.get_nodes_searched() <= 1) {
        std::cerr << "GPS solver did not resume searching\n";
        return 1;
    }

    // 実際に探索が進んでから別スレッドで停止する。
    solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::Node64bit);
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
    {
        using namespace Mate::GpsDfpn;
        auto root = std::make_unique<Position>();
        std::vector<ExactHistoryPosition> trace;
        const auto prepare = [&](std::size_t limit, std::size_t future, const std::atomic<bool>* stop = nullptr) {
            return first.prepare_startpos_history(*root, limit, future, trace, stop);
        };
        auto unsupported = first.run_startpos_history_proof(1, 100, 64);
        if (unsupported.history != ReplayHistoryStatus::UnsupportedOrigin
            || unsupported.line.status != ProofLineStatus::HistoryUnsupported || unsupported.nodes != 0) {
            std::cerr << "unsupported history reached proof search\n";
            return 1;
        }
        if (prepare(64, 5) != ReplayHistoryStatus::UnsupportedOrigin || !trace.empty()
            || positionCommand(firstEngine, "startpos moves 7g7f 3c3d")
            || prepare(64, 5) != ReplayHistoryStatus::Complete || trace.size() != 3
            || root->rep_window() != 2 || root->side_to_move() != BLACK
            || prepare(1, 5) != ReplayHistoryStatus::Limit || !trace.empty()
            || prepare(64, Position::MAX_HIST) != ReplayHistoryStatus::CopyFailure || !trace.empty()) {
            std::cerr << "could not prepare startpos history\n";
            return 1;
        }
        std::atomic<std::uint64_t> progress{999};
        const auto limited = first.run_startpos_history_proof(1, 0, 64, nullptr, &progress);
        const auto limitedProgress = progress.load();
        const auto checked = first.run_startpos_history_proof(1, 1000, 64, nullptr, &progress);
        const auto checkedProgress = progress.load();
        const auto tooDeep = first.run_startpos_history_proof(-1, 1000, 64);
        if (limited.history != ReplayHistoryStatus::Complete || limited.line.status != ProofLineStatus::NodeLimit
            || limited.nodes != 0 || limitedProgress != 0 || checked.history != ReplayHistoryStatus::Complete
            || checked.line.status != ProofLineStatus::MissingProof || checked.nodes == 0
            || checkedProgress != checked.nodes || !checked.line.moves.empty()
            || tooDeep.line.status != ProofLineStatus::PlyLimit) {
            std::cerr << "history proof search did not respect limits\n";
            return 1;
        }
        std::atomic<bool> stopped{true};
        if (positionCommand(firstEngine, "startpos moves 2g2f 8c8d 2h2g 8b8c 2g2h 8c8b "
                                         "2h2g 8b8c 2g2h 8c8b 7g7f 3c3d 6g6f 4c4d "
                                         "5g5f 5c5d 4g4f 6c6d 3g3f 7c7d 1g1f 1c1d")
            || prepare(64, 5) != ReplayHistoryStatus::Complete || trace.size() != 23
            || root->rep_window() != 22
            || prepare(64, 5, &stopped) != ReplayHistoryStatus::Stopped || !trace.empty()
            || positionCommand(firstEngine, "startpos moves pass")
            || prepare(64, 5) != ReplayHistoryStatus::InvalidMove || !trace.empty()
            || positionCommand(firstEngine, "startpos moves 2g2f 8c8d 2h2g 8b8c 2g2h 8c8b "
                                            "2h2g 8b8c 2g2h 8c8b 2h2g 8b8c 2g2h 8c8b")
            || prepare(64, 5) != ReplayHistoryStatus::Fourfold || !trace.empty()) {
            std::cerr << "invalid startpos history was accepted\n";
            return 1;
        }
        const auto repeated = first.run_startpos_history_proof(5, 1000, 64);
        if (repeated.history != ReplayHistoryStatus::Fourfold
            || repeated.line.status != ProofLineStatus::HistoryUnsupported || repeated.nodes != 0) {
            std::cerr << "fourfold history reached proof search\n";
            return 1;
        }
        // Floodgate 2026-10-11の82手目から合法手P*3bを指した局面。
        // cshogiで詰手の合法性・王手・全応手なしを確認した。
        const std::string floodgatePrefix = "startpos moves 2g2f 3c3d 7g7f 4c4d 3i4h 3a3b 7i7h 3b4c "
                                        "2f2e 2b3c 3g3f 9c9d 4i5h 9d9e 5i6h 8b4b 5g5f 5a6b "
                                        "6h7i 4a5b 4h5g 7a7b 8g8f 4b3b 7h8g 6c6d 6i7h 7c7d "
                                        "8h7g 8c8d 6g6f 3c5a 2h3h 3b2b 3h2h 2b3b 5g4f 4d4e "
                                        "4f3g 3d3e 3f3e 3b3e 7i8h 5a1e 2h3h 3e2e P*2f 2e3e "
                                        "5h6g 3e3b 6f6e 1e3c 6e6d 3c7g+ 8i7g 4e4f 4g4f B*4g "
                                        "3h3i P*6f 6g6f 4g2i+ 3i2i 3b3g+ B*8b N*5d B*5e 3g3h "
                                        "2i6i S*5h 6i6h 5d6f 6h6f G*6g 5e1a+ 6b5a 8b9a+ 6g6f "
                                        "1a6f R*6i L*3i 3h4i";
        // 線形走査と索引の境界を、同じインスタンスを再初期化して行き来する。
        ExactRepetitionHistory boundaryPath;
        for (const int length : {63, 64, 63}) {
            std::istringstream moves(floodgatePrefix);
            std::string word, prefix, next;
            moves >> word >> word;  // startpos moves
            for (int i = 0; i < length; ++i) {
                moves >> word;
                prefix += " " + word;
            }
            moves >> next;
            if (positionCommand(firstEngine, "startpos moves" + prefix)
                || prepare(128, 5) != ReplayHistoryStatus::Complete
                || boundaryPath.start(*root, trace, 128, 5) != HistoryStatus::Ready) return 1;
            const auto move = USIEngine::to_move(*root, next);
            if (!move.is_ok()) return 1;
            root->do_move(move);
            const auto expected = std::count(trace.begin(), trace.end(), ExactHistoryPosition(*root)) >= 3
                                    ? HistoryStatus::Fourfold : HistoryStatus::Ready;
            const auto actual = boundaryPath.enter(*root);
            if (actual != expected || (actual == HistoryStatus::Ready && !boundaryPath.leave())) return 1;
            root->undo_move(move);
            if (boundaryPath.positions().size() != trace.size()) return 1;
        }
        if (positionCommand(firstEngine, floodgatePrefix + " P*3b")) {
            std::cerr << "could not replay Floodgate game\n";
            return 1;
        }
        const auto mate = first.run_startpos_history_proof(1, 100000, 128);
        if (mate.history != ReplayHistoryStatus::Complete || mate.line.status != ProofLineStatus::Complete
            || mate.line.moves.size() != 1 || mate.nodes == 0) {
            std::cerr << "startpos history proof missed one-ply mate: history=" << int(mate.history)
                      << " proof=" << int(mate.line.status) << " nodes=" << mate.nodes << '\n';
            return 1;
        }
        if (positionCommand(firstEngine, floodgatePrefix + " 7h7i")) return 1;
        const auto tooShallow = first.run_startpos_history_proof(1, 100000, 128);
        const auto mate3 = first.run_startpos_history_proof(3, 100000, 128);
        if (tooShallow.history != ReplayHistoryStatus::Complete
            || tooShallow.line.status != ProofLineStatus::MissingProof || !tooShallow.line.moves.empty()
            || mate3.history != ReplayHistoryStatus::Complete || mate3.line.status != ProofLineStatus::Complete
            || mate3.line.moves.size() != 3 || mate3.nodes == 0) {
            std::cerr << "startpos history proof missed three-ply mate\n";
            return 1;
        }
        std::cout << "GPS_HISTORY_INPUT " << floodgatePrefix.substr(std::string("startpos moves ").size())
                  << " 7h7i\n";
        std::cout << "GPS_HISTORY_THREE" << USIEngine::move(mate3.line.moves) << '\n';
        const auto prefix80 = floodgatePrefix.substr(0, floodgatePrefix.rfind(" L*3i 3h4i"));
        if (positionCommand(firstEngine, prefix80 + " 7h7i")) return 1;
        const auto budget5 = first.run_startpos_history_proof(5, 1, 128);
        const auto shallow5 = first.run_startpos_history_proof(3, 100000, 128);
        const auto mate5 = first.run_startpos_history_proof(5, 1000000, 128, nullptr, &progress);
        const auto mate5Progress = progress.load();
        const auto stopped5 = first.run_startpos_history_proof(5, 1000000, 128, &stopped, &progress);
        if (budget5.history != ReplayHistoryStatus::Complete || budget5.line.status != ProofLineStatus::NodeLimit
            || budget5.nodes != 1 || !budget5.line.moves.empty()
            || shallow5.history != ReplayHistoryStatus::Complete || shallow5.line.status != ProofLineStatus::MissingProof
            || !shallow5.line.moves.empty() || mate5.history != ReplayHistoryStatus::Complete
            || mate5.line.status != ProofLineStatus::Complete || mate5.line.moves.size() != 5
            || mate5Progress != mate5.nodes || mate5Progress == 0
            || stopped5.history != ReplayHistoryStatus::Stopped || stopped5.nodes != 0
            || progress.load() != 0
            || !stopped5.line.moves.empty()) {
            std::cerr << "startpos history proof missed five-ply mate or ignored limits\n";
            return 1;
        }
        HistoryProofSolver adapter;
        first.configure_history_solver(adapter);
        if (prepare(128, 5) != ReplayHistoryStatus::Complete) return 1;
        Mate::Dfpn::MateDfpnSolverInterface& solverInterface = adapter;
        solverInterface.alloc(8);
        const auto shortMove = solverInterface.mate_dfpn(*root, 1);
        if (shortMove != Move::none() || solverInterface.get_nodes_searched() != 1
            || !solverInterface.get_pv().empty() || !solverInterface.incomplete_reason()) {
            std::cerr << "history solver node limit handling failed\n";
            return 1;
        }
        const auto solved = solverInterface.mate_dfpn(*root, 0);
        if (solved != mate5.line.moves.front() || solverInterface.get_pv() != mate5.line.moves
            || solverInterface.get_current_pv() != mate5.line.moves || solverInterface.get_mate_ply() != 5
            || solverInterface.get_nodes_searched() == 0 || solverInterface.incomplete_reason()) {
            std::cerr << "history solver proof result failed\n";
            return 1;
        }
        solverInterface.dfpn_stop(true);
        if (solverInterface.mate_dfpn(*root, 0) != Move::none() || solverInterface.get_nodes_searched() != 0
            || !solverInterface.get_pv().empty() || !solverInterface.get_current_pv().empty()) {
            std::cerr << "history solver stop handling failed\n";
            return 1;
        }
        solverInterface.dfpn_stop(false);
        Mate::Dfpn::MateConfig mateConfig;
        mateConfig.max_nodes = 1000000;
        mateConfig.max_depth = 5;
        mateConfig.goal = Mate::Dfpn::MateGoal::AnyMate;
        solverInterface.set_config(mateConfig);
        const auto anyMove = solverInterface.mate_dfpn(*root);
        const auto anyNodes = solverInterface.get_nodes_searched();
        if (!anyMove.is_ok() || solverInterface.get_pv().empty() || !anyNodes) {
            std::cerr << "mate config any-mate search failed\n";
            return 1;
        }
        mateConfig.max_nodes = anyNodes;
        mateConfig.goal = Mate::Dfpn::MateGoal::PreferShort;
        solverInterface.set_config(mateConfig);
        const auto preferredMove = solverInterface.mate_dfpn(*root);
        if (!preferredMove.is_ok() || solverInterface.get_pv().empty() || solverInterface.get_nodes_searched() > anyNodes) {
            std::cerr << "mate config did not retain a proven move\n";
            return 1;
        }
        const auto preferredPv = solverInterface.get_pv();
        mateConfig.goal = Mate::Dfpn::MateGoal::OptimalLine;
        solverInterface.set_config(mateConfig);
        const auto optimalAtBoundary = solverInterface.mate_dfpn(*root);
        if (optimalAtBoundary == Move::none())
            std::cout << "GPS_HISTORY_PREFER_INPUT " << prefix80.substr(std::string("startpos moves ").size()) << " 7h7i\n"
                      << "GPS_HISTORY_PREFER_LINE" << USIEngine::move(preferredPv) << '\n';
        mateConfig.max_nodes = 1000000;
        solverInterface.set_config(mateConfig);
        if (!solverInterface.mate_dfpn(*root).is_ok() || solverInterface.get_pv().size() != 5) {
            std::cerr << "mate config optimal-line search failed\n";
            return 1;
        }
        adapter.set_guided(true);
        solverInterface.alloc(8);
        if (solverInterface.mate_dfpn(*root, 1) != Move::none() || solverInterface.get_nodes_searched() > 1
            || !solverInterface.get_pv().empty() || !solverInterface.incomplete_reason()) {
            std::cerr << "guided history solver ignored its shared node limit\n";
            return 1;
        }
        const auto guidedMove = solverInterface.mate_dfpn(*root, 1000000);
        if (!guidedMove.is_ok() || solverInterface.get_pv().size() != 5 || solverInterface.get_pv().front() != guidedMove
            || solverInterface.get_nodes_searched() == 0 || solverInterface.get_nodes_searched() > 1000000
            || solverInterface.incomplete_reason()) {
            std::cerr << "guided history solver proof failed\n";
            return 1;
        }
        solverInterface.dfpn_stop(true);
        if (solverInterface.mate_dfpn(*root, 1000000) != Move::none() || solverInterface.get_nodes_searched() != 0
            || !solverInterface.get_pv().empty()) {
            std::cerr << "guided history solver did not reset after stop\n";
            return 1;
        }
        solverInterface.dfpn_stop(false);
        solverInterface.set_max_game_ply(root->game_ply() - 1);
        if (solverInterface.mate_dfpn(*root, 1000000) != Move::none() || solverInterface.get_nodes_searched() != 0
            || !solverInterface.incomplete_reason()) {
            std::cerr << "guided history solver did not reset after a depth limit\n";
            return 1;
        }
        adapter.set_guided(false);
        solverInterface.set_max_game_ply(root->game_ply());
        if (solverInterface.mate_dfpn(*root, 0) != Move::none() || !solverInterface.incomplete_reason()) return 1;
        solverInterface.set_max_game_ply(0);
        adapter.set_history(false, StartSFEN, {});
        if (solverInterface.mate_dfpn(*root, 0) != Move::none() || !solverInterface.incomplete_reason()
            || solverInterface.get_nodes_searched() != 0 || !solverInterface.get_pv().empty()) return 1;
        std::cout << "GPS_HISTORY_FIVE_INPUT " << prefix80.substr(std::string("startpos moves ").size())
                  << " 7h7i\n";
        std::cout << "GPS_HISTORY_FIVE" << USIEngine::move(mate5.line.moves) << '\n';
        // Floodgateの72手目から3手の合法手で分岐した、75手履歴の7手詰め。
        const auto prefix72 = floodgatePrefix.substr(0, floodgatePrefix.rfind(" 6h6f G*6g"));
        const auto history75 = prefix72 + " 8h7i 5b4b P*3d";
        if (positionCommand(firstEngine, history75)) return 1;
        const auto shallow7 = first.run_startpos_history_proof(5, 1000000, 128);
        const auto mate7 = first.run_startpos_history_proof(7, 1000000, 128);
        if (shallow7.history != ReplayHistoryStatus::Complete
            || shallow7.line.status != ProofLineStatus::MissingProof || !shallow7.line.moves.empty()
            || mate7.history != ReplayHistoryStatus::Complete || mate7.line.status != ProofLineStatus::Complete
            || mate7.line.moves.size() != 7) {
            std::cerr << "startpos history proof missed seven-ply mate: history=" << int(mate7.history)
                      << " proof=" << int(mate7.line.status) << " nodes=" << mate7.nodes << '\n';
            return 1;
        }
        std::cout << "GPS_HISTORY_SEVEN_INPUT " << history75.substr(std::string("startpos moves ").size()) << '\n';
        std::cout << "GPS_HISTORY_SEVEN" << USIEngine::move(mate7.line.moves) << '\n';
        // 同じ棋譜の80手目から合法手で分岐した、83手履歴の9手詰め。
        const auto history83nine = prefix80 + " L*3i 5h6g+ N*9c";
        if (positionCommand(firstEngine, history83nine)) return 1;
        const auto shallow9 = first.run_startpos_history_proof(7, 1000000, 128);
        const auto mate9 = first.run_startpos_history_proof(9, 3000000, 128);
        if (shallow9.history != ReplayHistoryStatus::Complete
            || shallow9.line.status != ProofLineStatus::MissingProof || !shallow9.line.moves.empty()
            || mate9.history != ReplayHistoryStatus::Complete || mate9.line.status != ProofLineStatus::Complete
            || mate9.line.moves.size() != 9) {
            std::cerr << "startpos history proof missed nine-ply mate: history=" << int(mate9.history)
                      << " proof=" << int(mate9.line.status) << " nodes=" << mate9.nodes << '\n';
            return 1;
        }
        std::cout << "GPS_HISTORY_NINE_INPUT " << history83nine.substr(std::string("startpos moves ").size()) << '\n';
        std::cout << "GPS_HISTORY_NINE" << USIEngine::move(mate9.line.moves) << '\n';
        // 同じ棋譜から分岐した94手履歴の11手詰め。
        const auto history94eleven = floodgatePrefix + " 6f8d 7b7c 9a7c 8a7c G*7i 6i7i+ 7h7i B*6h "
            "8d7c P*6b S*3a G*6g";
        if (positionCommand(firstEngine, history94eleven)) return 1;
        const auto shallow11 = first.run_startpos_history_proof(9, 3000000, 128);
        const auto mate11 = first.run_startpos_history_proof(11, 10000000, 128);
        if (shallow11.history != ReplayHistoryStatus::Complete
            || shallow11.line.status != ProofLineStatus::MissingProof || !shallow11.line.moves.empty()
            || mate11.history != ReplayHistoryStatus::Complete || mate11.line.status != ProofLineStatus::Complete
            || mate11.line.moves.size() != 11) {
            std::cerr << "startpos history proof missed eleven-ply mate: history=" << int(mate11.history)
                      << " proof=" << int(mate11.line.status) << " nodes=" << mate11.nodes << '\n';
            return 1;
        }
        std::cout << "GPS_HISTORY_ELEVEN_INPUT " << history94eleven.substr(std::string("startpos moves ").size()) << '\n';
        std::cout << "GPS_HISTORY_ELEVEN" << USIEngine::move(mate11.line.moves) << '\n';
        // 連続王手の循環を2回含め、探索中の玉方の応手で4回目となる局面。
        const auto gamePrefix66 = floodgatePrefix.substr(0, floodgatePrefix.rfind(" B*5e"));
        const auto prefix66 = gamePrefix66.substr(0, gamePrefix66.rfind(" N*5d")) + " P*6c";
        const std::string cycle = " 8b7a 6b7c 7a8b 7c6b";
        if (positionCommand(firstEngine, prefix66 + cycle + cycle)) return 1;
        const auto cycleProof = first.run_startpos_history_proof(5, 1000000, 128);
        if (cycleProof.history != ReplayHistoryStatus::Complete
            || cycleProof.line.status != ProofLineStatus::MissingProof || !cycleProof.line.moves.empty()
            || cycleProof.repetitions_adjudicated == 0
            || prepare(128, 5) != ReplayHistoryStatus::Complete) {
            std::cerr << "startpos checking history proof failed\n";
            return 1;
        }
        const auto cycleSfen = root->sfen();
        const auto cycleKey = root->key();
        HistoryDfpnPrototype cyclePrototype;
        const auto cyclePrototypeResult = cyclePrototype.run(*root, trace, 5, 1000000, 1000000, 128);
        if (cyclePrototypeResult.status != HistoryDfpnStatus::RefutedWithinDepth
            || cyclePrototypeResult.nodes > 1000000 || cyclePrototypeResult.tree_nodes > 1000000
            || !cyclePrototypeResult.witness.empty()
            || root->sfen() != cycleSfen || root->key() != cycleKey) {
            std::cerr << "history dfpn prototype produced an invalid checking-cycle result: "
                      << int(cyclePrototypeResult.status) << '\n';
            return 1;
        }
        std::cout << "GPS_HISTORY_DFPN_CYCLE " << int(cyclePrototypeResult.status)
                  << ' ' << cyclePrototypeResult.nodes << ' ' << cyclePrototypeResult.tree_nodes << '\n';
        ExactRepetitionHistory path;
        bool validCycle = path.start(*root, trace, 128, 5) == HistoryStatus::Ready;
        HistorySearchContext scoped(8, 134);
        validCycle &= scoped.start(*root, trace, BLACK, 128, 5) == HistoryStatus::Ready;
        // 同じキーを持つ別盤面を模擬し、長い履歴の索引でも局面を厳密に照合する。
        auto collisionTrace = trace;
        if (collisionTrace.size() != 75) return 1;
        validCycle &= collisionTrace[66] == collisionTrace.back();
        collisionTrace[66].board[0] = collisionTrace[66].board[0] == NO_PIECE ? B_PAWN : NO_PIECE;
        ExactRepetitionHistory collisionPath;
        validCycle &= collisionPath.start(*root, collisionTrace, 128, 5) == HistoryStatus::Ready;
        Record rootRecord(root->hand_of(BLACK), root->hand_of(WHITE)), lookedUp;
        rootRecord.proof_disproof = ProofDisproof(2, 3);
        validCycle &= scoped.store(*root, 5, Move::none(), NO_PIECE, rootRecord)
                   && scoped.probe(*root, 5, Move::none(), NO_PIECE, lookedUp)
                   && lookedUp.proof_disproof == rootRecord.proof_disproof;
        std::vector<Move> playedCycle;
        for (const char* token : {"8b7a", "6b7c", "7a8b", "7c6b"}) {
            const auto move = USIEngine::to_move(*root, token);
            if (!move.is_ok() || !root->pseudo_legal(move, true) || !root->legal(move)) {
                validCycle = false;
                break;
            }
            root->do_move(move);
            playedCycle.push_back(move);
            const auto status = path.enter(*root);
            const auto scopedStatus = scoped.enter(*root);
            const auto collisionStatus = collisionPath.enter(*root);
            validCycle &= collisionStatus == HistoryStatus::Ready;
            validCycle &= scopedStatus == status;
            if (std::string(token) == "7c6b")
            {
                const auto boundedCycle = history_fourfold_numbers(scoped.last_fourfold_check(), BLACK);
                const auto unknownAlternative = HistoryProofNumbers{};
                const auto cycleSelection = select_history_child(true, {boundedCycle, unknownAlternative}, ProofDisproof(20, 30));
                validCycle &= status == HistoryStatus::Fourfold
                           && path.last_fourfold_check() == FourfoldCheck::BlackOnly
                           && fourfold_definitely_not_mate(path.last_fourfold_check(), BLACK)
                           && scoped.last_fourfold_check() == FourfoldCheck::BlackOnly
                           && boundedCycle.outcome == HistoryProofOutcome::Refuted
                           && aggregate_history_proof_numbers(true, {boundedCycle, unknownAlternative}).outcome
                                == HistoryProofOutcome::Unknown
                           && aggregate_history_proof_numbers(false, {boundedCycle, unknownAlternative}).outcome
                                == HistoryProofOutcome::Refuted
                           && cycleSelection.status == HistorySelectionStatus::Selected && cycleSelection.index == 1
                           && !scoped.store(*root, 1, move, NO_PIECE, rootRecord)
                           && !scoped.probe(*root, 1, move, NO_PIECE, lookedUp)
                           && !scoped.leave(*root)
                           && collisionPath.leave();
            }
            else
            {
                Record childRecord(root->hand_of(BLACK), root->hand_of(WHITE));
                childRecord.proof_disproof = ProofDisproof(3, 5);
                const auto remaining = 5 - static_cast<int>(playedCycle.size());
                validCycle &= status == HistoryStatus::Ready
                           && !scoped.probe(*root, 5, Move::none(), NO_PIECE, lookedUp)
                           && scoped.store(*root, remaining, move, NO_PIECE, childRecord)
                           && scoped.probe(*root, remaining, move, NO_PIECE, lookedUp)
                           && lookedUp.proof_disproof == childRecord.proof_disproof;
            }
        }
        if (playedCycle.size() == 4)
        {
            root->undo_move(playedCycle.back());
            playedCycle.pop_back();
            validCycle &= scoped.enter(*root) == HistoryStatus::InvalidHistory
                       && scoped.last_fourfold_check() == FourfoldCheck::None;
            while (!playedCycle.empty())
            {
                validCycle &= scoped.leave(*root);
                validCycle &= collisionPath.leave();
                root->undo_move(playedCycle.back());
                playedCycle.pop_back();
            }
            validCycle &= scoped.probe(*root, 5, Move::none(), NO_PIECE, lookedUp)
                       && lookedUp.proof_disproof == rootRecord.proof_disproof;
            const std::vector<ExactHistoryPosition> freshOnlyForReset{ExactHistoryPosition(*root)};
            // 実履歴を持つ根に履歴なしのトレースを渡すと拒否し、既存の記録も消す。
            validCycle &= scoped.start(*root, freshOnlyForReset, BLACK, 128, 5) != HistoryStatus::Ready
                       && scoped.record_count() == 0 && !scoped.probe(*root, 5, Move::none(), NO_PIECE, lookedUp);
        }
        if (!validCycle) {
            std::cerr << "startpos checking history classification failed\n";
            return 1;
        }
        std::cout << "GPS_HISTORY_CYCLE_INPUT " << prefix66.substr(std::string("startpos moves ").size())
                  << cycle << cycle << '\n';
        std::cout << "GPS_HISTORY_CYCLE_COUNT " << cycleProof.repetitions_adjudicated << '\n';
        // 実対局の107手目から、連続王手を2往復と3手進める。
        // 次の攻方の王手が履歴付きの場合だけ4回目の局面になる。
        const std::string prefix107 = floodgatePrefix + " 6f8d 7b7c 9a7c 8a7c G*7i 6i7i+ 7h7i B*6h "
            "8d7c P*6b R*3a 5a4b N*5d 5c5d 8h9h 6h7i+ S*3c 4b3a P*3b 3a4a L*4b 5b4b 3b3a+ 4a3a 3c4b";
        const std::string checkCycle = " 3a2b 4b3c 2b3a 3c4b";
        const std::string history118 = prefix107 + checkCycle + checkCycle + " 3a2b 4b3c 2b3a";
        if (positionCommand(firstEngine, history118)) return 1;
        if (prepare(128, 5) != ReplayHistoryStatus::Complete) return 1;
        const std::vector<ExactHistoryPosition> freshOnly{ExactHistoryPosition(*root)};
        if (!same_exact_history_context(trace, trace) || same_exact_history_context(trace, freshOnly)) {
            std::cerr << "history-sensitive contexts were confused\n";
            return 1;
        }
        HistoryRecordTable historyTable(2, 128);
        const HistoryRecordTable::Context priorContext{trace, root->side_to_move(), 5, root->game_ply(),
                                                        Move::none(), NO_PIECE};
        const HistoryRecordTable::Context freshContext{freshOnly, root->side_to_move(), 5, root->game_ply(),
                                                        Move::none(), NO_PIECE};
        Record priorRecord(root->hand_of(BLACK), root->hand_of(WHITE));
        priorRecord.proof_disproof = ProofDisproof(4, 7);
        Record freshRecord(root->hand_of(BLACK), root->hand_of(WHITE));
        freshRecord.proof_disproof = ProofDisproof(8, 9);
        Record probed;
        if (!historyTable.store(priorContext, priorRecord) || historyTable.probe(freshContext, probed)
            || !historyTable.store(freshContext, freshRecord) || historyTable.size() != 2
            || !historyTable.probe(priorContext, probed) || probed.proof_disproof != priorRecord.proof_disproof
            || !historyTable.probe(freshContext, probed) || probed.proof_disproof != freshRecord.proof_disproof) {
            std::cerr << "history-sensitive record contexts were confused\n";
            return 1;
        }
        const auto historyMate = first.run_startpos_history_proof(5, 1000000, 128);
        if (historyMate.history != ReplayHistoryStatus::Complete
            || historyMate.line.status != ProofLineStatus::Complete || historyMate.line.moves.size() != 1
            || historyMate.repetitions_adjudicated == 0) {
            std::cerr << "history-sensitive checking move was not adjudicated: history=" << int(historyMate.history)
                      << " proof=" << int(historyMate.line.status) << " length=" << historyMate.line.moves.size()
                      << " count=" << historyMate.repetitions_adjudicated << '\n';
            return 1;
        }
        HistoryDfpnPrototype sensitivePrototype;
        const auto sensitiveResult = sensitivePrototype.run(*root, trace, 1, 100000, 100000, 128);
        if (sensitiveResult.status != HistoryDfpnStatus::Mate || sensitiveResult.witness.size() != 1
            || !sensitiveResult.optimal || sensitiveResult.optimal_line != sensitiveResult.witness
            || sensitiveResult.witness != historyMate.line.moves || sensitiveResult.nodes > 100000
            || sensitiveResult.tree_nodes > 100000) {
            std::cerr << "history dfpn prototype missed history-sensitive mate: " << int(sensitiveResult.status) << '\n';
            return 1;
        }
        HistoryGpsSearch gpsHistoryStudy;
        const auto gpsHistoryResult = gpsHistoryStudy.run(*root, trace, 1, 100000, 100000, 128);
        constexpr std::size_t boundedBytes = 16 * 1024 * 1024;
        const auto boundedHistoryResult = gpsHistoryStudy.run(*root, trace, 1, 100000, 100000, 128,
                                                               nullptr, boundedBytes);
        const auto historyLine = gpsHistoryStudy.run(*root, trace, 1, 100000, 100000, 128,
                                                      nullptr, boundedBytes, 4096, true);
        const auto adjudicatedLine = gpsHistoryStudy.run(*root, trace, 1, 100000, 100000, 128,
                                                          nullptr, boundedBytes, 4096, true, true);
        if (gpsHistoryResult.outcome() != HistoryGpsOutcome::MateWithinDepth
            || gpsHistoryResult.mate_move() != historyMate.line.moves[0]
            || gpsHistoryResult.nodes() > 100000 || gpsHistoryResult.plies() != 1
            || boundedHistoryResult.outcome() != gpsHistoryResult.outcome()
            || boundedHistoryResult.mate_move() != gpsHistoryResult.mate_move()
            || boundedHistoryResult.nodes() != gpsHistoryResult.nodes()
            || historyLine.outcome() != gpsHistoryResult.outcome()
            || historyLine.mate_line() != historyMate.line.moves
            || historyLine.nodes() != gpsHistoryResult.nodes() + 2
            || adjudicatedLine.outcome() != HistoryGpsOutcome::MateWithinDepth
            || adjudicatedLine.mate_line() != historyMate.line.moves
            || !boundedHistoryResult.record_bytes_peak() || boundedHistoryResult.record_bytes_peak() > boundedBytes) {
            std::cerr << "history GPS study missed the alternative to a checking repetition: "
                      << int(gpsHistoryResult.status()) << '\n';
            return 1;
        }
        std::cout << "GPS_HISTORY_SENSITIVE_INPUT " << history118.substr(std::string("startpos moves ").size()) << '\n';
        std::cout << "GPS_HISTORY_SENSITIVE_MATE" << USIEngine::move(historyMate.line.moves) << '\n';
        auto replayGpsHistory = std::make_unique<Position>();
        if (replayGpsHistory->set(StartSFEN).has_value()) return 1;
        std::istringstream historyTokens(history118.substr(std::string("startpos moves ").size()));
        std::vector<Move> gpsHistoryMoves;
        std::string historyToken;
        while (historyTokens >> historyToken) {
            const Move move = USIEngine::to_move(*replayGpsHistory, historyToken);
            if (!move.is_ok() || !replayGpsHistory->pseudo_legal(move, true) || !replayGpsHistory->legal(move)) return 1;
            replayGpsHistory->do_move(move);
            gpsHistoryMoves.push_back(move);
        }
        HistoryGpsSolver realHistoryAdapter;
        realHistoryAdapter.set_history(true, StartSFEN, gpsHistoryMoves);
        realHistoryAdapter.alloc(16);
        Mate::Dfpn::MateConfig historyConfig;
        historyConfig.max_nodes = 100000;
        historyConfig.max_depth = 1;
        realHistoryAdapter.set_config(historyConfig);
        if (replayGpsHistory->sfen() != root->sfen()
            || realHistoryAdapter.mate_dfpn(*root) != historyMate.line.moves.front()
            || realHistoryAdapter.get_pv() != historyMate.line.moves) return 1;
        // SFENを履歴なしの根と明示的にみなす設定でも、根との不一致や保持履歴は拒否する。
        const std::string fiveSfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88";
        if (root->set(fiveSfen).has_value()) return 1;
        HistoryGpsSolver gpsAdapter;
        gpsAdapter.set_history(false, fiveSfen, {}, true);
        gpsAdapter.alloc(16);
        if (gpsAdapter.record_table_capacity() != 16 * 1024 * 1024) return 1;
        Mate::Dfpn::MateConfig gpsConfig;
        gpsConfig.max_nodes = 100000;
        gpsConfig.max_depth = 5;
        gpsAdapter.set_config(gpsConfig);
        const Move gpsMove = gpsAdapter.mate_dfpn(*root);
        const auto gpsLine = gpsAdapter.get_pv();
        if (!gpsMove.is_ok() || gpsLine.empty() || gpsLine.front() != gpsMove || gpsLine.size() > 5
            || gpsAdapter.get_current_pv() != gpsLine || gpsAdapter.get_mate_ply() != int(gpsLine.size())
            || !gpsAdapter.get_nodes_searched() || gpsAdapter.get_nodes_searched() > gpsConfig.max_nodes
            || gpsAdapter.incomplete_reason() || gpsAdapter.is_out_of_memory()) return 1;
        std::vector<Move> gpsPlayed;
        for (Move move : gpsLine) {
            if (!root->pseudo_legal(move, true) || !root->legal(move)
                || (root->side_to_move() == WHITE && !root->gives_check(move))) return 1;
            root->do_move(move);
            gpsPlayed.push_back(move);
        }
        const bool gpsLineMate = bool(root->checkers()) && MoveList<LEGAL_ALL>(*root).size() == 0;
        while (!gpsPlayed.empty()) { root->undo_move(gpsPlayed.back()); gpsPlayed.pop_back(); }
        if (!gpsLineMate || root->sfen() != fiveSfen) return 1;
        gpsAdapter.dfpn_stop(true);
        if (gpsAdapter.mate_dfpn(*root) != Move::none() || gpsAdapter.get_nodes_searched()) return 1;
        gpsAdapter.dfpn_stop(false);
        std::atomic<bool> gpsDone{false};
        Move threadedGpsMove = Move::none();
        std::thread gpsThread([&] {
            threadedGpsMove = gpsAdapter.mate_dfpn(*root);
            gpsDone.store(true, std::memory_order_release);
        });
        std::uint64_t seenNodes = 0;
        bool monotonicNodes = true;
        while (!gpsDone.load(std::memory_order_acquire)) {
            const auto current = gpsAdapter.get_nodes_searched();
            monotonicNodes &= current >= seenNodes && current <= gpsConfig.max_nodes;
            seenNodes = current;
            (void) gpsAdapter.get_current_pv();
            std::this_thread::yield();
        }
        gpsThread.join();
        if (!monotonicNodes || !threadedGpsMove.is_ok() || gpsAdapter.get_nodes_searched() < seenNodes) return 1;
        gpsConfig.max_depth = 3;
        gpsAdapter.set_config(gpsConfig);
        if (gpsAdapter.mate_dfpn(*root) != Move::none() || !gpsAdapter.incomplete_reason()
            || !gpsAdapter.get_pv().empty()) return 1;
        gpsConfig.max_depth = 5;
        gpsConfig.max_nodes = 1;
        gpsAdapter.set_config(gpsConfig);
        if (gpsAdapter.mate_dfpn(*root) != Move::none() || !gpsAdapter.incomplete_reason()
            || gpsAdapter.get_nodes_searched() > 1 || !gpsAdapter.get_pv().empty()) return 1;
        gpsConfig.max_nodes = 100000;
        gpsConfig.goal = Mate::Dfpn::MateGoal::OptimalLine;
        gpsAdapter.set_config(gpsConfig);
        if (gpsAdapter.mate_dfpn(*root) != Move::none() || !gpsAdapter.config_error()) return 1;
        gpsConfig.goal = Mate::Dfpn::MateGoal::AnyMate;
        gpsAdapter.set_config(gpsConfig);
        gpsAdapter.alloc(0);
        if (gpsAdapter.record_table_capacity() || gpsAdapter.mate_dfpn(*root) != Move::none() || !gpsAdapter.incomplete_reason()
            || gpsAdapter.get_nodes_searched() || !gpsAdapter.get_pv().empty()) return 1;
        // 巨大割り当ての失敗を明示的に検証する場合のみ実行する。
        // サニタイザーの既定設定では巨大割り当て自体をabortする場合がある。
        if (std::getenv("GPS_TEST_HUGE_ALLOCATION")) {
            gpsAdapter.alloc(std::numeric_limits<std::size_t>::max());
            if (gpsAdapter.mate_dfpn(*root) != Move::none() || !gpsAdapter.is_out_of_memory()
                || gpsAdapter.get_nodes_searched() || !gpsAdapter.get_pv().empty()) return 1;
        }
        gpsAdapter.alloc(16);
        if (gpsAdapter.record_table_capacity() != 16 * 1024 * 1024) return 1;
        gpsAdapter.alloc_by_nodes_limit(1);
        if (gpsAdapter.mate_dfpn(*root) != Move::none() || !gpsAdapter.incomplete_reason()
            || !gpsAdapter.get_pv().empty()) return 1;
        gpsAdapter.alloc_by_nodes_limit(100000);
        gpsAdapter.dfpn_stop(true);
        if (gpsAdapter.mate_dfpn(*root) != Move::none() || gpsAdapter.get_nodes_searched()) return 1;
        gpsAdapter.dfpn_stop(false);
        gpsAdapter.set_history(false, StartSFEN, {}, true);
        if (gpsAdapter.mate_dfpn(*root) != Move::none() || !gpsAdapter.incomplete_reason()
            || gpsAdapter.get_nodes_searched() || !gpsAdapter.get_pv().empty()) return 1;
        gpsAdapter.release();
        if (gpsAdapter.record_table_capacity()) return 1;
        HistoryProofSolver sfenAdapter;
        sfenAdapter.set_history(false, fiveSfen, {}, true);
        sfenAdapter.set_max_game_ply(root->game_ply() + 4);
        if (!sfenAdapter.mate_dfpn(*root, 1000000).is_ok() || sfenAdapter.get_pv().size() != 5) {
            std::cerr << "SFEN root proof failed\n";
            return 1;
        }
        sfenAdapter.set_history(false, StartSFEN, {}, true);
        if (sfenAdapter.mate_dfpn(*root, 1000000) != Move::none() || !sfenAdapter.get_pv().empty()) {
            std::cerr << "mismatching SFEN root was accepted\n";
            return 1;
        }
        sfenAdapter.set_history(false, fiveSfen, {}, true);
        const auto pastMove = USIEngine::to_move(*root, "3c2b");
        if (!pastMove.is_ok()) return 1;
        root->do_move(pastMove);
        if (sfenAdapter.mate_dfpn(*root, 1000000) != Move::none() || !sfenAdapter.get_pv().empty()) {
            std::cerr << "SFEN root with retained history was accepted\n";
            return 1;
        }
        // 明示されたSFEN以降の指し手を再生し、欠落・null move・偽の由来を拒否する。
        const std::string historySfen = "lnR4n1/4gkg+L1/p+L4pp1/4p4/3G3P1/4P1Pn1/PP1P1PN1+B/2+s2GS1p/L3K2Rb b 2S6P 87";
        if (root->set(historySfen).has_value()) return 1;
        std::vector<Move> sfenMoves;
        for (const auto token : {"P*1d", "3b4c"}) {
            const auto move = USIEngine::to_move(*root, token);
            if (!move.is_ok() || !root->pseudo_legal(move, true) || !root->legal(move)) return 1;
            sfenMoves.push_back(move);
            root->do_move(move);
        }
        auto replayRoot = std::make_unique<Position>();
        std::vector<ExactHistoryPosition> sfenTrace;
        if (prepare_history_proof(false, historySfen, sfenMoves, *root, *replayRoot, 128, 5, sfenTrace, nullptr, true)
                != ReplayHistoryStatus::Complete || sfenTrace.size() != 3
            || prepare_history_proof(false, historySfen, sfenMoves, *root, *replayRoot, 128, 5, sfenTrace, nullptr, false)
                != ReplayHistoryStatus::UnsupportedOrigin
            || prepare_history_proof(false, historySfen, {}, *root, *replayRoot, 128, 5, sfenTrace, nullptr, true)
                != ReplayHistoryStatus::Mismatch) return 1;
        sfenMoves[1] = Move::null();
        if (prepare_history_proof(false, historySfen, sfenMoves, *root, *replayRoot, 128, 5, sfenTrace, nullptr, true)
                != ReplayHistoryStatus::InvalidMove) return 1;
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
    {
        using namespace Mate::GpsDfpn;
        FixedCheckMoves fixed;
        const Move example = make_move(SQ_77, SQ_76, BLACK, PAWN);
        for (int i = 0; i < MAX_MOVES; ++i) fixed.push_back(example);
        if (fixed.overflow || fixed.size() != MAX_MOVES) return 1;
        fixed.push_back(example);
        if (!fixed.overflow || fixed.size() != MAX_MOVES) return 1;
    }
    {
        using namespace Mate::GpsDfpn;
        // 証明数が連続配置されていない探索木ビューとvectorの選択を照合する。
        struct Slot { HistoryProofNumbers value; std::uint64_t padding = 0; };
        struct View {
            const Slot* slots;
            std::size_t count;
            bool empty() const { return !count; }
            std::size_t size() const { return count; }
            const HistoryProofNumbers& operator[](std::size_t i) const { return slots[i].value; }
        };
        const std::vector<HistoryProofNumbers> choices{
            {HistoryProofOutcome::Unknown, 2, 7, true}, {HistoryProofOutcome::Unknown, 5, 3, true},
            {HistoryProofOutcome::Unknown, 1, 1, false}, {HistoryProofOutcome::Mate, 0, 0},
            {HistoryProofOutcome::Refuted, 0, 0}, {HistoryProofOutcome::Unknown, 0, 1}};
        for (const auto& a : choices) for (const auto& b : choices) for (const auto& c : choices) {
            const Slot slots[]{{a, 11}, {b, 22}, {c, 33}};
            const View view{slots, 3};
            const std::vector<HistoryProofNumbers> copy{a, b, c};
            for (bool attacking : {false, true}) for (const auto threshold : {ProofDisproof(20, 30), ProofDisproof(2, 7)}) {
                const auto direct = select_history_child_view(attacking, view, threshold);
                const auto old = select_history_child(attacking, copy, threshold);
                if (direct.status != old.status || direct.index != old.index || direct.child_threshold != old.child_threshold
                    || direct.parent.outcome != old.parent.outcome || direct.parent.proof != old.parent.proof
                    || direct.parent.disproof != old.parent.disproof || direct.parent.expandable != old.parent.expandable)
                    return 1;
            }
        }
        if (select_history_child_view(true, View{nullptr, 0}, ProofDisproof(20, 30)).status != HistorySelectionStatus::Invalid)
            return 1;
    }
    std::cout << "independent mate engine instances passed\n";
}
