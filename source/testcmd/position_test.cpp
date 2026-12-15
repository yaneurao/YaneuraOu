// Positionの単体テスト。局面処理本体との依存を分離する。
#include "../position.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#if defined(GPS_DFPN_TRACE_COMPARE)
#include <iostream>
#endif
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#if defined(YANEURAOU_MATE_ENGINE) && !defined(__EMSCRIPTEN__)
#include <thread>
#endif
#include <vector>

#include "../attacks.h"
#include "../book/book.h"
#include "../evaluate.h"
#include "../extra/sfen_packer.h"
#include "../misc.h"
#include "../movegen.h"
#if defined(USE_MATE_1PLY)
#include "../mate/mate.h"
#endif
#if defined(USE_MATE_DFPN)
#include "../mate/gps_dfpn/shared_mate_table.h"
#endif
#if defined(YANEURAOU_MATE_ENGINE)
#include "../mate/gps_dfpn/check_moves.h"
#include "../mate/gps_dfpn/osl_move_order.h"
#include "../mate/gps_dfpn/osl_piece_numbers.h"
#include "../mate/gps_dfpn/osl_check_phase.h"
#include "../mate/gps_dfpn/osl_check_raw_order.h"
#include "../mate/gps_dfpn/osl_escape_phase.h"
#include "../mate/gps_dfpn/osl_delay_history.h"
#include "../mate/gps_dfpn/record_move_order.h"
#include "../mate/gps_dfpn/predecessor.h"
#include "../mate/gps_dfpn/dag_source.h"
#include "../mate/gps_dfpn/cycle_graph.h"
#include "../mate/gps_dfpn/bounded_cycle_solver.h"
#include "../mate/gps_dfpn/bounded_cycle_positions.h"
#include "../mate/gps_dfpn/bounded_cycle_graph.h"
#include "../mate/gps_dfpn/bounded_cycle_analysis.h"
#include "../mate/gps_dfpn/escape_moves.h"
#include "../mate/gps_dfpn/terminal.h"
#include "../mate/gps_dfpn/short_mate.h"
#include "../mate/gps_dfpn/oracle_verifier.h"
#include "../mate/gps_dfpn/oracle_adjust.h"
#include "../mate/gps_dfpn/blocking_oracle.h"
#include "../mate/gps_dfpn/grandparent_oracle.h"
#include "../mate/gps_dfpn/engine_result.h"
#include "../mate/gps_dfpn/engine_search.h"
#include "../mate/gps_dfpn/engine_solver.h"
#include "../mate/gps_dfpn/repetition_history.h"
#include "../mate/gps_dfpn/history_bounded_proof.h"
#include "../mate/gps_dfpn/history_guided_proof.h"
#include "../mate/gps_dfpn/history_record_table.h"
#include "../mate/gps_dfpn/bounded_history_record_table.h"
#include "../mate/gps_dfpn/concurrent_position_record_table.h"
#include "../mate/gps_dfpn/history_search_context.h"
#include "../mate/gps_dfpn/history_attack_child.h"
#include "../mate/gps_dfpn/history_defense_child.h"
#include "../mate/gps_dfpn/history_gps_search.h"
#include "../mate/gps_dfpn/study_path_presence.h"
#include "../mate/gps_dfpn/study_dag_masks.h"
#include "../mate/gps_dfpn/study_frontier_table.h"
#include "../mate/gps_dfpn/history_gps_solver.h"
#include "../mate/gps_dfpn/history_proof_numbers.h"
#include "../mate/gps_dfpn/history_child_selection.h"
#include "../mate/gps_dfpn/history_dfpn_prototype.h"
#include "../mate/gps_dfpn/history_dfpn_solver.h"
#include "../mate/gps_dfpn/history_solver.h"
#include "../mate/gps_dfpn/replay_history.h"
#include "../mate/gps_dfpn/grouped_move.h"
#include "../mate/gps_dfpn/proof_cost.h"
#include "../mate/gps_dfpn/frontier_estimate.h"
#include "../mate/gps_dfpn/liberty_pattern.h"
#include "../mate/gps_dfpn/king_liberty.h"
#include "../mate/gps_dfpn/liberty_estimate.h"
#include "../mate/gps_dfpn/osl_attack_estimate.h"
#include "../mate/gps_dfpn/attack_child.h"
#include "../mate/gps_dfpn/defense_child.h"
#include "../mate/gps_dfpn/attack_node.h"
#include "../mate/gps_dfpn/defense_node.h"
#include "../mate/gps_dfpn/attack_iteration.h"
#include "../mate/gps_dfpn/defense_iteration.h"
#include "../mate/gps_dfpn/child_update.h"
#include "../mate/gps_dfpn/experimental_solver.h"
#endif
#include "../usi.h"
#include "unit_test.h"

namespace YaneuraOu {

#if defined(YANEURAOU_MATE_ENGINE)
namespace Mate::GpsDfpn {
// 実際の再検証処理に偽の候補を与え、履歴や資源上限を検査する単体テスト用。
struct HistoryGpsSearchTestAccess {
    static HistoryGpsStatus verify(HistoryGpsSearch& search, Position& pos, HistorySearchContext& context,
                                   RecordTable& records, PathTable& paths, const PathEncoding& path,
                                   AttackNode& node, StudyPathPresence& hints, int remaining, std::uint64_t limit,
                                   const std::atomic<bool>* stop = nullptr,
                                   std::atomic<std::uint64_t>* shared_nodes = nullptr) {
        search.dag_presence_ = &hints;
        search.verified_short_mate_study_ = true;
        search.d2_study_ = true;
        search.attacker_ = pos.side_to_move();
        search.adjudicate_fourfold_ = true;
        search.limit_ = search.iteration_limit_ = limit;
        search.stop_ = stop;
        search.shared_nodes_ = shared_nodes;
        const auto result = search.study_verify_short_mate_hints(pos, context, records, paths, path, node, remaining);
        search.dag_presence_ = nullptr;
        return result;
    }
};
}
#endif

using std::string;
using namespace Attacks;

// ----------------------------------
//			UnitTest
// ----------------------------------

namespace {
#if defined(YANEURAOU_MATE_ENGINE)
    template<typename T, typename = void> struct CanViewMoves : std::false_type {};
    template<typename T> struct CanViewMoves<T, std::void_t<decltype(Mate::GpsDfpn::DagMoveView::from_moves(std::declval<T>()))>> : std::true_type {};
    template<typename T, typename = void> struct CanViewChildren : std::false_type {};
    template<typename T> struct CanViewChildren<T, std::void_t<decltype(Mate::GpsDfpn::DagMoveView::from_children(std::declval<T>()))>> : std::true_type {};
    struct DagViewTestChild { Move move; };
    using DagTestMoves = std::vector<Move>;
    using DagTestChildren = std::vector<DagViewTestChild>;
    static_assert(CanViewMoves<DagTestMoves&>::value && CanViewMoves<const DagTestMoves&>::value);
    static_assert(!CanViewMoves<DagTestMoves&&>::value && !CanViewMoves<const DagTestMoves&&>::value);
    static_assert(CanViewChildren<DagTestChildren&>::value && CanViewChildren<const DagTestChildren&>::value);
    static_assert(!CanViewChildren<DagTestChildren&&>::value && !CanViewChildren<const DagTestChildren&&>::value);
#endif
	// performance test
	// ある局面から、全合法手を生成して depth深さまで辿り、局面数がいくらあったかを返す。
	u64 perft(Position& pos, Depth depth)
	{

		u64 cnt, nodes = 0;

		auto ml = MoveList<LEGAL_ALL>(pos);
		if (depth == 1)
			return ml.size();

		const bool leaf = (depth == 2);
		for (const auto& m : ml)
		{
			pos.do_move(m);
			cnt = leaf ? MoveList<LEGAL_ALL>(pos).size() : perft(pos, depth - 1);
			nodes += cnt;
			pos.undo_move(m);
		}
		return nodes;
	};
}

void Position::UnitTest(Test::UnitTester& tester, IEngine& engine) {
    auto section1 = tester.section("Position");

#if defined(YANEURAOU_MATE_ENGINE)
    {
        using namespace Mate::GpsDfpn;
        {
            // 大小の確保・解放を混ぜ、空き領域のリンクが使用中の領域を壊さないことを確認する。
            std::atomic<std::size_t> used{0}, peak{0};
            BoundedArena arena(8192, &used, &peak);
            struct Allocation { unsigned char* pointer = nullptr; std::size_t size = 0; unsigned char value = 0; };
            std::array<Allocation, 32> live{};
            std::uint32_t random = 0x12345678;
            bool ok = arena.capacity() == 8192 && !arena.allocate(0)
                   && !arena.allocate(std::numeric_limits<std::size_t>::max());
            for (int iteration = 0; iteration < 2000 && ok; ++iteration) {
                for (const auto& allocation : live)
                    for (std::size_t i = 0; i < allocation.size; ++i)
                        if (allocation.pointer[i] != allocation.value) ok = false;
                random = random * 1664525u + 1013904223u;
                auto& slot = live[(random >> 16) % live.size()];
                if (slot.pointer) {
                    arena.release(slot.pointer);
                    slot = {};
                } else {
                    const auto size = std::size_t((random >> 8) % 191 + 1);
                    auto* memory = static_cast<unsigned char*>(arena.allocate(size));
                    if (memory) {
                        ok &= reinterpret_cast<std::uintptr_t>(memory) % BoundedArena::allocation_alignment() == 0;
                        slot = {memory, size, static_cast<unsigned char>(iteration)};
                        std::memset(memory, slot.value, size);
                    }
                }
                ok &= used.load(std::memory_order_relaxed) == arena.used() && arena.used() <= arena.capacity();
            }
            for (const auto& allocation : live)
                if (allocation.pointer) arena.release(allocation.pointer);
            const auto header = BoundedArena::minimum_capacity() - BoundedArena::allocation_alignment();
            void* whole = arena.allocate(arena.capacity() - header);
            ok &= whole && arena.used() == arena.capacity();
            arena.release(whole);
            tester.test("GPS bounded arena preserves live data and coalesces all blocks",
                        ok && arena.used() == 0 && used.load(std::memory_order_relaxed) == 0
                        && peak.load(std::memory_order_relaxed) <= arena.capacity());
        }
#if !defined(__EMSCRIPTEN__)
        {
            // 共有時は各スレッドが別々の確保領域を保持したまま、他方が確保・解放する。
            std::mutex mutex;
            BoundedArena arena(65536);
            arena.set_shared_mutex(&mutex);
            std::array<bool, 4> valid{true, true, true, true};
            std::array<int, 4> successes{};
            std::array<std::thread, 4> workers;
            for (std::size_t worker = 0; worker < workers.size(); ++worker)
                workers[worker] = std::thread([&, worker] {
                    struct Allocation { unsigned char* pointer = nullptr; std::size_t size = 0; unsigned char value = 0; };
                    std::array<Allocation, 16> live{};
                    std::uint32_t random = static_cast<std::uint32_t>(worker + 1);
                    for (int iteration = 0; iteration < 1200; ++iteration) {
                        for (const auto& allocation : live)
                            for (std::size_t i = 0; i < allocation.size; ++i)
                                if (allocation.pointer[i] != allocation.value) valid[worker] = false;
                        random = random * 1664525u + 1013904223u;
                        auto& slot = live[(random >> 16) % live.size()];
                        if (slot.pointer) {
                            arena.release(slot.pointer);
                            slot = {};
                        } else {
                            const auto size = std::size_t((random >> 8) % 191 + 1);
                            auto* memory = static_cast<unsigned char*>(arena.allocate(size));
                            if (memory) {
                                slot = {memory, size, static_cast<unsigned char>(iteration + worker)};
                                std::memset(memory, slot.value, size);
                                ++successes[worker];
                            }
                        }
                    }
                    for (const auto& allocation : live)
                        if (allocation.pointer) arena.release(allocation.pointer);
                });
            for (auto& worker : workers) worker.join();
            arena.set_shared_mutex(nullptr);
            tester.test("GPS bounded arena protects concurrent allocations",
                        arena.used() == 0 && std::all_of(valid.begin(), valid.end(), [](bool v) { return v; })
                        && std::all_of(successes.begin(), successes.end(), [](int n) { return n > 0; }));
        }
#endif
        {
            BoundedArena arena(4096);
            StudyFrontierTable frontier(arena);
            const HASH_KEY first(1), other(2);
            ProofDisproof value;
            bool ok = frontier.store(first, BLACK, 7, ProofDisproof(2, 4))
                   && frontier.probe(first, BLACK, 7, value) && value == ProofDisproof(2, 4)
                   && !frontier.probe(first, WHITE, 7, value) && !frontier.probe(first, BLACK, 5, value)
                   && !frontier.probe(other, BLACK, 7, value)
                   && !frontier.store(first, BLACK, 7, ProofDisproof::checkmate())
                   && !frontier.store(first, BLACK, 7, ProofDisproof::no_checkmate())
                   && !frontier.store(first, BLACK, 7, ProofDisproof::loop_detection())
                   && !frontier.store(first, BLACK, 7, ProofDisproof::bottom())
                   && !frontier.store(first, BLACK, 7, ProofDisproof::unknown())
                   && frontier.probe(first, BLACK, 7, value) && value == ProofDisproof(2, 4);
            frontier.clear();
            BoundedArena noSpace(0);
            StudyFrontierTable unavailable(noSpace);
            tester.test("GPS frontier study only shares bounded nonterminal values",
                        ok && !frontier.probe(first, BLACK, 7, value)
                        && !unavailable.store(first, BLACK, 7, ProofDisproof(2, 4)));
        }
        {
            BoundedArena arena(4096);
            StudyDominanceTable table(arena);
            Hand small = HAND_ZERO, large = HAND_ZERO, unrelated = HAND_ZERO;
            add_hand(small, PAWN); large = small; add_hand(large, KNIGHT);
            add_hand(unrelated, SILVER);
            const HASH_KEY board(19), other(20);
            ProofDisproof value;
            bool ok = table.store(board, BLACK, large, 9, ProofDisproof(9, 4))
                   && table.probe(board, BLACK, small, value) && value == ProofDisproof(9, 1)
                   && !table.probe(board, WHITE, small, value) && !table.probe(other, BLACK, small, value)
                   && !table.probe(board, BLACK, unrelated, value)
                   && !table.store(board, BLACK, large, 9, ProofDisproof::checkmate())
                   && !table.store(board, BLACK, large, 9, ProofDisproof::loop_detection());
            table.clear();
            ok = ok && table.store(board, BLACK, small, 3, ProofDisproof(9, 4))
                    && table.probe(board, BLACK, large, value) && value == ProofDisproof(1, 4);
            table.clear();
            ok = ok && table.store(board, WHITE, large, 9, ProofDisproof(90, 140))
                    && table.probe(board, WHITE, small, value) && value == ProofDisproof(35, 1)
                    && !table.probe(board, BLACK, small, value);
            table.clear();
            BoundedArena noSpace(0);
            StudyDominanceTable unavailable(noSpace);
            tester.test("GPS dominance study bounds and separates unresolved hints",
                        ok && !table.probe(board, BLACK, large, value)
                        && !unavailable.store(board, BLACK, small, 3, ProofDisproof(9, 4)));
        }
        {
            StudyPathPresence hints(BLACK, 4096, false, false, true);
            StudyPathPresence disabled(BLACK, 4096);
            const HASH_KEY key(123), other(124);
            const bool stored = hints.store_mate_hint(key);
            const bool found = hints.has_mate_hint(key) && !hints.has_mate_hint(other);
            hints.clear();
            tester.test("GPS mate hint is bounded and cleared",
                        stored && found && !hints.has_mate_hint(key) && !disabled.store_mate_hint(key));
        }
        {
            const auto checkHint = [&](const char* sfen, const char* token, std::uint64_t limit, int expected) {
                auto position = std::make_unique<Position>();
                if (position->set(sfen).has_value()) return false;
                const auto original = position->sfen();
                const Move move = USIEngine::to_move(*position, token);
                if (!move.is_ok() || !position->pseudo_legal(move, true) || !position->legal(move)
                    || !position->gives_check(move)) return false;
                const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*position)};
                HistorySearchContext context(10000, 16);
                if (context.start(*position, history, position->side_to_move(), 0, 3) != HistoryStatus::Ready)
                    return false;
                const Color attacker = position->side_to_move();
                RecordTable records(attacker);
                PathTable paths(attacker);
                PathEncoding path(attacker);
                auto node = prepare_attack_node(*position, records, paths, path, false, nullptr, nullptr,
                                                &context, 3);
                if (node.status != AttackNodeStatus::Ready) return false;
                StudyPathPresence hints(attacker, 1024 * 1024, false, false, true);
                position->do_move(move);
                const bool saved = hints.store_mate_hint(position->key());
                position->undo_move(move);
                if (!saved) return false;
                HistoryGpsSearch search;
                std::atomic<bool> stopped{expected == 3};
                const auto result = HistoryGpsSearchTestAccess::verify(search, *position, context, records, paths,
                                                                       path, node, hints, 3, limit, &stopped);
                if (position->sfen() != original) return false;
                if (expected == 3)
                    return result == HistoryGpsStatus::Stopped && node.status == AttackNodeStatus::Ready
                        && search.verified_short_mate_attempts() == 0 && search.verified_short_mate_hits() == 0;
                if (search.verified_short_mate_attempts() != 1) return false;
                if (expected == 0)
                    return result == HistoryGpsStatus::Complete && node.status == AttackNodeStatus::Ready
                        && search.verified_short_mate_hits() == 0;
                if (expected == 1)
                    return result == HistoryGpsStatus::Complete && node.status == AttackNodeStatus::Final
                        && node.record.best_move == move && node.record.proof_disproof.is_checkmate_success()
                        && search.verified_short_mate_hits() == 1;
                return result == HistoryGpsStatus::NodeLimit && node.status == AttackNodeStatus::Ready
                    && search.verified_short_mate_hits() == 0;
            };
            tester.test("GPS rechecks an incorrect mate hint before use",
                        checkHint("4k4/9/9/9/9/9/9/9/4K4 b R 1", "R*5e", 10000, 0));
            tester.test("GPS rechecks all defenses before accepting a mate hint",
                        checkHint("l2s5/2p6/slk1l+R3/2Npp4/L1+B3+r2/9/1pP6/7B1/9 b 2NP4g2sn12p 1",
                                  "2h6d", 10000, 1));
            tester.test("GPS mate-hint recheck respects the node limit",
                        checkHint("l2s5/2p6/slk1l+R3/2Npp4/L1+B3+r2/9/1pP6/7B1/9 b 2NP4g2sn12p 1",
                                  "2h6d", 1, 2));
            tester.test("GPS mate-hint recheck respects stop",
                        checkHint("l2s5/2p6/slk1l+R3/2Npp4/L1+B3+r2/9/1pP6/7B1/9 b 2NP4g2sn12p 1",
                                  "2h6d", 10000, 3));
        }
#if !defined(__EMSCRIPTEN__)
        {
            // 同一盤面への合法な４履歴を用意し、各候補の再検証だけを同時実行する。
            // 問題全体の並列探索や、候補が探索中に自動生成される経路の検査ではない。
            const auto concurrentRechecks = [&](std::uint64_t limit, bool expectMate, bool stoppedBefore = false) {
                constexpr unsigned workers = 4;
                const char* sfen = "l2s5/2p6/slk1l+R3/2Npp4/L1+B3+r2/9/1pP6/7B1/9 b 2NP4g2sn12p 1";
                BoundedArena arena(16 * 1024 * 1024);
                ConcurrentHistoryRecordTable shared(arena, 10000, 16, 256, false);
                bool ready = shared.configure_workers(workers) && shared.activate_parallel();
                std::array<std::unique_ptr<Position>, workers> positions;
                std::array<std::string, workers> originals;
                std::array<std::unique_ptr<HistorySearchContext>, workers> contexts;
                std::array<std::unique_ptr<StudyPathPresence>, workers> hints;
                std::array<AttackNode, workers> nodes;
                std::array<HistoryGpsStatus, workers> statuses{};
                std::array<bool, workers> results{};
                RecordTable records(BLACK);
                PathTable paths(BLACK);
                PathEncoding path(BLACK);
                for (unsigned i = 0; i < workers; ++i) {
                    positions[i] = std::make_unique<Position>();
                    if (positions[i]->set(sfen).has_value()) { ready = false; break; }
                    std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*positions[i])};
                    for (unsigned cycle = 0; cycle < (i == 2 ? 2u : i ? 1u : 0u); ++cycle) {
                        const char* response = i == 3 ? "9c8b" : "6a5b";
                        const char* restore = i == 3 ? "8b9c" : "5b6a";
                        for (const char* token : {"2h5e", response, "5e2h", restore}) {
                            const Move move = USIEngine::to_move(*positions[i], token);
                            if (!move.is_ok() || !positions[i]->pseudo_legal(move, true) || !positions[i]->legal(move)) {
                                ready = false; break;
                            }
                            positions[i]->do_move(move);
                            history.emplace_back(*positions[i]);
                        }
                        if (!ready) break;
                    }
                    originals[i] = positions[i]->sfen();
                    contexts[i] = std::make_unique<HistorySearchContext>(10000, 16, nullptr, 0, true, false, &shared, i);
                    ready = contexts[i]->start(*positions[i], history, BLACK, history.size() - 1, 3)
                         == HistoryStatus::Ready && ready;
                    nodes[i] = prepare_attack_node(*positions[i], records, paths, path, false, nullptr, nullptr,
                                                   contexts[i].get(), 3);
                    ready = nodes[i].status == AttackNodeStatus::Ready && ready;
                    hints[i] = std::make_unique<StudyPathPresence>(BLACK, 1024 * 1024, false, false, true);
                    const Move move = USIEngine::to_move(*positions[i], "2h6d");
                    if (!move.is_ok() || !positions[i]->pseudo_legal(move, true) || !positions[i]->legal(move)) {
                        ready = false; break;
                    }
                    positions[i]->do_move(move);
                    ready = hints[i]->store_mate_hint(positions[i]->key()) && ready;
                    positions[i]->undo_move(move);
                }
                std::atomic<std::uint64_t> visited{0};
                std::atomic<unsigned> waiting{0};
                std::atomic<bool> start{false};
                std::atomic<bool> stop{stoppedBefore};
                std::vector<std::thread> threads;
                if (ready) for (unsigned i = 0; i < workers; ++i) threads.emplace_back([&, i] {
                    HistoryGpsSearch search;
                    waiting.fetch_add(1, std::memory_order_release);
                    while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
                    statuses[i] = HistoryGpsSearchTestAccess::verify(search, *positions[i], *contexts[i], records,
                                                                      paths, path, nodes[i], *hints[i], 3, limit,
                                                                      &stop, &visited);
                    results[i] = stoppedBefore
                        ? statuses[i] == HistoryGpsStatus::Stopped && nodes[i].status == AttackNodeStatus::Ready
                            && search.verified_short_mate_attempts() == 0 && search.verified_short_mate_hits() == 0
                        : expectMate
                        ? statuses[i] == HistoryGpsStatus::Complete && nodes[i].status == AttackNodeStatus::Final
                            && search.verified_short_mate_attempts() == 1 && search.verified_short_mate_hits() == 1
                            && search.d2_study_calls() > 0
                        : statuses[i] == HistoryGpsStatus::NodeLimit && nodes[i].status == AttackNodeStatus::Ready
                            && search.verified_short_mate_hits() == 0;
                });
                if (ready) {
                    while (waiting.load(std::memory_order_acquire) != workers) std::this_thread::yield();
                    start.store(true, std::memory_order_release);
                }
                for (auto& thread : threads) thread.join();
                bool ok = ready && visited.load() <= limit
                       && (stoppedBefore ? visited.load() == 0 : expectMate || visited.load() == limit);
                for (unsigned i = 0; i < workers; ++i)
                    ok = ok && results[i] && positions[i]->sfen() == originals[i];
                return ok;
            };
            tester.test("GPS parallel mate-hint rechecks share a table", concurrentRechecks(10000, true));
            tester.test("GPS parallel mate-hint rechecks share node limit", concurrentRechecks(1, false));
            tester.test("GPS parallel mate-hint rechecks honor a prior stop", concurrentRechecks(10000, false, true));
        }
#endif // !defined(__EMSCRIPTEN__)
        {
            auto position = std::make_unique<Position>();
            bool ok = !position->set("2b3nnl/5k2+R/3G1s3/2p1p1p1p/4Lp3/1P1P4P/2P1GPS2/1+pb6/+l4K1NL w 2G2S2Prn5p 120").has_value();
            std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*position)};
            for (const char* token : {"4b3c", "1b2c", "3c4b"}) {
                const Move move = USIEngine::to_move(*position, token);
                if (!move.is_ok() || !position->pseudo_legal(move, true) || !position->legal(move)) { ok = false; break; }
                position->do_move(move);
                history.emplace_back(*position);
            }
            const auto original = position->sfen();
            const Move repetition = USIEngine::to_move(*position, "2c1b");
            HistorySearchContext context(10000, 16);
            context.set_twofold_search(true);
            const Color attacker = position->side_to_move();
            ok = ok && repetition.is_ok() && position->pseudo_legal(repetition, true) && position->legal(repetition)
                 && position->gives_check(repetition)
                 && context.start(*position, history, attacker, 3, 3) == HistoryStatus::Ready;
            RecordTable records(attacker);
            PathTable paths(attacker);
            PathEncoding path(attacker);
            auto node = prepare_attack_node(*position, records, paths, path, false, nullptr, nullptr,
                                            &context, 3, Move::none(), PIECE_NB, false);
            StudyPathPresence hints(attacker, 1024 * 1024, false, false, true);
            if (ok) {
                position->do_move(repetition);
                ok = hints.store_mate_hint(position->key());
                position->undo_move(repetition);
            }
            bool blocked = false;
            for (std::size_t i = 0; i < node.children.size(); ++i)
                if (node.children[i].move == repetition)
                    blocked = node.children[i].history_blocked || node.record.solved.test(i);
            HistoryGpsSearch search;
            const auto result = HistoryGpsSearchTestAccess::verify(search, *position, context, records, paths,
                                                                   path, node, hints, 3, 10000);
            tester.test("GPS repeated checking move rejects a mate hint",
                        ok && node.status == AttackNodeStatus::Ready && blocked
                        && result == HistoryGpsStatus::Complete && search.verified_short_mate_attempts() == 0
                        && search.verified_short_mate_hits() == 0 && position->sfen() == original);
        }
        {
            // 王手局面は反復成立前だが、その応手で探索開始前の局面に戻る。
            const auto repeatedDefense = [&](bool twofold) {
                auto position = std::make_unique<Position>();
                bool ok = !position->set("4k4/3R5/9/9/9/9/9/9/4K4 b - 1").has_value();
                std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*position)};
                std::vector<const char*> replay;
                if (!twofold) for (int i = 0; i < 2; ++i)
                    replay.insert(replay.end(), {"6b4b", "5a6a", "4b6b", "6a5a"});
                replay.insert(replay.end(), {"6b4b", "5a6a"});
                for (const char* token : replay) {
                    const Move move = USIEngine::to_move(*position, token);
                    if (!move.is_ok() || !position->pseudo_legal(move, true) || !position->legal(move)) { ok = false; break; }
                    position->do_move(move);
                    history.emplace_back(*position);
                }
                const auto original = position->sfen();
                const Move check = USIEngine::to_move(*position, "4b6b");
                HistorySearchContext context(10000, 16);
                context.set_twofold_search(twofold);
                ok = ok && check.is_ok() && position->pseudo_legal(check, true) && position->legal(check)
                     && position->gives_check(check)
                     && context.start(*position, history, BLACK, replay.size(), 3) == HistoryStatus::Ready;
                bool sawRepeatedEscape = false;
                if (ok) {
                    const auto visited = context.visit_child(*position, check, [&](HistoryStatus status) {
                        if (status != HistoryStatus::Ready) return;
                        const Move escape = USIEngine::to_move(*position, "6a5a");
                        if (!escape.is_ok() || !position->pseudo_legal(escape, true) || !position->legal(escape)) return;
                        const auto repeated = context.probe_child(*position, escape, 1, position->piece_on(escape.to_sq()));
                        sawRepeatedEscape = repeated.status == HistoryStatus::Fourfold;
                    });
                    ok = visited == HistoryStatus::Ready && position->sfen() == original;
                }
                RecordTable records(BLACK);
                PathTable paths(BLACK);
                PathEncoding path(BLACK);
                auto node = prepare_attack_node(*position, records, paths, path, false, nullptr, nullptr, &context, 3);
                StudyPathPresence hints(BLACK, 1024 * 1024, false, false, true);
                if (ok) {
                    position->do_move(check);
                    ok = hints.store_mate_hint(position->key());
                    position->undo_move(check);
                }
                HistoryGpsSearch search;
                const auto result = HistoryGpsSearchTestAccess::verify(search, *position, context, records, paths,
                                                                       path, node, hints, 3, 10000);
                return ok && sawRepeatedEscape && node.status == AttackNodeStatus::Ready
                    && result == HistoryGpsStatus::Complete && search.verified_short_mate_attempts() == 1
                    && search.verified_short_mate_hits() == 0 && position->sfen() == original;
            };
            tester.test("GPS mate-hint recheck rejects a twofold defense", repeatedDefense(true));
            tester.test("GPS mate-hint recheck rejects a fourfold defense", repeatedDefense(false));
        }
        {
            BoundedArena arena(4096);
            StudyDagMasks masks(arena);
            StudyDagContext first;
            first.path_size = 3; first.remaining = 7; first.game_ply = 20;
            StudyDagContext other = first;
            other.remaining = 5;
            ChildMask input, output;
            input.set(1); input.set(7);
            bool ok = masks.store(first, input) && masks.probe(first, output)
                   && output.test(1) && output.test(7) && output.count() == 2
                   && !masks.probe(other, output);
            ok = ok && masks.store(other, input) && masks.probe(other, output) && !masks.probe(first, output);
            auto opposite = other;
            opposite.attacker = WHITE;
            ok = ok && !masks.probe(opposite, output);
            auto collision = other;
            collision.digest.first ^= 1;
            collision.digest.second ^= std::uint64_t{1} << 47; // 異なるダイジェストで索引を一致させる。
            ok = ok && !masks.probe(collision, output) && masks.store(collision, input)
                 && masks.probe(collision, output) && !masks.probe(other, output);
            input.set(64);
            ok = ok && !masks.store(collision, input) && !masks.probe(collision, output);
            masks.clear();
            ok = ok && !masks.probe(first, output) && arena.used() <= arena.capacity();
            BoundedArena noSpace(0);
            StudyDagMasks unavailable(noSpace);
            input = 1;
            ok = ok && !unavailable.store(first, input) && !unavailable.probe(first, output);
            tester.test("GPS bounded DAG masks isolate history and reject extended flags", ok);
        }
        {
            BoundedArena arena(4096);
            StudyDagMasks masks(arena);
            StudyDagContext context;
            context.path_size = 1; context.remaining = 3; context.game_ply = 1;
            const std::vector<Move> canonical{make_move(SQ_55, SQ_54, B_SILVER),
                                               make_move(SQ_55, SQ_56, B_SILVER),
                                               make_move(SQ_55, SQ_45, B_SILVER)};
            const std::vector<Move> reordered{canonical[2], canonical[0], canonical[1]};
            const auto order = RecordMoveOrder::make(canonical, reordered);
            Record flags;
            flags.dag_moves.set(0);
            bool ok = order && order->to_canonical(flags) && flags.dag_moves.test(2)
                   && masks.store(context, flags.dag_moves);
            Record restored;
            ok = ok && masks.probe(context, restored.dag_moves) && order->to_ordered(restored)
                 && restored.dag_moves.count() == 1 && restored.dag_moves.test(0);
            tester.test("GPS study DAG masks survive move-order changes", ok);
        }
        {
            auto root = std::make_unique<Position>();
            const bool set = !root->set(StartSFEN).has_value();
            const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*root)};
            HistorySearchContext context(32, 2);
            context.set_digest_tracking(true);
            bool ok = set && context.start(*root, history, BLACK, 0, 1) == HistoryStatus::Ready;
            const auto rootDigest = context.path_digest();
            ok = ok && rootDigest == HistorySearchContext::digest_of(history);
            const MoveList<LEGAL_ALL> moves(*root);
            if (ok && moves.size()) {
                const auto status = context.visit_child(*root, *moves.begin(), [&](HistoryStatus state) {
                    auto expected = history;
                    expected.emplace_back(*root);
                    ok = ok && state == HistoryStatus::Ready
                         && context.path_digest() == HistorySearchContext::digest_of(expected);
                });
                ok = ok && status == HistoryStatus::Ready && context.path_digest() == rootDigest;
            } else ok = false;
            tester.test("GPS exact history can track and restore study digest", ok);
        }
        {
            BoundedArena arena(4 * 1024 * 1024);
            BoundedBoardMap<unsigned> map(&arena);
            unsigned* first = map.get_or_create(HASH_KEY(1));
            bool ok = first != nullptr;
            if (first) *first = 12345;
            for (u64 key = 2; key <= 10000; ++key) {
                auto* value = map.get_or_create(HASH_KEY(key));
                if (!value) { ok = false; break; }
                *value = static_cast<unsigned>(key);
            }
            ok = ok && first && *first == 12345 && map.find(HASH_KEY(1)) == first
                    && map.get_or_create(HASH_KEY(1)) == first;
            for (u64 key = 2; key <= 10000 && ok; ++key) {
                const auto* value = map.find(HASH_KEY(key));
                ok = value && *value == key;
            }
            ok = ok && map.erase(HASH_KEY(5000)) && !map.find(HASH_KEY(5000))
                 && !map.erase(HASH_KEY(5000)) && map.find(HASH_KEY(1)) == first;
            map.clear();
            ok = ok && !map.find(HASH_KEY(1)) && map.get_or_create(HASH_KEY(1));
            BoundedArena tiny(65536);
            BoundedBoardMap<unsigned> limited(&tiny);
            unsigned count = 0;
            while (count < 10000) {
                auto* value = limited.get_or_create(HASH_KEY(count + 1));
                if (!value) break;
                *value = ++count;
            }
            ok = ok && count > 0 && count < 10000;
            for (unsigned key = 1; key <= count && ok; ++key) {
                const auto* value = limited.find(HASH_KEY(key));
                ok = value && *value == key;
            }
            tester.test("GPS board-key index rehash preserves records and pointers", ok);
        }
        {
            // 全キーが同じバケットに入り、連結リスト途中の既存値を探す。
            BoundedArena arena(65536);
            BoundedBoardMap<unsigned> map(&arena, 1);
            auto* first = map.get_or_create(HASH_KEY(1));
            auto* second = map.get_or_create(HASH_KEY(2));
            auto* third = map.get_or_create(HASH_KEY(3));
            if (first) *first = 11;
            if (second) *second = 22;
            if (third) *third = 33;
            const bool same = first && second && third && map.get_or_create(HASH_KEY(1)) == first
                           && map.get_or_create(HASH_KEY(2)) == second && map.get_or_create(HASH_KEY(3)) == third
                           && *first == 11 && *second == 22 && *third == 33;
            tester.test("GPS board-key index reuses entries in a collision chain", same);
        }
        {
            BoundedArena arena(8 * 1024 * 1024);
            ConcurrentPositionRecordTable table(arena);
            const HASH_KEY board(2);
            const Hand pawn = PIECE_TO_HAND[PAWN];
            Record first(HAND_ZERO, pawn), second(pawn, HAND_ZERO), otherAttack(HAND_ZERO, pawn);
            first.proof_disproof = ProofDisproof(3, 4);
            first.node_count = 23;
            second.proof_disproof = ProofDisproof(5, 6);
            otherAttack.proof_disproof = ProofDisproof(7, 8);
            bool ok = table.available() && table.store(board, BLACK, first)
                   && table.store(board, BLACK, second) && table.store(board, WHITE, otherAttack);
            Record read;
            ok = ok && table.size() == 3 && table.probe_exact(board, BLACK, HAND_ZERO, pawn, read)
                 && read.proof_disproof == first.proof_disproof
                 && table.probe_exact(board, BLACK, pawn, HAND_ZERO, read)
                 && read.proof_disproof == second.proof_disproof
                 && table.probe_exact(board, WHITE, HAND_ZERO, pawn, read)
                 && read.proof_disproof == otherAttack.proof_disproof;
            ok = ok && table.contains(board, BLACK, HAND_ZERO)
                 && table.contains(board, BLACK, pawn)
                 && !table.contains(board, WHITE, pawn)
                 && table.estimate_node_count(board, BLACK, HAND_ZERO) == 23
                 && table.estimate_node_count(HASH_KEY(4), BLACK, HAND_ZERO) == 0
                 && !table.update_predecessor(HASH_KEY(4), BLACK, HAND_ZERO, Move::none(), NO_PIECE, false);
            const Move predecessor = make_move(SQ_55, SQ_54, B_KING);
            ok = ok && table.update_predecessor(board, BLACK, HAND_ZERO, predecessor, NO_PIECE, true)
                 && table.probe_exact(board, BLACK, HAND_ZERO, pawn, read)
                 && read.last_move == predecessor && read.dag_terminal
                 && table.probe_exact(board, WHITE, HAND_ZERO, pawn, read)
                 && !read.dag_terminal;
            table.set_parallel(true);
            ok = ok && table.set_working(board, BLACK, HAND_ZERO, pawn, 0, true)
                 && !table.set_working(board, BLACK, HAND_ZERO, pawn, 0, true)
                 && table.collect(100) == 2 && table.size() == 1;
            first.solved.set(1);
            Record newer = first;
            newer.solved.reset();
            newer.solved.set(2);
            ok = ok && table.store(board, BLACK, first) && table.store(board, BLACK, newer)
                 && table.probe_exact(board, BLACK, HAND_ZERO, pawn, read)
                 && read.solved.test(1) && read.solved.test(2) && read.working_threads == 1;
            Record finalRecord(HAND_ZERO, pawn);
            finalRecord.proof_disproof = ProofDisproof::no_checkmate();
            finalRecord.set_disproof_pieces(HAND_ZERO);
            ok = ok && table.store(board, BLACK, finalRecord) && table.store(board, BLACK, first)
                 && table.probe_exact(board, BLACK, HAND_ZERO, pawn, read)
                 && read.proof_disproof.is_checkmate_fail() && read.working_threads == 1
                 && table.store(board, BLACK, first, 0)
                 && table.probe_exact(board, BLACK, HAND_ZERO, pawn, read)
                 && read.proof_disproof.is_checkmate_fail() && read.working_threads == 0
                 && table.collect(100) == 0;
            table.clear();
            ok = ok && table.size() == 0 && arena.used() == 0;
            tester.test("GPS shared position table isolates hands and attackers and protects records", ok);
        }
#if !defined(__EMSCRIPTEN__)
        {
            BoundedArena arena(8 * 1024 * 1024);
            ConcurrentPositionRecordTable table(arena, true);
            const HASH_KEY board(42);
            std::atomic<bool> ok{table.available()};
            std::atomic<unsigned> entered{0};
            std::vector<std::thread> workers;
            for (unsigned id = 0; id < 4; ++id)
                workers.emplace_back([&, id] {
                    if (!table.set_working(board, BLACK, HAND_ZERO, HAND_ZERO, id, true)) ok.store(false);
                    entered.fetch_add(1, std::memory_order_release);
                    while (entered.load(std::memory_order_acquire) < 4) std::this_thread::yield();
                    Record value(HAND_ZERO, HAND_ZERO);
                    value.proof_disproof = ProofDisproof(2 + id, 3 + id);
                    value.solved.set(id);
                    if (!table.store(board, BLACK, value, int(id))) ok.store(false);
                });
            for (auto& worker : workers) worker.join();
            Record result;
            bool merged = table.probe_exact(board, BLACK, HAND_ZERO, HAND_ZERO, result)
                       && result.working_threads == 0;
            for (unsigned id = 0; id < 4; ++id) merged &= result.solved.test(id);
            tester.test("GPS shared position table merges simultaneous worker updates", ok.load() && merged);
        }
#endif
        {
            StudyPathPresence seen(BLACK, 4096);
            const HASH_KEY first(1), second(2);
            const Hand pawn = PIECE_TO_HAND[PAWN];
            bool ok = !seen.contains(first, HAND_ZERO) && seen.observe(first, HAND_ZERO)
                   && seen.observe(first, HAND_ZERO) && seen.size() == 1
                   && seen.observe(first, pawn) && seen.observe(second, HAND_ZERO)
                   && seen.contains(first, HAND_ZERO) && seen.contains(first, pawn)
                   && !seen.contains(second, pawn) && seen.size() == 3;
            bool full = false;
            for (u64 key = 3; key < 10000; ++key) {
                if (!seen.observe(HASH_KEY(key), HAND_ZERO)) {
                    full = !seen.contains(HASH_KEY(key), HAND_ZERO);
                    break;
                }
            }
            ok = ok && full && seen.contains(first, HAND_ZERO) && seen.contains(first, pawn)
                 && seen.used_bytes() <= seen.capacity_bytes();
            seen.clear();
            ok = ok && seen.size() == 0 && !seen.contains(first, HAND_ZERO)
                 && seen.observe(first, HAND_ZERO) && seen.contains(first, HAND_ZERO);
            StudyPathPresence empty(WHITE, 0);
            tester.test("GPS bounded path presence isolates keys and survives exhaustion",
                        ok && !empty.observe(first, HAND_ZERO) && !empty.contains(first, HAND_ZERO));
        }
        {
            StudyPathPresence seen(BLACK, 4096);
            const HASH_KEY root(1), trigger1(100001), trigger2(100002), trigger3(100003);
            std::uint64_t nodes = 0, key = 2;
            const auto fill = [&] {
                while (key < 100000 && seen.observe(HASH_KEY(key), HAND_ZERO)) ++key;
            };
            bool ok = true;
            {
                StudyPathPresence::Visit outer(seen, root, HAND_ZERO, nodes);
                {
                    StudyPathPresence::Visit inner(seen, root, HAND_ZERO, nodes);
                    fill();
                    const auto generation = seen.generation();
                    StudyPathPresence::Visit added(seen, trigger1, HAND_ZERO, nodes);
                    ok = outer.entered() && inner.entered() && added.entered()
                      && seen.generation() > generation && seen.contains(root, HAND_ZERO);
                }
                fill();
                StudyPathPresence::Visit added(seen, trigger2, HAND_ZERO, nodes);
                ok = ok && added.entered() && seen.contains(root, HAND_ZERO);
            }
            fill();
            StudyPathPresence::Visit added(seen, trigger3, HAND_ZERO, nodes);
            ok = ok && added.entered() && !seen.contains(root, HAND_ZERO)
                 && seen.collections() >= 3 && seen.collected() > 0 && seen.used_bytes() <= seen.capacity_bytes();
            tester.test("GPS path presence GC preserves nested active visits", ok);
        }
        {
            StudyPathPresence seen(BLACK, 4096);
            const HASH_KEY hot(1), cold(2), trigger(100001);
            std::uint64_t nodes = 0;
            {
                StudyPathPresence::Visit visit(seen, hot, HAND_ZERO, nodes);
                nodes += 11;
            }
            bool ok = seen.observe(cold, HAND_ZERO);
            for (u64 key = 3; key < 100000; ++key)
                if (!seen.observe(HASH_KEY(key), HAND_ZERO)) break;
            StudyPathPresence::Visit added(seen, trigger, HAND_ZERO, nodes);
            tester.test("GPS path presence GC retains larger completed subtrees",
                        ok && added.entered() && seen.collections() == 1 && seen.collected() > 0
                        && seen.contains(hot, HAND_ZERO) && !seen.contains(cold, HAND_ZERO));
        }
        {
            auto rootCheckPos = std::make_unique<Position>();
            const auto check = [&](const char* sfen, CycleRootStatus expected) {
                return !rootCheckPos->set(sfen).has_value() && check_cycle_root_structure(*rootCheckPos) == expected;
            };
            tester.test("GPS cycle root structural checks allow missing material and reject obvious invalidities",
                        check("4k4/9/9/9/9/9/9/9/4K4 b - 1", CycleRootStatus::Plausible)
                        && check("+P3k4/9/9/9/9/9/9/9/4K4 b - 1", CycleRootStatus::Plausible)
                        && check("4k4/9/9/9/9/9/9/4r4/4K4 b - 1", CycleRootStatus::Plausible)
                        && check("4k4/9/9/9/9/9/9/9/9 b - 1", CycleRootStatus::MissingKing)
                        && check("4k4/9/9/9/9/9/9/9/3KK4 b - 1", CycleRootStatus::ExtraKing)
                        && check("4k4/9/9/9/4P4/4P4/9/9/4K4 b - 1", CycleRootStatus::DoublePawn)
                        && check("P3k4/9/9/9/9/9/9/9/4K4 b - 1", CycleRootStatus::DeadPiece)
                        && check("4k4/9/9/9/9/9/9/9/p3K4 b - 1", CycleRootStatus::DeadPiece)
                        && check("4k4/9/9/9/9/9/9/9/4K4 b 3R 1", CycleRootStatus::TooManyPieces)
                        && check("4k4/4R4/9/9/9/9/9/9/4K4 b - 1", CycleRootStatus::OpponentInCheck));
        }
        const auto U = UnknownGraphEdge;
        const std::vector<CycleGraphNode> cycle{{true, true, {1}}, {false, true, {0}}};
        const std::vector<CycleGraphNode> optimistic{{true, true, {1}}, {false, true, {U}}};
        const std::vector<CycleGraphNode> refuted{{true, true, {1}}, {false, true, {U, 2}}, {true, true, {}}};
        const std::vector<CycleGraphNode> invalid{{true, true, {1}}, {true, true, {}}};
        std::atomic<bool> stopped{true};
        CycleGraphProgress graphProgress;
        const auto solvedOptimistic = solve_cycle_graph(optimistic, nullptr, &graphProgress);
        const auto indexedOptimistic = graphProgress.indexed.load(std::memory_order_relaxed);
        const auto propagatedOptimistic = graphProgress.propagated.load(std::memory_order_relaxed);
        tester.test("GPS cycle graph handles loops, unknown moves and stop",
                    solve_cycle_graph(cycle) == CycleGraphStatus::NoMate
                    && solvedOptimistic == CycleGraphStatus::Unknown
                    && indexedOptimistic == optimistic.size() && propagatedOptimistic == optimistic.size()
                    && solve_cycle_graph(refuted) == CycleGraphStatus::NoMate
                    && solve_cycle_graph(invalid) == CycleGraphStatus::Invalid
                    && solve_cycle_graph(cycle, &stopped) == CycleGraphStatus::Stopped);
        // 2攻方局面・2受方局面の全ての遷移集合と、各局面が未展開の組合せ。
        // 逆辺を使わない単純な不動点計算と比較し、途中不詰の単調性も確かめる。
        bool graphExhaustive = true;
        std::atomic<std::size_t> graphArenaUsage{0};
        BoundedArena graphArena(4096, &graphArenaUsage), tinyGraphArena(0);
        std::atomic<std::size_t> graphStorageUsage{0};
        BoundedArena graphStorage(4096, &graphStorageUsage);
        for (unsigned edges = 0; edges < (1u << 12) && graphExhaustive; ++edges)
        {
            std::vector<CycleGraphNode> complete(4);
            for (unsigned i = 0; i < 4; ++i)
            {
                complete[i].attacking = i < 2;
                complete[i].expanded = true;
                const unsigned bits = (edges >> (3 * i)) & 7;
                if (bits & 1) complete[i].children.push_back(i < 2 ? 2 : 0);
                if (bits & 2) complete[i].children.push_back(i < 2 ? 3 : 1);
                if (bits & 4) complete[i].children.push_back(U);
            }
            const auto completeStatus = solve_cycle_graph(complete);
            for (unsigned expanded = 0; expanded < 16 && graphExhaustive; ++expanded)
            {
                auto partial = complete;
                for (unsigned i = 0; i < 4; ++i)
                    if (!(expanded & (1u << i)))
                    {
                        partial[i].expanded = false;
                        partial[i].children.clear();
                    }
                bool winning[4] = {};
                bool changed;
                do
                {
                    changed = false;
                    for (unsigned i = 0; i < 4; ++i)
                    {
                        bool canWin = !partial[i].expanded || !partial[i].attacking;
                        if (partial[i].expanded)
                            for (auto child : partial[i].children)
                            {
                                const bool childWins = child == U || winning[child];
                                if (partial[i].attacking) canWin |= childWins;
                                else canWin &= childWins;
                            }
                        if (canWin && !winning[i]) { winning[i] = true; changed = true; }
                    }
                } while (changed);
                const auto status = solve_cycle_graph(partial);
                const auto bounded = solve_cycle_graph_bounded(partial, graphArena);
                {
                    BoundedCycleGraph stored(graphStorage, partial.size());
                    for (const auto& node : partial)
                        graphExhaustive &= stored.add_node(node.attacking) == BoundedGraphStatus::Added;
                    if (graphExhaustive)
                        for (std::size_t i = 0; i < partial.size(); ++i)
                        {
                            for (auto child : partial[i].children)
                                graphExhaustive &= stored.add_edge(i, child) == BoundedGraphStatus::Added;
                            if (partial[i].expanded) graphExhaustive &= stored.finish(i);
                        }
                    if (graphExhaustive)
                    {
                        const auto storedResult = solve_cycle_graph_bounded(stored, graphArena);
                        graphExhaustive &= !storedResult.memory_limit && storedResult.status == status;
                    }
                }
                graphExhaustive &= graphStorageUsage.load(std::memory_order_relaxed) == 0;
                graphExhaustive &= !bounded.memory_limit && bounded.status == status
                               && graphArenaUsage.load(std::memory_order_relaxed) == 0
                               && status == (winning[0] ? CycleGraphStatus::Unknown : CycleGraphStatus::NoMate)
                               && (status != CycleGraphStatus::NoMate || completeStatus == CycleGraphStatus::NoMate);
            }
        }
        tester.test("GPS cycle graph agrees with exhaustive partial-graph fixed points", graphExhaustive);
        const auto boundedTiny = solve_cycle_graph_bounded(cycle, tinyGraphArena);
        const auto boundedStop = solve_cycle_graph_bounded(cycle, graphArena, &stopped);
        const auto boundedInvalid = solve_cycle_graph_bounded(invalid, graphArena);
        tester.test("GPS bounded cycle solver handles capacity, stop and invalid graph",
                    boundedTiny.memory_limit && boundedTiny.status == CycleGraphStatus::Unknown
                    && boundedStop.status == CycleGraphStatus::Stopped && !boundedStop.memory_limit
                    && boundedInvalid.status == CycleGraphStatus::Invalid && !boundedInvalid.memory_limit
                    && graphArenaUsage.load(std::memory_order_relaxed) == 0);
        std::vector<CycleGraphNode> largeGraph(128);
        for (std::size_t i = 0; i < largeGraph.size(); ++i)
        {
            auto& node = largeGraph[i];
            node.attacking = i < 64;
            node.expanded = true;
            for (std::size_t j = 0; j < 7; ++j)
                node.children.push_back((i * 17 + j * 31) % 64 + (node.attacking ? 64 : 0));
            if (i % 5 == 0) node.children.push_back(U);
        }
        BoundedArena largeGraphArena(32768), smallGraphArena(256);
        const auto largeBounded = solve_cycle_graph_bounded(largeGraph, largeGraphArena);
        const auto insufficientGraph = solve_cycle_graph_bounded(largeGraph, smallGraphArena);
        tester.test("GPS bounded cycle solver agrees on larger graph and rejects small arena",
                    !largeBounded.memory_limit && largeBounded.status == solve_cycle_graph(largeGraph)
                    && insufficientGraph.memory_limit && insufficientGraph.status == CycleGraphStatus::Unknown);
        {
            std::atomic<std::size_t> sharedUsage{0};
            BoundedArena storageArena(4096, &sharedUsage);
            BoundedCycleGraph graph(storageArena, 2);
            bool valid = graph.add_node(true) == BoundedGraphStatus::Added
                      && graph.add_node(false) == BoundedGraphStatus::Added
                      && graph.add_node(true) == BoundedGraphStatus::Limit
                      && graph.add_edge(0, 0) == BoundedGraphStatus::Invalid;
            for (int i = 0; i < 20; ++i) valid &= graph.add_edge(0, 1) == BoundedGraphStatus::Added;
            valid &= graph.add_edge(1, 0) == BoundedGraphStatus::Added
                  && graph.mark_frontier(0) && graph.finish(0) && graph.finish(1)
                  && !graph.finish(0) && graph[0].children.size() == 21;
            const auto beforeSolve = sharedUsage.load(std::memory_order_relaxed);
            const auto solved = solve_cycle_graph_bounded(graph, storageArena);
            tester.test("GPS bounded graph retains edges and treats frontier as optimistic",
                        valid && !solved.memory_limit && solved.status == CycleGraphStatus::Unknown
                        && sharedUsage.load(std::memory_order_relaxed) == beforeSolve);
        }
        {
            BoundedArena limitedStorage(1024), solverArena(4096);
            BoundedCycleGraph graph(limitedStorage, 2);
            bool valid = graph.add_node(true) == BoundedGraphStatus::Added
                      && graph.add_node(false) == BoundedGraphStatus::Added;
            valid &= graph.add_edge(1, 0) == BoundedGraphStatus::Added && graph.finish(1);
            BoundedGraphStatus added = BoundedGraphStatus::Added;
            for (int i = 0; i < 100 && added == BoundedGraphStatus::Added; ++i) added = graph.add_edge(0, 1);
            valid &= added == BoundedGraphStatus::Limit && graph.finish(0);
            const auto solved = solve_cycle_graph_bounded(graph, solverArena);
            tester.test("GPS bounded graph keeps frontier when edge storage is exhausted",
                        valid && !solved.memory_limit && solved.status == CycleGraphStatus::Unknown);
        }
        std::atomic<std::size_t> positionArenaUsage{0};
        bool boundedPositionsOk = true;
        {
            BoundedArena positionArena(16384, &positionArenaUsage);
            {
                BoundedCyclePositions positions(positionArena, 100);
                for (std::size_t i = 0; i < 100; ++i)
                {
                    const auto sfen = std::to_string(i) + "/board b P 1";
                    const auto added = positions.get_or_insert(sfen);
                    const auto existing = positions.get_or_insert(std::to_string(i) + "/board b P 93");
                    boundedPositionsOk &= added.status == CyclePositionStatus::Inserted && added.index == i
                                       && existing.status == CyclePositionStatus::Existing && existing.index == i
                                       && positions.position(i) == sfen;
                }
                boundedPositionsOk &= positions.size() == 100 && positions.position(100).empty()
                                   && positions.get_or_insert("different b - 1").status == CyclePositionStatus::Limit
                                   && positions.get_or_insert("0/board b P 2").status == CyclePositionStatus::Existing
                                   && positions.get_or_insert("missing-move-number").status == CyclePositionStatus::Invalid;
            }
            boundedPositionsOk &= positionArenaUsage.load(std::memory_order_relaxed) == 0;
            BoundedCyclePositions tinyPositions(positionArena, 10000);
            for (std::size_t i = 0; i < 10000; ++i)
            {
                const auto value = std::to_string(i) + "/board b P 1";
                const auto added = tinyPositions.get_or_insert(value);
                if (added.status == CyclePositionStatus::Limit)
                {
                    boundedPositionsOk &= tinyPositions.size() == i
                                       && tinyPositions.get_or_insert("0/board b P 7").status == CyclePositionStatus::Existing;
                    break;
                }
                boundedPositionsOk &= added.status == CyclePositionStatus::Inserted && added.index == i;
            }
        }
        tester.test("GPS bounded position index preserves identities and handles capacity", boundedPositionsOk
                    && positionArenaUsage.load(std::memory_order_relaxed) == 0);
        auto graphPos = std::make_unique<Position>();
        const bool graphSet = !graphPos->set("4k4/9/9/9/9/9/9/9/4K4 b - 1").has_value();
        const auto original = graphPos->sfen();
        const auto graph = analyze_cycle_graph(*graphPos, 10, nullptr, 0, &graphProgress);
        const auto graphExpanded = graphProgress.expanded.load(std::memory_order_relaxed);
        const auto graphIndexed = graphProgress.indexed.load(std::memory_order_relaxed);
        const auto graphStopped = analyze_cycle_graph(*graphPos, 10, &stopped, 0, &graphProgress);
        std::atomic<std::size_t> sharedGraphUsage{0};
        BoundedArena sharedGraphArena(1024 * 1024, &sharedGraphUsage), zeroGraphArena(0);
        CycleGraphProgress sharedGraphProgress;
        const auto sharedGraph = analyze_bounded_cycle_graph(*graphPos, sharedGraphArena, 100, 100, nullptr, &sharedGraphProgress);
        const bool sharedGraphProgressOk = sharedGraphProgress.expanded.load(std::memory_order_relaxed) == 1
                                        && sharedGraphProgress.indexed.load(std::memory_order_relaxed) == 1
                                        && sharedGraphProgress.propagated.load(std::memory_order_relaxed) == 0
                                        && sharedGraphProgress.arena_capacity.load(std::memory_order_relaxed) == sharedGraphArena.capacity()
                                        && !sharedGraphProgress.arena_usage_available.load(std::memory_order_relaxed)
                                        && !sharedGraphProgress.arena_peak_available.load(std::memory_order_relaxed);
        const auto noGraphMemory = analyze_bounded_cycle_graph(*graphPos, zeroGraphArena, 100, 100);
        const auto sharedStopped = analyze_bounded_cycle_graph(*graphPos, sharedGraphArena, 100, 100, &stopped, &sharedGraphProgress);
        tester.test("GPS shared-arena graph handles no mate, memory exhaustion and stop",
                    sharedGraph.status == CycleGraphStatus::NoMate && !sharedGraph.limit_reached
                    && sharedGraph.states == 1 && sharedGraph.edges == 0 && sharedGraphProgressOk
                    && sharedGraphProgress.expanded.load(std::memory_order_relaxed) == 0
                    && sharedGraphProgress.indexed.load(std::memory_order_relaxed) == 0
                    && sharedGraphProgress.propagated.load(std::memory_order_relaxed) == 0
                    && noGraphMemory.status == CycleGraphStatus::Unknown && noGraphMemory.limit_reached
                    && sharedStopped.status == CycleGraphStatus::Stopped && !sharedStopped.limit_reached
                    && sharedGraphUsage.load(std::memory_order_relaxed) == 0 && graphPos->sfen() == original);
        {
            CycleGraphProgress observedProgress;
            BoundedArena observedArena(1024 * 1024, &observedProgress.arena_used, &observedProgress.arena_peak);
            void* retained = observedArena.allocate(64);
            const auto retainedUsage = observedProgress.arena_used.load(std::memory_order_relaxed);
            const auto observed = analyze_bounded_cycle_graph(*graphPos, observedArena, 100, 100, nullptr, &observedProgress);
            const bool usagePreserved = retained && retainedUsage > 0
                && observedProgress.arena_used.load(std::memory_order_relaxed) == retainedUsage
                && observedProgress.arena_capacity.load(std::memory_order_relaxed) == observedArena.capacity()
                && observedProgress.arena_usage_available.load(std::memory_order_relaxed)
                && observedProgress.arena_peak_available.load(std::memory_order_relaxed)
                && observedProgress.arena_peak.load(std::memory_order_relaxed) > retainedUsage
                && observedProgress.arena_peak.load(std::memory_order_relaxed) <= observedArena.capacity();
            observedArena.release(retained);
            tester.test("GPS shared cycle progress reports arena use and retained allocations",
                        observed.status == CycleGraphStatus::NoMate && usagePreserved
                        && observedProgress.arena_used.load(std::memory_order_relaxed) == 0);
        }
        tester.test("GPS cycle graph analyzes and restores a no-check position",
                    graphSet && graph.status == CycleGraphStatus::NoMate && graph.states == 1
                    && graph.frontier == 0 && graphExpanded == 1 && graphIndexed == 1
                    && graphStopped.status == CycleGraphStatus::Stopped
                    && graphProgress.expanded.load(std::memory_order_relaxed) == 0
                    && graphProgress.indexed.load(std::memory_order_relaxed) == 0
                    && graphProgress.propagated.load(std::memory_order_relaxed) == 0
                    && graphProgress.witness.load(std::memory_order_relaxed) == 0
                    && graphPos->sfen() == original);
        const bool mateSet = !graphPos->set("4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1").has_value();
        const auto mateSfen = graphPos->sfen();
        {
            BoundedArena realPositionArena(4096);
            BoundedCyclePositions realPositions(realPositionArena, 2);
            const auto first = realPositions.get_or_insert(original);
            const auto second = realPositions.get_or_insert(mateSfen);
            const auto same = realPositions.get_or_insert(original.substr(0, original.rfind(' ')) + " 121");
            tester.test("GPS bounded position index handles real SFEN and changed move number",
                        first.status == CyclePositionStatus::Inserted && first.index == 0
                        && second.status == CyclePositionStatus::Inserted && second.index == 1
                        && same.status == CyclePositionStatus::Existing && same.index == 0
                        && realPositions.position(0) == original && realPositions.position(1) == mateSfen);
        }
        const auto sharedMate = analyze_bounded_cycle_graph(*graphPos, sharedGraphArena, 1000, 1000);
        const auto sharedStateLimit = analyze_bounded_cycle_graph(*graphPos, sharedGraphArena, 1, 1000);
        const auto sharedEdgeLimit = analyze_bounded_cycle_graph(*graphPos, sharedGraphArena, 1000, 1);
        tester.test("GPS shared-arena graph never reports a mate position as no mate",
                    sharedMate.status == CycleGraphStatus::Unknown && graphPos->sfen() == mateSfen
                    && sharedStateLimit.status == CycleGraphStatus::Unknown && sharedStateLimit.limit_reached
                    && sharedEdgeLimit.status == CycleGraphStatus::Unknown && sharedEdgeLimit.limit_reached
                    && sharedGraphUsage.load(std::memory_order_relaxed) == 0);
        const auto limitedGraph = analyze_cycle_graph(*graphPos, 1);
        const auto edgeLimitedGraph = analyze_cycle_graph(*graphPos, 100, nullptr, 1);
        const auto sharedExpandedLimit = analyze_bounded_cycle_graph(*graphPos, sharedGraphArena, 1000, 1000,
                                                                      nullptr, nullptr, 0, nullptr, 1);
        const auto graphExpandedLimit = analyze_cycle_graph(*graphPos, 1000, nullptr, 1000, nullptr, 0, nullptr, nullptr, 1);
        tester.test("GPS cycle expansion limit keeps discovered states optimistic",
                    sharedExpandedLimit.status == CycleGraphStatus::Unknown && sharedExpandedLimit.limit_reached
                    && sharedExpandedLimit.expanded == 1 && sharedExpandedLimit.states > 1
                    && graphExpandedLimit.status == CycleGraphStatus::Unknown && graphExpandedLimit.expanded == 1
                    && graphExpandedLimit.states > 1 && graphExpandedLimit.frontier > 0
                    && sharedGraphUsage.load(std::memory_order_relaxed) == 0 && graphPos->sfen() == mateSfen);
        tester.test("GPS cycle graph keeps an unexpanded mate unknown",
                    mateSet && limitedGraph.status == CycleGraphStatus::Unknown && limitedGraph.states == 1
                    && limitedGraph.frontier > 0 && edgeLimitedGraph.status == CycleGraphStatus::Unknown
                    && edgeLimitedGraph.edge_limit_reached && edgeLimitedGraph.edges <= edgeLimitedGraph.states + 1
                    && graphPos->sfen() == mateSfen);
        const bool earlySet = !graphPos->set("ln1g4l/1ks6/1pp2pn1p/p2p1+R3/6+R2/P1s3P1P/1P1P2N2/2K6/LN2S3L b B2G3Pbgs4p 1").has_value();
        const auto earlySfen = graphPos->sfen();
        const auto fullGraph = analyze_cycle_graph(*graphPos, 5000, nullptr, 5000);
        std::vector<std::string> graphWitness;
        const auto earlyGraph = analyze_cycle_graph(*graphPos, 5000, nullptr, 5000, &graphProgress, 256, &graphWitness);
        const bool witnessPresent = !graphWitness.empty() && graphWitness.front() == earlySfen;
        BoundedArena earlySharedArena(4 * 1024 * 1024);
        CycleGraphProgress earlySharedProgress;
        std::vector<std::string> sharedWitness;
        const auto sharedEarly = analyze_bounded_cycle_graph(*graphPos, earlySharedArena, 5000, 5000,
                                                            nullptr, &earlySharedProgress, 256, &sharedWitness);
        tester.test("GPS shared cycle graph proves no mate during expansion",
                    sharedEarly.status == CycleGraphStatus::NoMate && sharedEarly.early_proven
                    && sharedEarly.early_checks > 0 && sharedEarly.expanded < sharedEarly.states
                    && !sharedWitness.empty() && sharedWitness.front() == earlySfen
                    && earlySharedProgress.expanded.load(std::memory_order_relaxed) == sharedEarly.expanded
                    && earlySharedProgress.indexed.load(std::memory_order_relaxed) == sharedEarly.states
                    && earlySharedProgress.witness.load(std::memory_order_relaxed) == sharedWitness.size()
                    && graphPos->sfen() == earlySfen);
        const auto stoppedSharedWitness = analyze_bounded_cycle_graph(*graphPos, earlySharedArena, 5000, 5000,
                                                                      &stopped, nullptr, 256, &sharedWitness);
        tester.test("GPS shared cycle witness is cleared after stop",
                    stoppedSharedWitness.status == CycleGraphStatus::Stopped && sharedWitness.empty());
        tester.test("GPS cycle graph proves no mate before expanding the full graph",
                    earlySet && fullGraph.status == CycleGraphStatus::NoMate
                    && earlyGraph.status == fullGraph.status && earlyGraph.early_proven
                    && earlyGraph.early_checks > 0 && earlyGraph.expanded < earlyGraph.states
                    && earlyGraph.expanded < fullGraph.expanded
                    && graphProgress.expanded.load(std::memory_order_relaxed) == earlyGraph.expanded
                    && graphProgress.indexed.load(std::memory_order_relaxed) == earlyGraph.states
                    && graphProgress.witness.load(std::memory_order_relaxed) == graphWitness.size()
                    && graphPos->sfen() == earlySfen && witnessPresent);
        std::vector<std::string> limitedWitness, limitedSharedWitness;
        const auto cappedGraph = analyze_cycle_graph(*graphPos, 5000, nullptr, 5000, nullptr, 0,
                                                      &limitedWitness, nullptr, earlyGraph.expanded);
        const auto cappedShared = analyze_bounded_cycle_graph(*graphPos, earlySharedArena, 5000, 5000,
                                                              nullptr, nullptr, 0, &limitedSharedWitness,
                                                              earlyGraph.expanded);
        tester.test("GPS cycle graph proves no mate at expansion limit",
                    earlyGraph.expanded > 0 && cappedGraph.status == CycleGraphStatus::NoMate
                    && cappedShared.status == cappedGraph.status && cappedShared.limit_reached
                    && cappedGraph.expanded == earlyGraph.expanded && cappedShared.expanded == cappedGraph.expanded
                    && cappedGraph.states > cappedGraph.expanded && cappedShared.states == cappedGraph.states
                    && !cappedGraph.early_proven && !cappedShared.early_proven
                    && !limitedWitness.empty() && limitedWitness == limitedSharedWitness
                    && graphPos->sfen() == earlySfen);
        BoundedArena graphWorkArena(1024 * 1024), smallWorkArena(256);
        const auto boundedReal = analyze_cycle_graph(*graphPos, 5000, nullptr, 5000, nullptr, 256, nullptr, &graphWorkArena);
        const auto limitedReal = analyze_cycle_graph(*graphPos, 5000, nullptr, 5000, nullptr, 256, nullptr, &smallWorkArena);
        const auto unsupportedWitness = analyze_cycle_graph(*graphPos, 5000, nullptr, 5000, nullptr, 256,
                                                            &graphWitness, &graphWorkArena);
        tester.test("GPS bounded cycle work matches real graph and stops on limit",
                    boundedReal.status == earlyGraph.status && boundedReal.early_proven == earlyGraph.early_proven
                    && boundedReal.states == earlyGraph.states && boundedReal.edges == earlyGraph.edges
                    && !boundedReal.work_limit_reached && limitedReal.status == CycleGraphStatus::Unknown
                    && limitedReal.work_limit_reached && unsupportedWitness.status == CycleGraphStatus::Invalid
                    && graphWitness.empty() && graphPos->sfen() == earlySfen);
        // 後続の停止テストに使う、完全な証明集合を再生成する。
        const auto earlyWitnessAgain = analyze_cycle_graph(*graphPos, 5000, nullptr, 5000, nullptr, 256, &graphWitness);
        tester.test("GPS cycle witness can be regenerated after unsupported request",
                    earlyWitnessAgain.status == CycleGraphStatus::NoMate && graphWitness.size() > 1);
#if !defined(__EMSCRIPTEN__)
        std::atomic<bool> witnessStop{false}, witnessDone{false};
        CycleGraphProgress witnessProgress;
        CycleGraphResult liveWitnessResult;
        std::vector<std::string> liveWitness;
        std::thread witnessWorker([&] {
            liveWitnessResult = analyze_cycle_graph(*graphPos, 5000, &witnessStop, 5000, &witnessProgress, 256, &liveWitness);
            witnessDone.store(true, std::memory_order_release);
        });
        while (!witnessProgress.witness.load(std::memory_order_relaxed)
               && !witnessDone.load(std::memory_order_acquire))
            std::this_thread::yield();
        witnessStop.store(true, std::memory_order_relaxed);
        witnessWorker.join();
        tester.test("GPS cycle witness stop keeps only complete results",
                    witnessProgress.witness.load(std::memory_order_relaxed) > 0
                    && ((liveWitnessResult.status == CycleGraphStatus::Stopped && liveWitness.empty())
                        || (liveWitnessResult.status == CycleGraphStatus::NoMate && liveWitness == graphWitness))
                    && graphPos->sfen() == earlySfen);
#endif // !defined(__EMSCRIPTEN__)
        const auto witnessStopped = analyze_cycle_graph(*graphPos, 5000, &stopped, 5000, nullptr, 256, &graphWitness);
        tester.test("GPS cycle graph clears witness on stop",
                    witnessStopped.status == CycleGraphStatus::Stopped && graphWitness.empty());
        const bool cycleSet = !graphPos->set("k8/9/9/9/9/9/9/9/K8 b PLN 1").has_value();
        const auto cycleSfen = graphPos->sfen();
        BoundedArena frontierArena(4 * 1024 * 1024);
        const auto sharedFrontier = analyze_bounded_cycle_graph(*graphPos, frontierArena, 5000, 5000);
        tester.test("GPS shared-arena graph proves no mate despite an edge limit",
                    cycleSet && sharedFrontier.status == CycleGraphStatus::NoMate && sharedFrontier.limit_reached
                    && sharedFrontier.edges == 5000 && graphPos->sfen() == cycleSfen);
        EngineSearchConfig fallbackConfig;
        fallbackConfig.nodes_limit = 5000;
        fallbackConfig.depth_limit = 50;
        fallbackConfig.short_search = staged_dag_oracle_config();
        constexpr std::size_t mb = 1024 * 1024;
        fallbackConfig.table_limits.position_record_bytes = 4 * mb;
        fallbackConfig.table_limits.path_record_bytes = 3 * mb;
        fallbackConfig.table_limits.path_twin_bytes = mb;
        fallbackConfig.path_collection = {3 * mb / 512, 64};
        fallbackConfig.record_collection = {4 * mb / 512, 64, 10};
        ExperimentalSolver fallbackSolver;
        const auto withoutFallback = run_engine_search(*graphPos, fallbackSolver, fallbackConfig);
        fallbackConfig.cycle_fallback = {20000, 20000, false};
        const auto unconfirmedRoot = run_engine_search(*graphPos, fallbackSolver, fallbackConfig);
        fallbackConfig.cycle_fallback = {20000, 0, true};
        const auto missingEdgeLimit = run_engine_search(*graphPos, fallbackSolver, fallbackConfig);
        fallbackConfig.cycle_fallback = {0, 20000, true};
        const auto missingStateLimit = run_engine_search(*graphPos, fallbackSolver, fallbackConfig);
        fallbackConfig.cycle_fallback = {20000, 20000, false};
        fallbackConfig.cycle_fallback.assume_legal_root = true;
        std::atomic<std::uint64_t> fallbackProgress{0};
        const auto withFallback = run_engine_search(*graphPos, fallbackSolver, fallbackConfig, nullptr, &fallbackProgress,
                                                    nullptr, nullptr, &graphProgress);
        const auto fallbackExpanded = graphProgress.expanded.load(std::memory_order_relaxed);
        const auto fallbackIndexed = graphProgress.indexed.load(std::memory_order_relaxed);
        fallbackConfig.nodes_limit = 1;
        const auto limitedFallback = run_engine_search(*graphPos, fallbackSolver, fallbackConfig, nullptr, nullptr,
                                                       nullptr, nullptr, &graphProgress);
        const bool limitedProgressReset = graphProgress.expanded.load(std::memory_order_relaxed) == 0
                                       && graphProgress.indexed.load(std::memory_order_relaxed) == 0
                                       && graphProgress.propagated.load(std::memory_order_relaxed) == 0;
        const auto stoppedFallback = run_engine_search(*graphPos, fallbackSolver, fallbackConfig, &stopped, nullptr,
                                                       nullptr, nullptr, &graphProgress);
        tester.test("GPS cycle fallback requires a legal-root assumption and completed root loop",
                    cycleSet && withoutFallback.result.status == EngineResultStatus::Unknown
                    && !withoutFallback.cycle_attempted && !unconfirmedRoot.cycle_attempted
                    && unconfirmedRoot.result.status == EngineResultStatus::Unknown
                    && !missingEdgeLimit.cycle_attempted && missingEdgeLimit.result.status == EngineResultStatus::Unknown
                    && !missingStateLimit.cycle_attempted && missingStateLimit.result.status == EngineResultStatus::Unknown
                    && withFallback.cycle_attempted && withFallback.cycle.status == CycleGraphStatus::NoMate
                    && withFallback.result.status == EngineResultStatus::NoMate
                    && fallbackExpanded == withFallback.cycle.states && fallbackIndexed == withFallback.cycle.states
                    && withFallback.search.nodes == withoutFallback.search.nodes
                    && fallbackProgress.load(std::memory_order_relaxed) == withFallback.search.nodes
                    && limitedFallback.result.status == EngineResultStatus::Unknown && !limitedFallback.cycle_attempted
                    && limitedProgressReset
                    && stoppedFallback.result.status == EngineResultStatus::Stopped && !stoppedFallback.cycle_attempted
                    && graphPos->sfen() == cycleSfen);
        fallbackConfig.nodes_limit = 5000;
        fallbackConfig.cycle_fallback = {5000, 5000, true, 0, 4 * mb};
        std::vector<std::string> fallbackWitness;
        const auto sharedFallback = run_engine_search(*graphPos, fallbackSolver, fallbackConfig, nullptr, nullptr,
                                                     nullptr, nullptr, &sharedGraphProgress, &fallbackWitness);
        const bool sharedFallbackWitnessOk = !fallbackWitness.empty() && fallbackWitness.front() == cycleSfen;
        const bool sharedFallbackProgress = sharedGraphProgress.expanded.load(std::memory_order_relaxed) == sharedFallback.cycle.states
                                         && sharedGraphProgress.indexed.load(std::memory_order_relaxed) == sharedFallback.cycle.states
                                         && sharedGraphProgress.arena_used.load(std::memory_order_relaxed) == 0
                                         && sharedGraphProgress.arena_capacity.load(std::memory_order_relaxed) == 0
                                         && !sharedGraphProgress.arena_usage_available.load(std::memory_order_relaxed)
                                         && sharedGraphProgress.arena_peak_available.load(std::memory_order_relaxed)
                                         && sharedGraphProgress.arena_peak.load(std::memory_order_relaxed) > 0
                                         && sharedGraphProgress.arena_peak.load(std::memory_order_relaxed) <= 4 * mb;
        fallbackConfig.cycle_fallback.shared_arena_bytes = 512;
        const auto tinySharedFallback = run_engine_search(*graphPos, fallbackSolver, fallbackConfig, nullptr, nullptr,
                                                         nullptr, nullptr, nullptr, &fallbackWitness);
        const bool tinyWitnessEmpty = fallbackWitness.empty();
        fallbackWitness.push_back("old witness");
        const auto stoppedFallbackWitness = run_engine_search(*graphPos, fallbackSolver, fallbackConfig, &stopped, nullptr,
                                                           nullptr, nullptr, nullptr, &fallbackWitness);
        const bool stoppedWitnessEmpty = fallbackWitness.empty();
        fallbackConfig.cycle_fallback = {5000, 5000, true, 256, 4 * mb};
        const auto earlySharedFallback = run_engine_search(*graphPos, fallbackSolver, fallbackConfig);
        fallbackConfig.cycle_fallback = {5000, 5000, false, 0, 4 * mb};
        const auto unconfirmedSharedFallback = run_engine_search(*graphPos, fallbackSolver, fallbackConfig);
        tester.test("GPS shared cycle fallback respects limits and legal root assumption",
                    sharedFallback.cycle_attempted && sharedFallback.cycle_shared_limit && sharedFallbackProgress
                    && sharedFallbackWitnessOk && tinyWitnessEmpty && stoppedWitnessEmpty
                    && stoppedFallbackWitness.result.status == EngineResultStatus::Stopped
                    && sharedFallback.result.status == EngineResultStatus::NoMate
                    && sharedFallback.search.nodes == withoutFallback.search.nodes
                    && tinySharedFallback.cycle_attempted && tinySharedFallback.cycle_shared_limit
                    && tinySharedFallback.result.status == EngineResultStatus::Unknown
                    && earlySharedFallback.cycle_attempted && earlySharedFallback.cycle.early_checks > 0
                    && earlySharedFallback.result.status == EngineResultStatus::NoMate
                    && earlySharedFallback.search.nodes == sharedFallback.search.nodes
                    && !unconfirmedSharedFallback.cycle_attempted
                    && unconfirmedSharedFallback.result.status == EngineResultStatus::Unknown
                    && graphPos->sfen() == cycleSfen);
        fallbackConfig.cycle_fallback = {5000, 5000, true, 256, 4 * mb, true};
        const auto checkedSharedFallback = run_engine_search(*graphPos, fallbackSolver, fallbackConfig);
        auto doublePawnPos = std::make_unique<Position>();
        const bool doublePawnSet = !doublePawnPos->set("k8/9/9/9/9/4P4/4P4/9/K8 b PLN 1").has_value();
        const auto doublePawnSfen = doublePawnPos->sfen();
        PvProgress rejectedPv(1);
        const auto rejectedFallback = run_engine_search(*doublePawnPos, fallbackSolver, fallbackConfig,
                                                       nullptr, nullptr, nullptr, &rejectedPv);
        tester.test("GPS cycle fallback checks root structure before trying the graph",
                    checkedSharedFallback.cycle_root_status == CycleRootStatus::Plausible
                    && checkedSharedFallback.cycle_attempted && checkedSharedFallback.result.status == EngineResultStatus::NoMate
                    && checkedSharedFallback.search.nodes == withoutFallback.search.nodes
                    && doublePawnSet && rejectedFallback.cycle_root_status == CycleRootStatus::DoublePawn
                    && !rejectedFallback.cycle_attempted && rejectedFallback.result.status == EngineResultStatus::Unknown
                    && rejectedFallback.search.record.proof_disproof.is_loop_detection()
                    && rejectedPv.snapshot().empty()
                    && doublePawnPos->sfen() == doublePawnSfen && graphPos->sfen() == cycleSfen);
        fallbackConfig.cycle_fallback = {20000, 20000, true, 256, 8 * mb, true, true};
        const auto limitedCycleNodes = run_engine_search(*graphPos, fallbackSolver, fallbackConfig);
        const bool nodeBudgetOk = limitedCycleNodes.cycle_attempted
                               && limitedCycleNodes.nodes_with_cycle() <= fallbackConfig.nodes_limit
                               && limitedCycleNodes.cycle.states > limitedCycleNodes.cycle.expanded
                               && limitedCycleNodes.cycle.expanded <= fallbackConfig.nodes_limit - limitedCycleNodes.search.nodes
                               && limitedCycleNodes.nodes_with_cycle() == limitedCycleNodes.search.nodes + limitedCycleNodes.cycle.expanded;
        fallbackConfig.nodes_limit = withoutFallback.search.nodes;
        const auto noCycleBudget = run_engine_search(*graphPos, fallbackSolver, fallbackConfig);
        tester.test("GPS cycle fallback respects the combined node limit",
                    nodeBudgetOk && !noCycleBudget.cycle_attempted
                    && noCycleBudget.nodes_with_cycle() <= fallbackConfig.nodes_limit
                    && graphPos->sfen() == cycleSfen);
        fallbackConfig.nodes_limit = 5000;
        fallbackConfig.cycle_fallback = {5000, 5000, true, 256, 4 * mb, true};
#if !defined(__EMSCRIPTEN__)
        std::atomic<bool> boundaryStop{false}, boundaryDone{false};
        CycleGraphProgress boundaryProgress;
        PvProgress boundaryPv(1);
        ExperimentalSolver boundarySolver;
        std::optional<EngineSearchResult> boundaryResult;
        std::vector<std::string> boundaryWitness;
        std::thread boundaryWorker([&] {
            boundaryResult = run_engine_search(*graphPos, boundarySolver, fallbackConfig, &boundaryStop, nullptr,
                                               nullptr, &boundaryPv, &boundaryProgress, &boundaryWitness);
            boundaryDone.store(true, std::memory_order_release);
        });
        while (boundaryProgress.expanded.load(std::memory_order_relaxed) < 100
               && !boundaryDone.load(std::memory_order_acquire))
            std::this_thread::yield();
        const auto boundaryExpanded = boundaryProgress.expanded.load(std::memory_order_relaxed);
        const bool boundaryPvEmpty = boundaryPv.snapshot().empty();
        boundaryStop.store(true, std::memory_order_relaxed);
        boundaryWorker.join();
        const bool stopResultOk = boundaryResult && boundaryResult->cycle_attempted
            && ((boundaryResult->result.status == EngineResultStatus::Stopped && boundaryWitness.empty())
                || (boundaryResult->result.status == EngineResultStatus::NoMate && !boundaryWitness.empty()));
        const bool boundaryReleased = boundaryProgress.arena_used.load(std::memory_order_relaxed) == 0
                                   && boundaryProgress.arena_capacity.load(std::memory_order_relaxed) == 0;
        boundaryStop.store(false, std::memory_order_relaxed);
        const auto boundaryRestart = run_engine_search(*graphPos, boundarySolver, fallbackConfig, &boundaryStop);
        tester.test("GPS cycle fallback clears PV, stops and restarts after graph progress",
                    boundaryExpanded >= 100 && boundaryPvEmpty && stopResultOk && boundaryReleased
                    && boundaryRestart.result.status == EngineResultStatus::NoMate && graphPos->sfen() == cycleSfen);
        std::atomic<bool> liveSharedStop{false}, liveSharedDone{false};
        CycleGraphProgress liveSharedProgress;
        BoundedArena liveSharedArena(16 * mb, &liveSharedProgress.arena_used, &liveSharedProgress.arena_peak);
        BoundedCycleAnalysisResult liveSharedResult;
        std::thread liveSharedWorker([&] {
            liveSharedResult = analyze_bounded_cycle_graph(*graphPos, liveSharedArena, 100000, 100000,
                                                          &liveSharedStop, &liveSharedProgress);
            liveSharedDone.store(true, std::memory_order_release);
        });
        while (liveSharedProgress.expanded.load(std::memory_order_relaxed) < 100
               && !liveSharedDone.load(std::memory_order_acquire))
            std::this_thread::yield();
        liveSharedStop.store(true, std::memory_order_relaxed);
        liveSharedWorker.join();
        tester.test("GPS shared cycle graph exposes progress and releases storage after stop",
                    liveSharedProgress.expanded.load(std::memory_order_relaxed) >= 100
                    && (liveSharedResult.status == CycleGraphStatus::Stopped || liveSharedResult.status == CycleGraphStatus::NoMate
                        || liveSharedResult.status == CycleGraphStatus::Unknown)
                    && liveSharedProgress.arena_used.load(std::memory_order_relaxed) == 0
                    && liveSharedProgress.arena_capacity.load(std::memory_order_relaxed) == liveSharedArena.capacity()
                    && liveSharedProgress.arena_usage_available.load(std::memory_order_relaxed)
                    && liveSharedProgress.arena_peak_available.load(std::memory_order_relaxed)
                    && liveSharedProgress.arena_peak.load(std::memory_order_relaxed) > 0
                    && liveSharedProgress.arena_peak.load(std::memory_order_relaxed) <= liveSharedArena.capacity()
                    && graphPos->sfen() == cycleSfen);
        std::atomic<bool> liveGraphStop{false}, liveGraphDone{false};
        CycleGraphProgress liveGraphProgress;
        CycleGraphResult liveGraph;
        std::thread liveGraphWorker([&] {
            liveGraph = analyze_cycle_graph(*graphPos, 100000, &liveGraphStop, 100000, &liveGraphProgress);
            liveGraphDone.store(true, std::memory_order_release);
        });
        while (liveGraphProgress.expanded.load(std::memory_order_relaxed) < 100
               && !liveGraphDone.load(std::memory_order_acquire))
            std::this_thread::yield();
        liveGraphStop.store(true, std::memory_order_relaxed);
        liveGraphWorker.join();
        const auto liveExpanded = liveGraphProgress.expanded.load(std::memory_order_relaxed);
        const auto liveIndexed = liveGraphProgress.indexed.load(std::memory_order_relaxed);
        const auto livePropagated = liveGraphProgress.propagated.load(std::memory_order_relaxed);
        const auto restartedGraph = analyze_cycle_graph(*graphPos, 1000, nullptr, 1000, &liveGraphProgress);
        const auto referenceGraph = analyze_cycle_graph(*graphPos, 1000, nullptr, 1000);
        tester.test("GPS cycle graph live progress, stop and restart",
                    (liveGraph.status == CycleGraphStatus::Stopped || liveGraph.status == CycleGraphStatus::NoMate
                     || liveGraph.status == CycleGraphStatus::Unknown)
                    && liveExpanded >= 100 && liveIndexed <= liveExpanded && livePropagated <= liveIndexed
                    && restartedGraph.status == referenceGraph.status && restartedGraph.states == referenceGraph.states
                    && restartedGraph.edges == referenceGraph.edges
                    && liveGraphProgress.expanded.load(std::memory_order_relaxed) == restartedGraph.states
                    && liveGraphProgress.indexed.load(std::memory_order_relaxed) == restartedGraph.states
                    && graphPos->sfen() == cycleSfen);
#endif // !defined(__EMSCRIPTEN__)
    }
#endif // defined(YANEURAOU_MATE_ENGINE)

    {
        auto section = tester.section("PackedSfen missing kings");
        const char* boards[] = {
          "4k4/9/4P4/9/9/9/9/9/9",
          "9/9/4P4/9/9/9/9/9/4K4",
          "9/9/4P4/9/9/9/9/9/9",
          "8P/9/9/9/9/9/9/9/9",
          "9/8P/9/9/9/9/9/9/9",
          "8P/8P/9/9/9/9/9/9/9",
          "8L/9/9/9/9/9/9/9/9",
          "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL",
        };
        for (const char* board : boards)
            for (const char* turn : {"b", "w"}) {
                auto pos = std::make_unique<Position>();
                auto restored = std::make_unique<Position>();
                const string input = string(board) + " " + turn + " - 1";
                pos->set(input);
                struct Guarded { PackedSfen value; u8 guard[8]; } packed{};
                std::fill(std::begin(packed.guard), std::end(packed.guard), u8(0xa5));
                pos->sfen_pack(packed.value);
                const bool guardOk = std::all_of(std::begin(packed.guard), std::end(packed.guard),
                                                 [](u8 v) { return v == 0xa5; });
                const auto error = restored->set_from_packed_sfen(packed.value, false, 1);
                const bool same = !error && restored->sfen() == pos->sfen();
                const bool unpack = Position::sfen_unpack(packed.value) == pos->sfen(0);
                Piece mirrorBoard[81]{};
                for (auto sq : SQ) mirrorBoard[Mir(sq)] = pos->piece_on(sq);
                Hand mirrorHands[2] = {pos->hand_of(BLACK), pos->hand_of(WHITE)};
                const string mirrorSfen = Position::sfen_from_rawdata(mirrorBoard, mirrorHands,
                                                                       pos->side_to_move(), 1);
                const auto mirrorError = restored->set_from_packed_sfen(packed.value, true, 1);
                const bool mirrorOk = !mirrorError && restored->sfen() == mirrorSfen;
                const auto flipped = packed.value.flipped();
                tester.test("roundtrip " + input, guardOk && same && unpack && mirrorOk
                            && packed.value.color() == pos->side_to_move()
                            && flipped.color() == ~pos->side_to_move()
                            && flipped.flipped() == packed.value);
            }
        {
            // 不在側と手番、盤面の先頭bitを独立に変えて符号化を検証する。
            for (int missing = 0; missing < 2; ++missing)
                for (int firstBit = 0; firstBit < 2; ++firstBit)
                    for (int turn = 0; turn < 2; ++turn) {
                        const string board = string(firstBit ? "8P" : "9")
                            + (missing == BLACK ? "/9/9/9/4k4/9/9/9/9" : "/9/9/9/4K4/9/9/9/9");
                        auto pos = std::make_unique<Position>();
                        auto restored = std::make_unique<Position>();
                        pos->set(board + (turn ? " w - 1" : " b - 1"));
                        PackedSfen packed{};
                        pos->sfen_pack(packed);
                        const int absent = missing == BLACK ? packed.data[0] >> 1 : packed.data[1] & 127;
                        const auto error = restored->set_from_packed_sfen(packed, false, 1);
                        tester.test("one king payload and turn " + std::to_string(missing)
                                        + std::to_string(firstBit) + std::to_string(turn),
                                    (packed.data[0] & 1) == turn && absent == SQ_NB + firstBit
                                        && !error && restored->sfen() == pos->sfen());
                    }
        }
        {
            // 先頭2bitの全組合せを、単なる往復でなく玉欄の値として検証する。
            const char* boards[] = {"9/9/9/9/9/9/9/9/9", "9/8P/9/9/9/9/9/9/9",
                                    "8P/9/9/9/9/9/9/9/9", "8L/9/9/9/9/9/9/9/9"};
            const int bits[][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
            for (int i = 0; i < 4; ++i) {
                auto pos = std::make_unique<Position>();
                pos->set(string(boards[i]) + " b - 1");
                PackedSfen packed{};
                pos->sfen_pack(packed);
                tester.test("zero kings payload bits " + std::to_string(i),
                            (packed.data[0] >> 1) == SQ_NB + bits[i][0]
                            && (packed.data[1] & 127) == SQ_NB + bits[i][1]);
            }
        }
        {
            auto pos = std::make_unique<Position>();
            auto restored = std::make_unique<Position>();
            pos->set("4k4/9/4P4/9/9/9/9/9/9 b G2r2b3g4s4n4l17p 1");
            PackedSfen packed{};
            pos->sfen_pack(packed);
            tester.test("one king, complete hands", !restored->set_from_packed_sfen(packed, false, 1)
                        && restored->sfen() == pos->sfen());
            packed.data[0] = u8((83 << 1) | (packed.data[0] & 1));
            tester.test("reject invalid king code", bool(restored->set_from_packed_sfen(packed))
                        && Position::sfen_unpack(packed).empty());
            std::fill(std::begin(packed.data), std::end(packed.data), u8(0xff));
            packed.data[0] = 0; // 先手玉0、後手玉1。以降は不正な駒列。
            packed.data[1] = 1;
            tester.test("reject malformed packed position", bool(restored->set_from_packed_sfen(packed))
                        && Position::sfen_unpack(packed).empty());
        }
    }

    {
        auto section = tester.section("StateInfo ring");
        auto root = std::make_unique<Position>();
        auto copy = std::make_unique<Position>();
        root->set_hirate();
        const char* cycle[] = {"5i6h", "5a6b", "6h5i", "6b5a"};
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        // 詰将棋エンジンの履歴は固定長。後のMAX_PLY手のテストに余裕を残す。
        constexpr int historyMoves = 12;
#else
        // 通常探索のリングバッファは2周させて履歴の折り返しを検証する。
        constexpr int historyMoves = int(MAX_HIST) * 2 + 12;
#endif
        for (int i = 0; i < historyMoves; ++i)
            root->do_move(USIEngine::to_move(*root, cycle[i % 4]));
        const auto rootSfen = root->sfen();
        const auto rootKey = root->key();
        const auto rootRep = root->is_repetition(16);
#if defined(USE_MATE_DFPN) && !defined(YANEURAOU_MATE_ENGINE) && !defined(TANUKI_MATE_ENGINE)
        HASH_KEY oldKey;
        bool oldChecked = true;
        const bool wrappedKey = root->mate_history_key_and_check(16, oldKey, oldChecked)
            && oldKey == rootKey && !oldChecked;
        const bool wrappedCopy = copy->copy_mate_history_from(*root, MAX_HIST, 0)
            && copy->key() == rootKey && copy->rep_window() == root->rep_window();
        tester.test("mate history reads and copies across ring wrap", wrappedKey && wrappedCopy);
#endif
#if defined(USE_MATE_DFPN)
        const bool fresh = copy->copy_mate_root_from(*root, 16);
        bool freshCycle = fresh && copy->rep_window() == 0 && copy->sfen() == rootSfen
                       && copy->key() == rootKey && copy->is_repetition(16) == REPETITION_NONE;
        for (int i = 0; i < 12 && freshCycle; ++i)
            copy->do_move(USIEngine::to_move(*copy, cycle[i % 4]));
        freshCycle &= copy->rep_window() == 12;
        tester.test("mate root discards prior history but keeps new history", freshCycle);
        auto longRoot = std::make_unique<Position>();
        longRoot->set_hirate();
        for (int i = 0; i < 60; ++i) longRoot->do_move(USIEngine::to_move(*longRoot, cycle[i % 4]));
        bool retainedReset = copy->copy_mate_history_from(*longRoot, 60, 16);
        for (int run = 0; run < 3 && retainedReset; ++run) {
            copy->reset_to_mate_root(*longRoot);
            HASH_KEY previous;
            retainedReset &= copy->rep_window() == 60 && copy->key() == longRoot->key()
                && copy->mate_history_key(40, previous) && previous == longRoot->key();
            for (int i = 0; i < 8; ++i) copy->do_move(USIEngine::to_move(*copy, cycle[i % 4]));
        }
        tester.test("mate root reset preserves long retained history", retainedReset);
#if !defined(YANEURAOU_MATE_ENGINE) && !defined(TANUKI_MATE_ENGINE)
        auto extendedRoot = std::make_unique<Position>();
        extendedRoot->set_hirate();
        const char* kingCycles[2][4] = {
            {"5i6h", "5a6b", "6h5i", "6b5a"},
            {"5i4h", "5a4b", "4h5i", "4b5a"}
        };
        for (int i = 0; i < 300; ++i)
            extendedRoot->do_move(USIEngine::to_move(*extendedRoot, kingCycles[(i / 4) % 3 == 0][i % 4]));
        const bool oldLimitRejected = !copy->copy_mate_history_from(*extendedRoot, Position::MAX_HIST, MAX_PLY);
        bool extendedRestored = copy->copy_mate_history_from(*extendedRoot, Position::MAX_HIST, 0);
        for (int i = 0; i < 211 && extendedRestored; ++i)
            copy->do_move(USIEngine::to_move(*copy, kingCycles[(i / 4) % 3 == 0][i % 4]));
        copy->reset_to_mate_root(*extendedRoot);
        for (int distance = 0; distance <= 300 && extendedRestored; ++distance) {
            HASH_KEY originalKey, restoredKey;
            extendedRestored &= extendedRoot->mate_history_key(distance, originalKey)
                && copy->mate_history_key(distance, restoredKey) && originalKey == restoredKey;
        }
        for (int i = 0; i < 220 && extendedRestored; ++i)
            copy->do_move(USIEngine::to_move(*copy, kingCycles[(i / 4) % 3 == 0][i % 4]));
        copy->reset_to_mate_root(*extendedRoot);
        extendedRestored &= copy->rep_window() == 300 && copy->key() == extendedRoot->key();
        for (int distance = 0; distance <= 300 && extendedRestored; ++distance) {
            HASH_KEY originalKey, restoredKey;
            extendedRestored &= extendedRoot->mate_history_key(distance, originalKey)
                && copy->mate_history_key(distance, restoredKey) && originalKey == restoredKey;
        }
        tester.test("mate history is restored after long rollout wraps ring", oldLimitRejected && extendedRestored);
#endif
#endif
        copy->copy_from(*root);
        tester.test("private root state", copy->st != root->st);
        tester.test("copied repetition", rootRep == (MAX_REPETITION_PLY >= 4 ? REPETITION_DRAW : REPETITION_NONE)
                                         && copy->is_repetition(16) == rootRep);
        bool ok = true;
        for (int run = 0; run < 4; ++run) {
            copy->reset_to_root(*root);
            std::vector<Move> moves;
            for (int i = 0; i < MAX_PLY; ++i) {
                Move m = USIEngine::to_move(*copy, cycle[i % 4]);
                copy->do_move(m);
                moves.push_back(m);
                ok &= copy->pos_is_ok();
            }
            while (!moves.empty()) {
                copy->undo_move(moves.back());
                moves.pop_back();
            }
            ok &= copy->sfen() == rootSfen && copy->key() == rootKey
               && copy->is_repetition(16) == rootRep;
            copy->do_null_move();
            copy->undo_null_move();
            ok &= copy->key() == rootKey;
            // Leave a rollout advanced; reset_to_root must recover without undo.
            // プレイアウトを戻さず進めたままにし、次のresetだけで復元できるか確認する。
            copy->do_move(USIEngine::to_move(*copy, cycle[0]));
        }
        copy->reset_to_root(*root);
        tester.test("rollout reset and do/undo", ok && copy->sfen() == rootSfen);
        tester.test("source root unchanged", root->key() == rootKey && root->sfen() == rootSfen);
    }

#if defined(USE_MATE_DFPN) && !defined(YANEURAOU_MATE_ENGINE)
    {
        auto section = tester.section("GPS solver for normal engine");
        auto root = std::make_unique<Position>();
        const bool valid = !root->set("4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1").has_value();
        Mate::Dfpn::MateDfpnSolver solver(Mate::Dfpn::DfpnSolverType::GpsHistoryExperimental);
        solver.alloc_by_nodes_limit(100);
        Mate::Dfpn::MateConfig config;
        config.max_nodes = 100;
        config.max_depth = 1;
        config.need_pv = false;
        config.history = Mate::Dfpn::MateHistoryPolicy::FromRoot;
        solver.set_config(config);
        Mate::GpsDfpn::SharedMateTable table(1024);
        const bool attached = table.available() && solver.set_shared_mate_table(&table);
        const auto move = solver.mate_dfpn(*root);
        tester.test("bounded synchronous search returns a checking move",
                    valid && attached && move.is_ok() && root->legal(move) && root->gives_check(move)
                        && solver.get_pv().size() == 1 && solver.get_nodes_searched() <= 100);
    }
#endif

#if defined(USE_MATE_DFPN)
    {
        auto section = tester.section("GPS prior Position history");
        auto root = std::make_unique<Position>();
        root->set_hirate();
        std::vector<Move> played;
        for (const char* move : {"5i6h", "5a6b", "6h5i", "6b5a"}) {
            const auto parsed = USIEngine::to_move(*root, move);
            played.push_back(parsed);
            root->do_move(parsed);
        }
        Mate::Dfpn::MateDfpnSolver solver(Mate::Dfpn::DfpnSolverType::GpsHistoryExperimental);
        solver.alloc_by_nodes_limit(100);
        Mate::Dfpn::MateConfig config;
        config.max_nodes = 100;
        config.max_depth = 1;
        config.need_pv = false;
        config.history = Mate::Dfpn::MateHistoryPolicy::IncludePrior;
        config.position_history_plies = 4;
        solver.set_config(config);
        const auto move = solver.mate_dfpn(*root);
        const bool searched = move == Move::none() && solver.get_nodes_searched() > 0;
#if defined(YANEURAOU_MATE_ENGINE)
        const auto positionNodes = solver.get_nodes_searched();
        Mate::GpsDfpn::HistoryGpsSolver replaySolver;
        replaySolver.alloc_by_nodes_limit(100);
        replaySolver.set_history(true, StartSFEN, played);
        auto replayConfig = config;
        replayConfig.position_history_plies = -1;
        replaySolver.set_config(replayConfig);
        const bool replayMatches = replaySolver.mate_dfpn(*root) == move
            && replaySolver.get_nodes_searched() == positionNodes;
        tester.test("retained Position history matches replayed history", replayMatches);
#endif
        config.position_history_plies = 3;
        solver.set_config(config);
        const bool rejected = solver.mate_dfpn(*root) == Move::none() && solver.get_nodes_searched() == 0
            && solver.incomplete_reason() != nullptr;
        config.history = Mate::Dfpn::MateHistoryPolicy::FromRoot;
        solver.set_config(config);
        const bool badCombination = solver.mate_dfpn(*root) == Move::none() && solver.config_error() != nullptr;
        for (int repeat = 0; repeat < 2; ++repeat)
            for (const char* next : {"5i6h", "5a6b", "6h5i", "6b5a"})
                root->do_move(USIEngine::to_move(*root, next));
        config.history = Mate::Dfpn::MateHistoryPolicy::IncludePrior;
        config.position_history_plies = 12;
        solver.set_config(config);
        const bool fourfoldRejected = solver.mate_dfpn(*root) == Move::none()
            && solver.get_nodes_searched() == 0;
        tester.test("uses declared retained history and rejects missing or incompatible history",
                    searched && rejected && badCombination && fourfoldRejected);
    }
#endif

#if defined(YANEURAOU_MATE_ENGINE) && defined(USE_MATE_DFPN)
    {
        auto section = tester.section("GPS retained long checking history");
        // 同じ手順はtools/tests/mate/data/gps_history_sensitive_118.movesでも使う。
        std::istringstream input(
            "2g2f 3c3d 7g7f 4c4d 3i4h 3a3b 7i7h 3b4c 2f2e 2b3c 3g3f 9c9d "
            "4i5h 9d9e 5i6h 8b4b 5g5f 5a6b 6h7i 4a5b 4h5g 7a7b 8g8f 4b3b "
            "7h8g 6c6d 6i7h 7c7d 8h7g 8c8d 6g6f 3c5a 2h3h 3b2b 3h2h 2b3b "
            "5g4f 4d4e 4f3g 3d3e 3f3e 3b3e 7i8h 5a1e 2h3h 3e2e P*2f 2e3e "
            "5h6g 3e3b 6f6e 1e3c 6e6d 3c7g+ 8i7g 4e4f 4g4f B*4g 3h3i P*6f "
            "6g6f 4g2i+ 3i2i 3b3g+ B*8b N*5d B*5e 3g3h 2i6i S*5h 6i6h 5d6f "
            "6h6f G*6g 5e1a+ 6b5a 8b9a+ 6g6f 1a6f R*6i L*3i 3h4i 6f8d 7b7c "
            "9a7c 8a7c G*7i 6i7i+ 7h7i B*6h 8d7c P*6b R*3a 5a4b N*5d 5c5d "
            "8h9h 6h7i+ S*3c 4b3a P*3b 3a4a L*4b 5b4b 3b3a+ 4a3a 3c4b 3a2b "
            "4b3c 2b3a 3c4b 3a2b 4b3c 2b3a 3c4b 3a2b 4b3c 2b3a");
        auto root = std::make_unique<Position>();
        bool legal = !root->set_hirate().has_value();
        std::vector<Move> moves;
        std::string text;
        while (legal && input >> text) {
            const auto move = USIEngine::to_move(*root, text);
            legal = move.is_ok() && root->pseudo_legal(move, true) && root->legal(move);
            if (legal) { moves.push_back(move); root->do_move(move); }
        }
        std::vector<Mate::GpsDfpn::ExactHistoryPosition> longTrace;
        const auto replayedHistory = Mate::GpsDfpn::replay_exact_history(StartSFEN, moves, *root, 118, longTrace);
        bool invalidTurnsRejected = legal && moves.size() == 118
            && replayedHistory == Mate::GpsDfpn::ReplayHistoryStatus::Complete && longTrace.size() == 119;
        Mate::GpsDfpn::ExactRepetitionHistory longPath;
        if (invalidTurnsRejected) {
            for (std::size_t index : {std::size_t(0), std::size_t(1), std::size_t(63), std::size_t(64),
                                      std::size_t(116), std::size_t(117), std::size_t(118)}) {
                for (unsigned color : {2u, 3u, 255u}) {
                    auto invalid = longTrace;
                    invalid[index].turn = Color(color);
                    invalidTurnsRejected &= longPath.start(*root, invalid, 118, 1) == Mate::GpsDfpn::HistoryStatus::InvalidHistory
                        && longPath.size() == 0
                        && longPath.start(*root, longTrace, 118, 1) == Mate::GpsDfpn::HistoryStatus::Ready;
                }
            }
        }
        tester.test("GPS indexed long history rejects invalid turns and remains reusable", invalidTurnsRejected);
        {
            using namespace Mate::GpsDfpn;
            auto current = std::make_unique<Position>();
            bool ok = !current->set_hirate().has_value();
            const ExactHistoryPosition correct(*current);
            std::vector<ExactHistoryPosition> samples{correct};
            auto changed = correct;
            changed.board[SQ_11] = NO_PIECE;
            samples.push_back(changed);
            changed = correct;
            add_hand(changed.black, PAWN);
            samples.push_back(changed);
            changed = correct;
            changed.turn = ~changed.turn;
            samples.push_back(changed);
            changed = correct;
            changed.checked = !changed.checked;
            samples.push_back(changed);
            changed = samples[1];
            changed.key_only = true;
            samples.push_back(changed);
            for (bool hashOnly : {false, true}) for (const auto& sample : samples) {
                const bool reference = sample == ExactHistoryPosition(*current, hashOnly)
                                    && sample.checked == bool(current->checkers());
                ok = ok && sample.matches_position(*current, hashOnly) == reference;
            }
            const auto move = USIEngine::to_move(*current, "7g7f");
            current->do_move(move);
            for (bool hashOnly : {false, true}) for (const auto& sample : samples)
                ok = ok && !sample.matches_position(*current, hashOnly);
            current->undo_move(move);
            tester.test("GPS direct history position matching preserves collision checks", ok);
        }
        {
            // 短いSFEN起点から64手を超えて索引へ移り、反復判定・巻き戻しを線形走査と照合する。
            using namespace Mate::GpsDfpn;
            auto prefix = std::make_unique<Position>();
            bool ok = legal && moves.size() == 118 && !prefix->set_hirate().has_value();
            for (std::size_t i = 0; i < 36 && ok; ++i) prefix->do_move(moves[i]);
            const auto startSfen = prefix->sfen();
            for (bool twofold : {true, false}) {
                auto walk = std::make_unique<Position>();
                ok = !walk->set(startSfen).has_value() && ok;
                ExactRepetitionHistory path;
                path.set_twofold_search(twofold);
                std::vector<ExactHistoryPosition> reference{ExactHistoryPosition(*walk)};
                ok = path.start(*walk, reference, 0, 128) == HistoryStatus::Ready && ok;
                std::vector<Move> sequence(moves.begin() + 36, moves.end());
                sequence.insert(sequence.end(), moves.end() - 4, moves.end());
                for (int pass = 0; pass < 2; ++pass) {
                    std::vector<Move> played;
                    bool repeated = false, bucketCollision = false;
                    const auto bucket = [](const HASH_KEY& key) {
                        const auto low = static_cast<u64>(key);
                        return (low ^ (low >> 32)) & 255;
                    };
                    for (Move move : sequence) {
                        if (!walk->pseudo_legal(move, true) || !walk->legal(move)) { ok = false; break; }
                        walk->do_move(move);
                        const ExactHistoryPosition state(*walk);
                        const auto count = std::count(reference.begin(), reference.end(), state);
                        if (reference.size() >= 64)
                            for (const auto& prior : reference)
                                bucketCollision |= prior.key != state.key && bucket(prior.key) == bucket(state.key);
                        const bool expected = count >= (twofold ? 1 : 3);
                        const auto status = path.enter(*walk);
                        ok = ok && status == (expected ? HistoryStatus::Fourfold : HistoryStatus::Ready);
                        if (status != HistoryStatus::Ready) {
                            repeated = expected && status == HistoryStatus::Fourfold && reference.size() > 64;
                            walk->undo_move(move);
                            break;
                        }
                        reference.push_back(state);
                        played.push_back(move);
                    }
                    ok = ok && repeated && bucketCollision;
                    while (!played.empty()) {
                        ok = path.leave() && ok;
                        walk->undo_move(played.back());
                        played.pop_back();
                        reference.pop_back();
                    }
                    ok = ok && path.size() == 1 && walk->sfen() == startSfen;
                }
            }
            tester.test("GPS history builds index during search and rolls back", ok);
        }
        {
            // 同一局面・直近の同一循環を、索引ありの長い履歴と短い履歴で比較する。
            auto longRoot = std::make_unique<Position>();
            auto shortRoot = std::make_unique<Position>();
            bool prepared = legal && moves.size() == 118 && !longRoot->set_hirate().has_value();
            for (std::size_t i = 0; i < 112 && prepared; ++i) longRoot->do_move(moves[i]);
            prepared = prepared && !shortRoot->set(longRoot->sfen()).has_value();
            std::vector<Mate::GpsDfpn::ExactHistoryPosition> shortTrace;
            if (prepared) shortTrace.emplace_back(*shortRoot);
            for (std::size_t i = 112; i < 115 && prepared; ++i) {
                const Move move = moves[i];
                prepared = longRoot->pseudo_legal(move, true) && longRoot->legal(move)
                    && shortRoot->pseudo_legal(move, true) && shortRoot->legal(move);
                if (prepared) {
                    longRoot->do_move(move);
                    shortRoot->do_move(move);
                    shortTrace.emplace_back(*shortRoot);
                }
            }
            Mate::GpsDfpn::ExactRepetitionHistory indexedPath, linearPath;
            indexedPath.set_twofold_search(true);
            linearPath.set_twofold_search(true);
            bool equivalent = false;
            if (prepared) {
                std::vector<Mate::GpsDfpn::ExactHistoryPosition> prefix(longTrace.begin(), longTrace.begin() + 116);
                const auto indexedReady = indexedPath.start(*longRoot, prefix, 115, 1);
                const auto linearReady = linearPath.start(*shortRoot, shortTrace, 3, 1);
                const Move next = moves[115];
                const bool nextLegal = longRoot->pseudo_legal(next, true) && longRoot->legal(next)
                    && shortRoot->pseudo_legal(next, true) && shortRoot->legal(next);
                if (indexedReady == Mate::GpsDfpn::HistoryStatus::Ready
                    && linearReady == Mate::GpsDfpn::HistoryStatus::Ready && nextLegal) {
                    longRoot->do_move(next);
                    shortRoot->do_move(next);
                    const auto indexed = indexedPath.enter(*longRoot);
                    const auto linear = linearPath.enter(*shortRoot);
                    equivalent = indexed == Mate::GpsDfpn::HistoryStatus::Fourfold && indexed == linear
                        && indexedPath.last_fourfold_check() == linearPath.last_fourfold_check()
                        && indexedPath.last_fourfold_check() != Mate::GpsDfpn::FourfoldCheck::InvalidTrace;
                    longRoot->undo_move(next);
                    shortRoot->undo_move(next);
                }
            }
            tester.test("GPS twofold detection agrees for indexed and short history", equivalent);
        }
        Mate::GpsDfpn::HistoryGpsSolver replay, retained;
        replay.alloc(8);
        retained.alloc(8);
        Mate::Dfpn::MateConfig config;
        config.max_nodes = 100000;
        config.max_depth = 1;
        config.history = Mate::Dfpn::MateHistoryPolicy::IncludePrior;
        replay.set_history(true, StartSFEN, moves);
        replay.set_config(config);
        config.position_history_plies = int(moves.size());
        retained.set_config(config);
        const auto expected = USIEngine::to_move(*root, "G*4b");
        const auto replayMove = replay.mate_dfpn(*root);
        const auto retainedMove = retained.mate_dfpn(*root);
        tester.test("118-ply retained history matches replay and expected mate",
                    legal && moves.size() == 118 && expected.is_ok() && replayMove == expected
                        && retainedMove == replayMove && retained.get_pv() == replay.get_pv()
                        && retained.get_nodes_searched() == replay.get_nodes_searched());
        // 深さ未指定でも、過去履歴と探索の状態領域を両方確保できる。
        config.max_depth = 0;
        retained.set_config(config);
        const auto unboundedMove = retained.mate_dfpn(*root);
        tester.test("GPS default depth leaves room for long retained history",
                    unboundedMove == expected && retained.incomplete_reason() == nullptr);
        config.max_depth = 1;
        Mate::GpsDfpn::SharedMateTable table(4096);
        config.need_pv = false;
        retained.set_config(config);
        retained.set_shared_mate_table(&table);
        const auto first = retained.mate_dfpn(*root);
        const auto firstNodes = retained.get_nodes_searched();
        config.position_history_plies = -1;
        replay.set_config(config);
        replay.set_shared_mate_table(&table);
        const auto second = replay.mate_dfpn(*root);
        const bool sharedHistory = first == expected && firstNodes > 0 && second == expected
            && replay.get_nodes_searched() == 0;
        auto fresh = std::make_unique<Position>();
        const bool setFresh = !fresh->set(root->sfen()).has_value();
        config.position_history_plies = 0;
        retained.set_config(config);
        const auto freshMove = retained.mate_dfpn(*fresh);
        const bool distinctHistory = setFresh && fresh->key() == root->key() && freshMove == expected
            && retained.get_nodes_searched() > 0;
        tester.test("GPS shared one-ply mate validates and reuses a different history", sharedHistory && distinctHistory);
    }
#endif


    Position  pos;


    // 任意局面での初期化。
    auto pos_init = [&](const std::string& sfen_) { pos.set(sfen_); };

    // 平手初期化
    auto hirate_init = [&] { pos.set_hirate(); };
    // 2枚落ち初期化
    auto handi2_sfen = "lnsgkgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1";
    auto handi2_init = [&] { pos.set(handi2_sfen); };

    // 4枚落ち初期化
    auto handi4_sfen = "1nsgkgsn1/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1";
    auto handi4_init = [&] { pos.set(handi4_sfen); };

    // 指し手生成祭りの局面
    auto matsuri_sfen = "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w GR5pnsg 1";
    auto matsuri_init = [&] { pos.set(matsuri_sfen); };

    Move16 m16;
    Move   m;

#if defined(USE_MATE_1PLY)
    {
        auto section2 = tester.section("CompleteOnePlyMate");
        pos_init("2p2+P1nl/6+RS1/p3p2p1/1+B1N1p1kp/9/6p2/PP1+pPP1SP/L3+l2RK/3b2GNL b 3G2SN4p 147");
        const auto discoveredSfen = pos.sfen();
        const auto discoveredKey = pos.key();
        const Move discovered = Mate::mate_1ply_complete(pos);
        tester.test("finds distant discovered check and restores position",
                    discovered == USIEngine::to_move(pos, "2g1f")
                    && pos.sfen() == discoveredSfen && pos.key() == discoveredKey);

        pos_init("4k4/9/3L1L3/3N5/9/9/9/4rR3/4K4 b - 1");
        const auto counterSfen = pos.sfen();
        const bool inCheck = bool(pos.checkers());
        const Move counterMate = Mate::mate_1ply_complete(pos);
        tester.test("finds a mating evasion when attacker is in check",
                    inCheck && counterMate == USIEngine::to_move(pos, "4h5h") && pos.sfen() == counterSfen);

        pos_init("4k4/9/3LGL3/9/9/9/9/9/4K4 b P 1");
        const Move legalMate = Mate::mate_1ply_complete(pos);
        tester.test("does not return illegal pawn-drop mate",
                    legalMate.is_ok() && legalMate != make_move_drop(PAWN, SQ_52, BLACK)
                    && pos.pseudo_legal(legalMate, true) && pos.legal(legalMate));

        pos_init("4k4/9/9/9/9/9/9/9/4K4 b - 1");
        const auto emptySfen = pos.sfen();
        tester.test("returns none when no one-ply mate exists",
                    Mate::mate_1ply_complete(pos) == Move::none() && pos.sfen() == emptySfen);

        pos_init("4k4/9/3LGL3/9/9/9/9/9/9 b G 1");
        const auto oneKingSfen = pos.sfen();
        const Move oneKingMate = Mate::mate_1ply_complete(pos);
        tester.test("supports a missing attacker king", oneKingMate.is_ok() && pos.sfen() == oneKingSfen);
    }
#endif // defined(USE_MATE_1PLY)

    {
        auto section2 = tester.section("USI move format");
        tester.test("ordinary move", USIEngine::to_move16("7g7f") == make_move16(SQ_77, SQ_76));
        tester.test("promotion", USIEngine::to_move16("8b8a+") == make_move_promote16(SQ_82, SQ_81));
        tester.test("drop", USIEngine::to_move16("P*7f") == make_move_drop16(PAWN, SQ_76));
        for (const char* text : {"7g7", "7g7fx", "7g7fgarbage", "P*7f+", "P*7f++"})
            tester.test(std::string("reject ") + text, USIEngine::to_move16(text) == Move16::none());
        bool rejectsSameSquare = true;
        for (char file = '1'; file <= '9'; ++file)
          for (char rank = 'a'; rank <= 'i'; ++rank) {
            const std::string square{file, rank};
            rejectsSameSquare &= USIEngine::to_move16(square + square) == Move16::none();
            rejectsSameSquare &= USIEngine::to_move16(square + square + "+") == Move16::none();
        }
        tester.test("reject same-square moves", rejectsSameSquare);
    }

    // to_move() のテスト
    {
        auto section2 = tester.section("to_move()");

        // 平手初期化
        hirate_init();

        // is_ok(m) == falseな指し手に対して、to_move()がその指し手をそのまま返すことを保証する。
        tester.test("MOVE_NONE", pos.to_move(Move16::none()) == Move::none());
        tester.test("MOVE_WIN", pos.to_move(Move16::win()) == Move::win());
        tester.test("MOVE_NULL", pos.to_move(Move16::null()) == Move::null());

        // 88の角を22に不成で移動。(非合法手) 移動後の駒は先手の角。
        m16 = make_move16(SQ_88, SQ_22);
        tester.test("make_move16(SQ_88, SQ_22)",
                    pos.to_move(m16) == (Move) ((u32) m16.to_u16() + (u32) (B_BISHOP << 16)));

        // 88の角を22に成る移動。(非合法手) 移動後の駒は先手の馬。
        m16 = make_move_promote16(SQ_88, SQ_22);
        tester.test("make_move_promote16(SQ_88, SQ_22)",
                    pos.to_move(m16) == (Move) ((u32) m16.to_u16() + (u32) (B_HORSE << 16)));

        // 22の角を88に不成で移動。(非合法手) 移動後の駒は後手の角。
        m16 = make_move16(SQ_22, SQ_88);
        tester.test("make_move16(SQ_22, SQ_88)", pos.to_move(m16) == Move::none());

        // 22の角を88に成る移動。(非合法手) 移動後の駒は後手の馬。
        m16 = make_move_promote16(SQ_22, SQ_88);
        tester.test("make_move_promote16(SQ_22, SQ_88)", pos.to_move(m16) == Move::none());

        matsuri_init();
        m16 = make_move_drop16(GOLD, SQ_55);
        tester.test("make_move_drop(SQ_55,GOLD)",
                    pos.to_move(m16) == (Move) ((u32) m16.to_u16() + (u32) (W_GOLD << 16)));
    }

    // pseudo_legal() , legal() のテスト
    {
        auto section2 = tester.section("legality");

        // 平手初期化
        hirate_init();

        // 77の歩を76に移動。(合法手)
        // これはpseudo_legalではある。
        m16 = make_move16(SQ_77, SQ_76);
        m   = pos.to_move(m16);
        tester.test("make_move(SQ_77, SQ_76) is pseudo_legal == true",
                    pos.pseudo_legal(m, true) == true);



        // 88の先手の角を22に移動。これは途中に駒があって移動できないのでpseudo_legalではない。
        // (pseudo_legalは、その駒が移動できる(移動先の升にその駒の利きがある)ことを保証する)
        m16 = make_move16(SQ_88, SQ_22);
        m   = pos.to_move(m16);
        tester.test("make_move(SQ_88, SQ_22) is pseudo_legal == false",
                    pos.pseudo_legal(m, true) == false);
    }

    // attacks_bb() のテスト
    {
        auto section2 = tester.section("attacks_bb");
        hirate_init();
        tester.test("xattacks_by(PAWN,BLACK)", pos.xattacks_by(PAWN, BLACK, pos.pieces()) == BB_Table::Rank6BB);
        tester.test("xattacks_by(PAWN,WHITE)", pos.xattacks_by(PAWN, WHITE, pos.pieces()) == BB_Table::Rank4BB);
        tester.test("xattacks_by(KNIGHT,BLACK)",
                    pos.xattacks_by(KNIGHT, BLACK, pos.pieces())
                      == (square_bb(SQ_97) | square_bb(SQ_77) | square_bb(SQ_37) | square_bb(SQ_17)));
        tester.test("xattacks_by(GOLDS,BLACK)",
                    pos.xattacks_by(GOLDS, BLACK, pos.pieces())
                      == (goldEffect<BLACK>(SQ_69) | goldEffect<BLACK>(SQ_49)));
        tester.test("xattacks_by(GOLDS,WHITE)",
                    pos.xattacks_by(GOLDS, WHITE, pos.pieces())
                      == (goldEffect<WHITE>(SQ_61) | goldEffect<WHITE>(SQ_41)));

        // 玉で遮断される通常の利きと、occupiedからその玉を除いたX線の利きを区別する。
        pos_init("8B/9/9/9/4k4/9/9/9/K8 w - 1");
        const Bitboard normal = pos.xattacks_by(BISHOP, BLACK, pos.pieces());
        const Bitboard xray = pos.xattacks_by(BISHOP, BLACK,
                                             pos.pieces() ^ pos.pieces(WHITE, KING));
        tester.test("xattacks_by respects the supplied occupancy",
                    (normal & SQ_55) && !(normal & SQ_66) && (xray & SQ_66));

        // 各升から逆引きした利きと照合し、キャッシュの着手・null move・undoを検証する。
        auto checkThreats = [&]() {
            const Color them = ~pos.side_to_move();
            const Bitboard occ = pos.pieces() & ~pos.pieces(pos.side_to_move(), KING);
            Bitboard expectedAll(ZERO);
            for (int type = PAWN; type <= GOLDS; ++type) {
                if (type == GOLD || (type >= PRO_PAWN && type <= PRO_SILVER))
                    continue;
                Bitboard expected(ZERO);
                for (Square sq : SQ)
                    if (pos.attackers_to(them, sq, occ) & pos.pieces(them, PieceType(type)))
                        expected |= sq;
                if (pos.threats_by(PieceType(type)) != expected)
                    return false;
                expectedAll |= expected;
            }
            return pos.threats_by(ALL_PIECES) == expectedAll;
        };
        tester.test("threats include king xray", checkThreats() && (pos.threats_by(BISHOP) & SQ_66));
        pos_init("9/9/9/9/4k4/9/9/9/9 w - 1");
        tester.test("threats with missing opposing king", checkThreats());
        pos_init("9/9/9/9/4k4/9/9/9/9 b - 1");
        tester.test("threats with missing side-to-move king", checkThreats());
        pos_init("4k4/1+p1+l1+n1+s1/1+b1+r5/9/9/9/9/9/4K4 b - 1");
        tester.test("threats for promoted pieces", checkThreats());
        pos_init("4k4/1g+p+l+n+s3/9/9/9/9/9/9/4K4 b - 1");
        tester.test("threats for mixed gold movers", checkThreats());
        pos_init("4k4/9/4r4/4P4/9/9/9/9/4K4 b - 1");
        const Move promotionCapture = USIEngine::to_move(pos, "5d5c+");
        pos.do_move(promotionCapture);
        const bool promotionThreatsOk = checkThreats();
        pos.undo_move(promotionCapture);
        tester.test("threats after promotion capture and undo", promotionThreatsOk && checkThreats());
        pos_init("4k4/9/9/9/9/9/9/9/4K4 b P 1");
        const Move drop = USIEngine::to_move(pos, "P*5e");
        pos.do_move(drop);
        const bool dropThreatsOk = checkThreats();
        pos.undo_move(drop);
        tester.test("threats after drop and undo", dropThreatsOk && checkThreats());
        hirate_init();
        bool threatsOk = checkThreats();
        const Move threatMove = USIEngine::to_move(pos, "7g7f");
        pos.do_move(threatMove);
        threatsOk &= checkThreats();
        pos.do_null_move();
        threatsOk &= checkThreats();
        pos.undo_null_move();
        threatsOk &= checkThreats();
        pos.undo_move(threatMove);
        threatsOk &= checkThreats();
        tester.test("threat cache across move and null move", threatsOk);
        hirate_init();
        std::vector<Move> threatMoves;
        u64 threatRng = 0x3ab56279;
        bool randomThreatsOk = checkThreats();
        for (int i = 0; i < 256; ++i) {
            MoveList<LEGAL_ALL> moves(pos);
            if (!moves.size()) break;
            threatRng = threatRng * 6364136223846793005ULL + 1;
            const Move move = moves.begin()[(threatRng >> 32) % moves.size()];
            pos.do_move(move);
            threatMoves.push_back(move);
            randomThreatsOk &= checkThreats();
        }
        while (!threatMoves.empty()) {
            pos.undo_move(threatMoves.back());
            threatMoves.pop_back();
            randomThreatsOk &= checkThreats();
        }
        tester.test("threat cache across legal game and undo", randomThreatsOk);
        hirate_init();
    }

    // 先手玉が一周し、後手玉が往復する20手・32手周期を設定上限と比較する。
    for (const std::string route : {"9i8i7i6i5i5h6h7h8h9h", "9i8i7i6i5i4i3i2i2h3h4h5h6h7h8h9h"})
    {
        pos_init("8k/9/9/9/9/9/9/9/K8 b - 1");
        const int period = int(route.size());
        for (int i = 0; i < period; i += 2)
        {
            const auto blackMove = route.substr(i, 2) + route.substr((i + 2) % period, 2);
            pos.do_move(USIEngine::to_move(pos, blackMove));
            pos.do_move(USIEngine::to_move(pos, i % 4 == 0 ? "1a2a" : "2a1a"));
        }
        const auto expected = period <= MAX_REPETITION_PLY ? REPETITION_DRAW : REPETITION_NONE;
        tester.test("repetition window at " + std::to_string(period) + " plies",
                    pos.is_repetition(period + 1) == expected);
    }

    // 同一局面への最短の復帰には4手必要。
    if constexpr (MAX_REPETITION_PLY >= 4)
    {
        auto section2 = tester.section("is_repetition");


        // 4手前の局面に戻っているパターン
        BookTools::feed_position_string(pos, "startpos moves 5i5h 5a5b 5h5i 5b5a");

        int  found_ply;
        auto rep = pos.is_repetition(16, found_ply);

        tester.test("REPETITION_DRAW", rep == REPETITION_DRAW && found_ply == 4);

#if ENABLE_QUICK_DRAW
        tester.test("twofold across root", pos.is_repetition(0) == REPETITION_DRAW);
        tester.test("bounded repetition distance", pos.is_repetition(3, found_ply) == REPETITION_NONE);
#else
        tester.test("twofold at root", pos.is_repetition(4) == REPETITION_NONE);
#endif
        for (int i = 0; i < 2; ++i)
            for (const char* move : {"5i5h", "5a5b", "5h5i", "5b5a"})
                pos.do_move(USIEngine::to_move(pos, move));
        tester.test("fourfold across root", pos.is_repetition(0) == REPETITION_DRAW);
        pos.do_null_move();
        tester.test("null move clears repetition", pos.is_repetition(16) == REPETITION_NONE);
        pos.undo_null_move();
        tester.test("undo restores repetition", pos.is_repetition(0) == REPETITION_DRAW);

        // 初期局面から先手の飛車が46,後手玉が54に移動している局面。
        // ここから56飛(46)→44玉(54)→46飛(56)→54玉(44)で先手の反則負け
        pos_init("lnsg1gsnl/1r5b1/ppppppppp/4k4/9/5R3/PPPPPPPPP/1B7/LNSGKGSNL b - 1");

        m = pos.to_move(make_move16(SQ_46, SQ_56));
        pos.do_move(m);
        m = pos.to_move(make_move16(SQ_54, SQ_44));
        pos.do_move(m);
        m = pos.to_move(make_move16(SQ_56, SQ_46));
        pos.do_move(m);
        m = pos.to_move(make_move16(SQ_44, SQ_54));
        pos.do_move(m);

        // いま先手番であり、先手の反則負けが確定しているはず。
        auto draw_value = pos.is_repetition();
        tester.test("REPETITION_LOSE", draw_value == REPETITION_LOSE);

        // 初期局面から先手の飛車が56,後手玉が54に移動している局面。(王手がかかっていて後手番)
        // ここから44玉(54)→46飛(56)→54玉(44)→56飛(46)で(後手番において)先手の反則負け
        pos_init("lnsg1gsnl/1r5b1/ppppppppp/4k4/9/4R4/PPPPPPPPP/1B7/LNSGKGSNL w - 1");

        m = pos.to_move(make_move16(SQ_54, SQ_44));
        pos.do_move(m);
        m = pos.to_move(make_move16(SQ_56, SQ_46));
        pos.do_move(m);
        m = pos.to_move(make_move16(SQ_44, SQ_54));
        pos.do_move(m);
        m = pos.to_move(make_move16(SQ_46, SQ_56));
        pos.do_move(m);

        draw_value = pos.is_repetition();
        tester.test("REPETITION_WIN", draw_value == REPETITION_WIN);
    }

    // 入玉のテスト
    {
        auto section2 = tester.section("EnteringKing");

        {
            // 27点法の入玉可能点数 平手 : 先手=28,後手=27
            auto section3 = tester.section("EKR_27_POINT");

            hirate_init();
            pos.set_ekr(EKR_27_POINT);

            tester.test("hirate",
                        pos.enteringKingPoint[BLACK] == 28 && pos.enteringKingPoint[WHITE] == 27);

            // 2枚落ち初期化 , 駒落ち対応でないなら、この時も 先手=28,後手=27
            handi2_init();
            pos.set_ekr(EKR_27_POINT);

            tester.test("handi2",
                        pos.enteringKingPoint[BLACK] == 28 && pos.enteringKingPoint[WHITE] == 27);
        }

        {
            // 24点法の入玉可能点数 平手 : 先手=31,後手=31
            auto section3 = tester.section("EKR_24_POINT");

            hirate_init();
            pos.set_ekr(EKR_24_POINT);

            tester.test("hirate",
                        pos.enteringKingPoint[BLACK] == 31 && pos.enteringKingPoint[WHITE] == 31);

            // 2枚落ち初期化 , 駒落ち対応でないなら、この時も 先手=31,後手=31
            handi2_init();
            pos.set_ekr(EKR_24_POINT);

			tester.test("handi2",
                        pos.enteringKingPoint[BLACK] == 31 && pos.enteringKingPoint[WHITE] == 31);
        }

        {
            // 27点法の入玉可能点数 平手 : 先手=28,後手=27
            auto section3 = tester.section("EKR_27_POINT_H");

            hirate_init();
            pos.set_ekr(EKR_27_POINT_H);

            tester.test("hirate",
                        pos.enteringKingPoint[BLACK] == 28 && pos.enteringKingPoint[WHITE] == 27);

            // 2枚落ち初期化 , 駒落ち対応なので この時 上手(WHITE)=17,下手(BLACK)=28
            handi2_init();
            pos.set_ekr(EKR_27_POINT_H);
            tester.test("handi2",
                        pos.enteringKingPoint[BLACK] == 28 && pos.enteringKingPoint[WHITE] == 17);

            // 4枚落ち初期化 , 駒落ち対応なので この時 上手(WHITE)=15,下手(BLACK)=28
            handi4_init();
            pos.set_ekr(EKR_27_POINT_H);
            tester.test("handi4",
                        pos.enteringKingPoint[BLACK] == 28 && pos.enteringKingPoint[WHITE] == 15);
        }

        {
            // 24点法の入玉可能点数 平手 : 先手=31,後手=31
            auto section3 = tester.section("EKR_24_POINT_H");

            hirate_init();
            pos.set_ekr(EKR_24_POINT_H);

            tester.test("hirate",
                        pos.enteringKingPoint[BLACK] == 31 && pos.enteringKingPoint[WHITE] == 31);

            // 2枚落ち初期化 , 駒落ち対応なのでこの時 上手(WHITE)=21,下手(BLACK)=31
            handi2_init();
            pos.set_ekr(EKR_24_POINT_H);
            tester.test("handi2",
                        pos.enteringKingPoint[BLACK] == 31 && pos.enteringKingPoint[WHITE] == 21);

            // 4枚落ち初期化 , 駒落ち対応なので この時 上手(WHITE)=19,下手(BLACK)=31
            handi4_init();
            pos.set_ekr(EKR_24_POINT_H);
            tester.test("handi4",
                        pos.enteringKingPoint[BLACK] == 31 && pos.enteringKingPoint[WHITE] == 19);
        }
    }

    {
        // 指し手生成のテスト
        auto section2 = tester.section("GenMove");

        {
            // 23歩不成ができ、かつ、23歩不成では駒の捕獲にはならない局面。
            pos_init("lnsgk1snl/1r4g2/p1ppppb1p/6pP1/7R1/2P6/P2PPPP1P/1SG6/LN2KGSNL b BP2p 21");
            Move move1 = make_move(SQ_24, SQ_23, B_PAWN);
            Move move2 = make_move_promote(SQ_24, SQ_23, B_PAWN);

            Move move_buf[MAX_MOVES], *move_last;
            // move_bufからmove_lastのなかにmoveがあるかを探す。あればtrueを返す。
            auto find_move = [&](Move m) {
                for (Move* em = &move_buf[0]; em != move_last; ++em)
                    if (*em == m)
                        return true;
                return false;
            };

            bool all = true;

            move_last = generate<QUIETS>(pos, move_buf);
            all &= !find_move(move1);
            all &= find_move(move2);

            move_last = generate<CAPTURES>(pos, move_buf);
            all &= !find_move(move1);
            all &= !find_move(move2);

            move_last = generate<NON_EVASIONS>(pos, move_buf);
            all &= !find_move(move1);
            all &= find_move(move2);

            move_last = generate<NON_EVASIONS_ALL>(pos, move_buf);
            all &= find_move(move1);
            all &= find_move(move2);

            move_last = generate<CAPTURES>(pos, move_buf);
            all &= !find_move(move1);
            all &= !find_move(move2);

            move_last = generate<CAPTURES_PRO_PLUS>(pos, move_buf);
            all &= !find_move(move1);
            all &= find_move(move2);

            move_last = generate<CAPTURES_PRO_PLUS_ALL>(pos, move_buf);
            all &= find_move(
              move1);  // 歩の不成はこちらに含めることになった。(movegenの実装の修正が難しいので)
            all &= find_move(move2);

            move_last = generate<QUIETS_PRO_MINUS>(pos, move_buf);
            all &= !find_move(move1);
            all &= !find_move(move2);

            move_last = generate<QUIETS_PRO_MINUS_ALL>(pos, move_buf);
            all &= !find_move(move1);  // 歩の不成はこちらには含まれていないので注意。
            all &= !find_move(move2);

            tester.test("pawn's unpromoted move", all);

            // 23角不成で5手詰め
            // https://github.com/yaneurao/YaneuraOu/issues/257
            pos_init("5B1n1/8k/6Rpp/9/9/9/1+p7/9/K8 b rb4g4s3n4l15p 1");
            // 23角不成(41)と23角成(41)
            move1 = make_move(SQ_41, SQ_23, B_BISHOP);
            move2 = make_move_promote(SQ_41, SQ_23, B_BISHOP);
            all   = true;

            move_last = generate<LEGAL_ALL>(pos, move_buf);
            all &= find_move(move1);
            all &= find_move(move2);

            move_last = generate<CAPTURES_PRO_PLUS>(pos, move_buf);
            all &= !find_move(move1);
            all &= find_move(move2);

            move_last = generate<QUIETS_PRO_MINUS>(pos, move_buf);
            all &= !find_move(move1);
            all &= !find_move(move2);

            move_last = generate<CAPTURES_PRO_PLUS>(pos, move_buf);
            all &= !find_move(move1);
            all &= find_move(move2);

            move_last = generate<QUIETS_PRO_MINUS_ALL>(pos, move_buf);
            all &= !find_move(move1);
            all &= !find_move(move2);

            move_last = generate<CAPTURES_PRO_PLUS_ALL>(pos, move_buf);
            all &= find_move(move1);
            all &= find_move(move2);

            tester.test("bishop's unpromoted move", all);
        }
    }
    {
        auto section = tester.section("LegalMoveGeneration");

        // ピンされた金は玉と飛車を結ぶ線上には動けるが、横には動けない。
        pos_init("4k4/9/9/9/4r4/9/4G4/9/4K4 b - 1");
        auto quiets = MoveList<LEGAL_ALL>(pos);
        tester.test("pinned gold",
                    quiets.contains(make_move(SQ_57, SQ_56, B_GOLD))
                      && !quiets.contains(make_move(SQ_57, SQ_47, B_GOLD)));

        // 異なる直線のピンを両方蓄積し、再計算でも同じ集合を得る。
        pos_init("4r3k/9/9/9/8b/9/4G4/5S3/4K4 b - 1");
        const Bitboard twoBlockers = square_bb(SQ_57) | SQ_48;
        const Bitboard twoPinners = square_bb(SQ_51) | SQ_15;
        bool multiplePins = pos.blockers_for_king(BLACK) == twoBlockers
                         && pos.pinners(WHITE) == twoPinners;
        pos.update_slider_blockers(BLACK);
        tester.test("accumulate blockers and pinners on separate rays",
                    multiplePins && pos.blockers_for_king(BLACK) == twoBlockers
                                 && pos.pinners(WHITE) == twoPinners);

        // 同じ筋に複数の敵飛車がある場合、遠い飛車もpinnersへ残す。
        pos_init("4r3k/9/4r4/9/9/9/4G4/9/4K4 b - 1");
        tester.test("accumulate pinners sharing one blocker",
                    pos.blockers_for_king(BLACK) == square_bb(SQ_57)
                      && pos.pinners(WHITE) == (square_bb(SQ_51) | SQ_53));

        // 遮る駒が2枚ならピンにならず、結果として空集合を書き戻す。
        pos_init("4r3k/9/9/9/9/4S4/4G4/9/4K4 b - 1");
        tester.test("write empty blocker and pinner sets",
                    !pos.blockers_for_king(BLACK) && !pos.pinners(WHITE));

        // 王手している飛車の利きへ玉を動かす手は生成せず、合駒は生成する。
        pos_init("4k4/9/9/9/4r4/9/9/9/4K4 b G 1");
        auto evasions = MoveList<LEGAL_ALL>(pos);
        tester.test("king safety and interposition",
                    !evasions.contains(make_move(SQ_59, SQ_58, B_KING))
                      && evasions.contains(make_move_drop(GOLD, SQ_58, BLACK)));

        // 駒打ちの擬似合法性を直接検証する。終点の飛車・玉は占有升なので打てない。
        bool interpositionDrops = true;
        for (Square to : SQ)
        {
            const Move drop = make_move_drop(GOLD, to, BLACK);
            const bool expected = file_of(to) == FILE_5
                               && RANK_6 <= rank_of(to) && rank_of(to) <= RANK_8;
            interpositionDrops &= pos.pseudo_legal(drop, false) == expected
                               && pos.pseudo_legal(drop, true) == expected;
        }
        tester.test("pseudo-legal interposition drops on all 81 squares", interpositionDrops);

        // 両王手は玉の移動だけで回避する。手駒があっても合駒は生成しない。
        pos_init("4k4/9/9/9/4r4/9/6b2/9/4K4 b G 1");
        auto doubleCheck = MoveList<LEGAL_ALL>(pos);
        tester.test("double check",
                    pos.checkers().more_than_one() && doubleCheck.size() != 0
                      && std::all_of(doubleCheck.begin(), doubleCheck.end(), [&](Move move) {
                             return !move.is_drop() && type_of(pos.moved_piece(move)) == KING
                                 && pos.pseudo_legal_s<true>(move) && pos.legal(move);
                         }));

        // 王手となる歩打ちでも、打ち歩詰めならquiet/王手生成の両方から除く。
        pos_init("4k4/9/3LGL3/9/9/9/9/9/4K4 b P 1");
        const Move pawnMate = make_move_drop(PAWN, SQ_52, BLACK);
        tester.test("illegal pawn-drop mate",
                    !MoveList<QUIETS_ALL>(pos).contains(pawnMate)
                      && !MoveList<CHECKS_ALL>(pos).contains(pawnMate)
                      && MoveList<QUIETS_ALL>(pos).contains(make_move_drop(PAWN, SQ_42, BLACK)));
#if defined(YANEURAOU_MATE_ENGINE)
        using Mate::GpsDfpn::has_pawn_drop_mate_candidate;
        tester.test("GPS pawn-drop mate candidate", has_pawn_drop_mate_candidate(pos));
        pos_init("4k4/9/3LGL3/9/9/9/9/9/4K4 b - 1");
        tester.test("GPS pawn-drop requires a pawn in hand", !has_pawn_drop_mate_candidate(pos));
        pos_init("4k4/9/3LGL3/9/4P4/9/9/9/4K4 b P 1");
        tester.test("GPS pawn-drop rejects nifu", !has_pawn_drop_mate_candidate(pos));
        pos_init("4k4/4G4/3LGL3/9/9/9/9/9/4K4 b P 1");
        tester.test("GPS pawn-drop requires an empty square", !has_pawn_drop_mate_candidate(pos));
        pos_init("4k4/9/9/9/9/9/3lgl3/9/4K4 w p 1");
        tester.test("GPS white pawn-drop mate candidate", has_pawn_drop_mate_candidate(pos));
        pos_init("4k4/9/9/9/9/9/9/9/4K4 b P 1");
        tester.test("GPS legal pawn-drop check is not mate", !has_pawn_drop_mate_candidate(pos));
        pos_init("4k4/9/3LGL3/9/9/9/9/4r4/4K4 b P 1");
        tester.test("GPS in-check attacker has no pawn-drop candidate", pos.checkers()
                    && !has_pawn_drop_mate_candidate(pos));
        pos_init("9/9/9/9/9/9/9/9/4K4 b P 1");
        tester.test("GPS pawn-drop needs a defender king", !has_pawn_drop_mate_candidate(pos));
        using Mate::GpsDfpn::generate_check_moves;
        const std::string checkSfens[] = {
            "4k4/9/3LGL3/9/9/9/9/9/4K4 b P 1",
            "4k4/9/9/9/9/9/3lgl3/9/4K4 w p 1",
            "4k4/9/9/9/9/4R4/9/9/4K4 b GSN 1",
            "4k4/9/9/9/9/4B4/9/9/4K4 b P 1",
            "4k4/9/3LGL3/9/9/9/9/4r4/4K4 b P 1",
        };
        bool checkMovesOk = true;
        for (const auto& sfen : checkSfens)
        {
            pos_init(sfen);
            const auto checks = generate_check_moves(pos);
            std::vector<Move> expected;
            for (Move move : MoveList<LEGAL_ALL>(pos))
                if (pos.gives_check(move))
                    expected.push_back(move);
            auto actual = checks.moves;
            const auto less = [](Move a, Move b) { return a.to_u32() < b.to_u32(); };
            std::sort(expected.begin(), expected.end(), less);
            std::sort(actual.begin(), actual.end(), less);
            checkMovesOk &= actual == expected
                         && checks.has_pawn_checkmate == has_pawn_drop_mate_candidate(pos);
        }
        tester.test("GPS legal checking moves match exhaustive legal moves", checkMovesOk);
        // cshogiのOSL版に同じ入力順を渡して得た順序。生成順とは別に検証する。
        struct OslOrderCase { const char* sfen; const char* input; const char* expected; };
        const OslOrderCase oslOrderCases[] = {
            {"4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1",
             "4c4a+ 4c4b+ 5c4b 5c5b 5c6b 6c6a+ 6c6b+ G*4a G*4b G*5b G*6a G*6b",
             " 4c4b+ 4c4a+ 5c6b 5c4b 5c5b G*5b 6c6b+ G*6b G*4b G*6a G*4a 6c6a+"},
            {"4k4/9/9/9/9/9/3lgl3/9/4K4 w g 1",
             "4g4h+ 4g4i+ 5g4h 5g5h 5g6h 6g6h+ 6g6i+ G*4h G*4i G*5h G*6h G*6i",
             " 4g4h+ 4g4i+ 5g6h 5g4h 5g5h G*5h 6g6h+ G*6h G*4h G*6i G*4i 6g6i+"},
        };
        for (const auto& c : oslOrderCases)
        {
            pos_init(c.sfen);
            const auto before = pos.sfen();
            const auto key = pos.key();
            std::istringstream input(c.input);
            std::string token;
            std::vector<Move> moves;
            while (input >> token)
                moves.push_back(USIEngine::to_move(pos, token));
            Mate::GpsDfpn::order_osl_segments(pos, moves);
            tester.test("GPS OSL segment sorting matches reference", USIEngine::move(moves) == c.expected
                        && pos.key() == key && pos.sfen() == before);
        }
        using Mate::GpsDfpn::OslCheckPhase;
        using Mate::GpsDfpn::osl_check_board_phase;
        pos_init("4k4/9/9/9/9/4R4/9/9/4K4 b - 1");
        const auto blackNear = osl_check_board_phase(pos, USIEngine::to_move(pos, "5f5b+"));
        const auto blackFar = osl_check_board_phase(pos, USIEngine::to_move(pos, "5f5c+"));
        const auto blackPlain = osl_check_board_phase(pos, USIEngine::to_move(pos, "5f5c"));
        const auto directGenerator = blackFar ? Mate::GpsDfpn::osl_check_long_generator(
          pos, USIEngine::to_move(pos, "5f5c+"), *blackFar) : std::nullopt;
        pos_init("4k4/9/9/4r4/9/9/9/9/4K4 w - 1");
        const auto whiteNear = osl_check_board_phase(pos, USIEngine::to_move(pos, "5d5h+"));
        const auto whiteFar = osl_check_board_phase(pos, USIEngine::to_move(pos, "5d5g"));
        pos_init("4k4/9/9/9/9/4G4/4R4/9/4K4 b - 1");
        const auto discovered = osl_check_board_phase(pos, USIEngine::to_move(pos, "5f4e"));
        const auto rookGenerator = discovered ? Mate::GpsDfpn::osl_check_long_generator(
          pos, USIEngine::to_move(pos, "5f4e"), *discovered) : std::nullopt;
        pos_init("4k4/4r4/4g4/9/9/9/9/9/4K4 w - 1");
        const auto whiteDiscovered = osl_check_board_phase(pos, USIEngine::to_move(pos, "5c4d"));
        pos_init("4k4/9/6G2/9/8B/9/9/9/4K4 b - 1");
        const auto bishopDiscovered = osl_check_board_phase(pos, USIEngine::to_move(pos, "3c2c"));
        const auto bishopGenerator = bishopDiscovered ? Mate::GpsDfpn::osl_check_long_generator(
          pos, USIEngine::to_move(pos, "3c2c"), *bishopDiscovered) : std::nullopt;
        pos_init("4k4/9/9/9/9/4G4/4L4/9/4K4 b - 1");
        const auto blackLanceDiscovered = osl_check_board_phase(pos, USIEngine::to_move(pos, "5f4e"));
        pos_init("4k4/4l4/4g4/9/9/9/9/9/4K4 w - 1");
        const auto whiteLanceDiscovered = osl_check_board_phase(pos, USIEngine::to_move(pos, "5c4d"));
        tester.test("GPS OSL check phases handle direct and discovered checks",
                    blackNear == OslCheckPhase::Up && blackFar == OslCheckPhase::RookLong
                    && blackPlain == OslCheckPhase::RookLong && whiteNear == OslCheckPhase::Up
                    && whiteFar == OslCheckPhase::RookLong && discovered == OslCheckPhase::RookLong
                    && whiteDiscovered == OslCheckPhase::RookLong && bishopDiscovered == OslCheckPhase::BishopLong
                    && blackLanceDiscovered == OslCheckPhase::Up && whiteLanceDiscovered == OslCheckPhase::Up);
        tester.test("GPS OSL check generators identify direct and discovered pieces",
                    directGenerator == SQ_56 && rookGenerator == SQ_57 && bishopGenerator == SQ_15);
        struct OslSubphaseCase { const char* move; int expected; };
        const OslSubphaseCase blackSubphases[] = {
            {"P*5b", 1}, {"L*5c", 2}, {"N*4c", 1}, {"N*6c", 3},
            {"G*4a", 3}, {"G*6a", 4}, {"S*4b", 3}, {"S*6b", 4},
            {"B*1e", 2}, {"B*9e", 3}, {"R*1a", 1}, {"R*9a", 2},
        };
        const OslSubphaseCase whiteSubphases[] = {
            {"P*5h", 1}, {"L*5g", 2}, {"N*4g", 3}, {"N*6g", 1},
            {"G*4i", 4}, {"G*6i", 3}, {"S*4h", 4}, {"S*6h", 3},
            {"B*1e", 3}, {"B*9e", 2}, {"R*1i", 2}, {"R*9i", 1},
        };
        bool subphasesOk = true;
        for (int side = 0; side < 2; ++side)
        {
            pos_init(side == 0 ? "4k4/9/9/9/9/9/9/9/4K4 b RBGSNLP 1"
                               : "4k4/9/9/9/9/9/9/9/4K4 w rbgsnlp 1");
            const auto& cases = side == 0 ? blackSubphases : whiteSubphases;
            for (const auto& c : cases)
            {
                const Move move = USIEngine::to_move(pos, c.move);
                const auto phase = Mate::GpsDfpn::osl_check_drop_phase(move);
                subphasesOk &= phase && Mate::GpsDfpn::osl_check_subphase(pos, move, *phase) == c.expected;
            }
        }
        tester.test("GPS OSL checking-drop subphases handle both colors", subphasesOk);
        pos_init("4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1");
        const auto rootNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        const auto goldKey = rootNumbers ? Mate::GpsDfpn::osl_check_raw_key(
          pos, USIEngine::to_move(pos, "5c4b"), *rootNumbers) : std::nullopt;
        const auto dropKey = rootNumbers ? Mate::GpsDfpn::osl_check_raw_key(
          pos, USIEngine::to_move(pos, "G*5b"), *rootNumbers) : std::nullopt;
        pos_init("4k4/9/9/9/9/4G4/4R4/9/4K4 b - 1");
        const auto openedNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        const auto openedKey = openedNumbers ? Mate::GpsDfpn::osl_check_raw_key(
          pos, USIEngine::to_move(pos, "5f4e"), *openedNumbers) : std::nullopt;
        tester.test("GPS OSL check raw keys match cshogi reference",
                    goldKey == Mate::GpsDfpn::OslCheckRawKey{2, 0, 67, 0, 26, 1}
                    && dropKey == Mate::GpsDfpn::OslCheckRawKey{11, 0, 83, 1, 0, 1}
                    && openedKey == Mate::GpsDfpn::OslCheckRawKey{9, 0, 38, 0, 70, 1});
        using Mate::GpsDfpn::osl_ignored_unpromotion;
        tester.test("GPS OSL ignored unpromotion classification",
                    osl_ignored_unpromotion(make_move(SQ_54, SQ_53, BLACK, PAWN), BLACK)
                    && !osl_ignored_unpromotion(make_move(SQ_55, SQ_54, BLACK, PAWN), BLACK)
                    && osl_ignored_unpromotion(make_move(SQ_53, SQ_52, BLACK, LANCE), BLACK)
                    && !osl_ignored_unpromotion(make_move(SQ_54, SQ_53, BLACK, LANCE), BLACK)
                    && osl_ignored_unpromotion(make_move(SQ_53, SQ_54, BLACK, ROOK), BLACK)
                    && osl_ignored_unpromotion(make_move(SQ_57, SQ_58, WHITE, LANCE), WHITE)
                    && !osl_ignored_unpromotion(make_move(SQ_56, SQ_57, WHITE, SILVER), WHITE));
        pos_init("4k4/9/9/9/9/4R4/9/9/4K4 b - 1");
        const auto rawOrderSfen = pos.sfen();
        const auto rawOrderKey = pos.key();
        const auto rawOrderNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        auto rawChecks = generate_check_moves(pos).moves;
        const bool rawSorted = rawOrderNumbers && Mate::GpsDfpn::order_osl_raw_checks(pos, *rawOrderNumbers, rawChecks);
        const auto rawSortedOnce = rawChecks;
        const bool rawSortedAgain = rawOrderNumbers && Mate::GpsDfpn::order_osl_raw_checks(pos, *rawOrderNumbers, rawChecks);
        tester.test("GPS OSL raw check ordering preserves deferred unpromoted moves",
                    rawSorted && rawSortedAgain && rawChecks == rawSortedOnce
                    && USIEngine::move(rawChecks) == " 5f5b+ 5f5c+ 5f5d 5f5e 5f5b 5f5c"
                    && pos.key() == rawOrderKey && pos.sfen() == rawOrderSfen);
        auto generatedChecks = rawChecks;
        std::swap(generatedChecks[generatedChecks.size() - 1], generatedChecks[generatedChecks.size() - 2]);
        const bool generatedSorted = rawOrderNumbers && Mate::GpsDfpn::order_osl_generated_checks(pos, *rawOrderNumbers, generatedChecks);
        tester.test("GPS OSL generated check ordering restores deferred order",
                    generatedSorted && generatedChecks == rawSortedOnce);
        auto missingPromotion = rawChecks;
        missingPromotion.erase(missingPromotion.begin());
        const auto beforeMissingPromotion = missingPromotion;
        tester.test("GPS OSL generated check ordering rejects missing promotion",
                    rawOrderNumbers && !Mate::GpsDfpn::order_osl_generated_checks(pos, *rawOrderNumbers, missingPromotion)
                    && missingPromotion == beforeMissingPromotion);
        // OSLのAddEffectWithEffectは角打ちも各方向で遠い升から生成する。
        const auto bishopDropOrder = [](const std::string& sfen, const std::string& expected) {
            auto dropPos = std::make_unique<Position>();
            if (dropPos->set(sfen).has_value())
                return false;
            const auto before = dropPos->sfen();
            const auto numbers = Mate::GpsDfpn::OslPieceNumbers::from_position(*dropPos);
            auto moves = Mate::GpsDfpn::generate_check_moves(*dropPos).moves;
            return numbers && Mate::GpsDfpn::order_osl_generated_checks(*dropPos, *numbers, moves)
                && USIEngine::move(moves) == expected && dropPos->sfen() == before;
        };
        tester.test("GPS OSL bishop drops follow black and white ray order",
                    bishopDropOrder("4k4/9/9/9/9/9/9/9/4K4 b B 1",
                                    " B*1e B*2d B*3c B*4b B*9e B*8d B*7c B*6b")
                    && bishopDropOrder("4k4/9/9/9/9/9/9/9/4K4 w b 1",
                                       " B*9e B*8f B*7g B*6h B*1e B*2f B*3g B*4h"));
        {
            // muso014: 飛車の直接王手と、龍の利きを開く角の王手が混在する。
            auto orderPos = std::make_unique<Position>();
            const bool ready = !orderPos->set("2g6/1+P7/N1L3k2/1PN1P1B2/3R2+R2/9/1+lL2g3/9/1G7 b 2Pbg4s2nl13p 1").has_value();
            const auto before = orderPos->sfen();
            const auto numbers = Mate::GpsDfpn::OslPieceNumbers::from_position(*orderPos);
            auto checks = Mate::GpsDfpn::generate_check_moves(*orderPos).moves;
            const bool sorted = numbers && Mate::GpsDfpn::order_osl_generated_checks(*orderPos, *numbers, checks);
            if (sorted) Mate::GpsDfpn::order_osl_segments(*orderPos, checks);
            tester.test("GPS OSL deferred checks follow the generating rook order",
                        ready && sorted && USIEngine::move(checks)
                          == " 3e4d 3e2d 6e6c+ 3d7h 3d6g 3d5f 3d1f 3d4e 3d2e 3d5b+ 3d1b+ 3d6a+ 3d4c+ 3d2c+ 6e6c 3d5b 3d1b 3d6a 3d4c 3d2c"
                        && orderPos->sfen() == before);
        }
        std::vector<Move> canonicalMoves;
        for (int i = 0; i < 80; ++i)
            canonicalMoves.push_back(make_move(Square(i), SQ_11, BLACK, PAWN));
        auto reversedMoves = canonicalMoves;
        std::reverse(reversedMoves.begin(), reversedMoves.end());
        const auto moveOrder = Mate::GpsDfpn::RecordMoveOrder::make(canonicalMoves, reversedMoves);
        Mate::GpsDfpn::Record emptyOrderRecord;
        Mate::GpsDfpn::ChildMask::Extra zeroWords{};
        emptyOrderRecord.solved.set_extended_words(zeroWords);
        emptyOrderRecord.dag_moves.set_extended_words(zeroWords);
        const bool emptyConverted = moveOrder && moveOrder->to_ordered(emptyOrderRecord)
                                 && moveOrder->to_canonical(emptyOrderRecord);
        tester.test("GPS empty child flags convert without retaining empty extension",
                    emptyConverted && emptyOrderRecord.solved == 0 && emptyOrderRecord.dag_moves == 0
                    && !emptyOrderRecord.solved.has_extended_words()
                    && !emptyOrderRecord.dag_moves.has_extended_words());
        Mate::GpsDfpn::Record orderRecord;
        orderRecord.solved.set(0);
        orderRecord.solved.set(65);
        orderRecord.dag_moves.set(2);
        orderRecord.dag_moves.set(79);
        const bool toOrdered = moveOrder && moveOrder->to_ordered(orderRecord);
        const bool orderedFlags = toOrdered && orderRecord.solved.test(79) && orderRecord.solved.test(14)
                               && orderRecord.dag_moves.test(77) && orderRecord.dag_moves.test(0);
        const bool toCanonical = moveOrder && moveOrder->to_canonical(orderRecord);
        tester.test("GPS record child flags follow moves across order changes",
                    orderedFlags && toCanonical && orderRecord.solved.test(0) && orderRecord.solved.test(65)
                    && orderRecord.solved.count() == 2 && orderRecord.dag_moves.test(2)
                    && orderRecord.dag_moves.test(79) && orderRecord.dag_moves.count() == 2);
        auto duplicateMoves = reversedMoves;
        duplicateMoves[0] = duplicateMoves[1];
        orderRecord.solved.set(80);
        tester.test("GPS record child flag conversion rejects invalid inputs",
                    !Mate::GpsDfpn::RecordMoveOrder::make(canonicalMoves, duplicateMoves)
                    && moveOrder && !moveOrder->to_ordered(orderRecord)
                    && orderRecord.solved.test(0) && orderRecord.solved.test(65) && orderRecord.solved.test(80));
        const std::vector<Move> selectedMoves = {canonicalMoves[65], canonicalMoves[0], canonicalMoves[4]};
        const auto subsetOrder = Mate::GpsDfpn::RecordMoveSubset::make(canonicalMoves, selectedMoves);
        Mate::GpsDfpn::Record subsetSource;
        subsetSource.solved.set(0);
        subsetSource.solved.set(79);
        subsetSource.dag_moves.set(65);
        subsetSource.dag_moves.set(78);
        auto selectedRecord = subsetOrder ? subsetOrder->select(subsetSource) : std::nullopt;
        const bool selectedFlags = selectedRecord && selectedRecord->solved.test(1)
                                && selectedRecord->solved.count() == 1 && selectedRecord->dag_moves.test(0)
                                && selectedRecord->dag_moves.count() == 1;
        if (selectedRecord)
        {
            selectedRecord->solved.set(2);
            selectedRecord->dag_moves.reset();
            selectedRecord->dag_moves.set(2);
            selectedRecord->node_count = 42;
        }
        const auto mergedRecord = subsetOrder && selectedRecord ? subsetOrder->merge(subsetSource, *selectedRecord) : std::nullopt;
        tester.test("GPS partial child flags preserve omitted moves",
                    selectedFlags && mergedRecord && mergedRecord->solved.test(0) && mergedRecord->solved.test(4)
                    && mergedRecord->solved.test(79) && mergedRecord->solved.count() == 3
                    && mergedRecord->dag_moves.test(4) && !mergedRecord->dag_moves.test(65)
                    && mergedRecord->dag_moves.test(78) && mergedRecord->dag_moves.count() == 2
                    && mergedRecord->node_count == 42 && subsetSource.solved.count() == 2);
        auto duplicateSubset = selectedMoves;
        duplicateSubset[2] = duplicateSubset[0];
        if (selectedRecord) selectedRecord->solved.set(selectedMoves.size());
        tester.test("GPS partial child flags reject duplicate moves and stray flags",
                    !Mate::GpsDfpn::RecordMoveSubset::make(canonicalMoves, duplicateSubset)
                    && subsetOrder && selectedRecord && !subsetOrder->merge(subsetSource, *selectedRecord));
        pos_init("9/9/9/9/6rG1/8l/8b/8K/6k2 w p 1");
        const auto discoveredNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        auto discoveredChecks = generate_check_moves(pos).moves;
        const bool discoveredSorted = discoveredNumbers && Mate::GpsDfpn::order_osl_generated_checks(pos, *discoveredNumbers, discoveredChecks);
        if (discoveredSorted)
            Mate::GpsDfpn::order_osl_segments(pos, discoveredChecks);
        tester.test("GPS OSL initial order for lance discovered check",
                    discoveredSorted && USIEngine::move(discoveredChecks)
                        == " 1g2h+ 1g2f+ 3e3h+ 1g2h 1g2f 3e3h");
        // muso008: 玉の隣の角を動かして香の利きを開く。成・不成の間に飛車手が入る。
        pos_init("1p3k1nn/R4Bg1p/4l4/5Ll1L/6p1R/6g2/4+p2N1/9/9 b b2g4sn14p 9");
        const auto lanceBishopNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        auto lanceBishopMoves = generate_check_moves(pos).moves;
        const bool lanceBishopOrdered = lanceBishopNumbers
            && Mate::GpsDfpn::order_osl_generated_checks(pos, *lanceBishopNumbers, lanceBishopMoves);
        const bool lanceBishopRaw = lanceBishopOrdered && USIEngine::move(lanceBishopMoves)
            == " 4b5a+ 4b3c+ 4b2d+ 4b3a+ 4b5c+ 9b5b+ 4b5a 4b3c 4b2d 4b3a 4b5c";
        if (lanceBishopOrdered)
            Mate::GpsDfpn::order_osl_segments(pos, lanceBishopMoves);
        tester.test("GPS OSL order for bishop opening a lance check",
                    lanceBishopRaw && USIEngine::move(lanceBishopMoves)
                        == " 4b2d+ 4b5c+ 4b3c+ 4b5a+ 4b3a+ 9b5b+ 4b2d 4b5c 4b3c 4b5a 4b3a");
        // muso002: 1fの歩は1iの香の利きを遮り、通常の盤上王手より後に生成される。
        pos_init("5g1l1/3+P4p/1R1B2+B2/3np1L1k/7p1/5L2P/5rN2/6N2/8L b S3P3g3sn10p 9");
        const auto lancePawnNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        auto lancePawnMoves = generate_check_moves(pos).moves;
        const Move lancePawn = USIEngine::to_move(pos, "1f1e");
        const Move directHorse = USIEngine::to_move(pos, "3c1e");
        const bool lancePawnOrdered = lancePawnNumbers
            && Mate::GpsDfpn::order_osl_generated_checks(pos, *lancePawnNumbers, lancePawnMoves);
        const bool lancePawnRaw = lancePawnOrdered && USIEngine::move(lancePawnMoves)
            == " 3c1e 1f1e 3h2f 3c2d 3c2c 6c4a+ 3c3b S*2c S*1e 6c4a";
        if (lancePawnOrdered) Mate::GpsDfpn::order_osl_segments(pos, lancePawnMoves);
        tester.test("GPS OSL orders a pawn blocking a lance after direct checks",
                    lancePawn.is_ok() && directHorse.is_ok()
                    && Mate::GpsDfpn::osl_lance_blocker_pawn_push(pos, lancePawn)
                    && !Mate::GpsDfpn::osl_lance_blocker_pawn_push(pos, directHorse)
                    && lancePawnRaw && USIEngine::move(lancePawnMoves)
                        == " 3c1e 1f1e 3h2f 3c2d 3c2c 6c4a+ S*1e S*2c 3c3b 6c4a");
        // muso002: 香を遮る歩の成・不成は、桂の王手より後に生成される。
        pos_init("5g1l1/3+P2s1k/3B5/3np1p1P/6+RN1/5L1p1/5r3/9/8L b 4Pb3g3s2nl9p 1");
        const auto promotedLancePawnNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        auto promotedLancePawnMoves = generate_check_moves(pos).moves;
        const Move promotedLancePawn = USIEngine::to_move(pos, "1d1c+");
        const bool promotedLancePawnOrdered = promotedLancePawnNumbers
            && Mate::GpsDfpn::order_osl_generated_checks(pos, *promotedLancePawnNumbers, promotedLancePawnMoves);
        const bool promotedLancePawnRaw = promotedLancePawnOrdered && USIEngine::move(promotedLancePawnMoves)
            == " 2e1c+ 1d1c+ 1d1c";
        if (promotedLancePawnOrdered) Mate::GpsDfpn::order_osl_segments(pos, promotedLancePawnMoves);
        tester.test("GPS OSL orders promoting lance-blocking pawn with its pair",
                    promotedLancePawn.is_ok() && Mate::GpsDfpn::osl_lance_blocker_pawn_push(pos, promotedLancePawn)
                    && promotedLancePawnRaw && USIEngine::move(promotedLancePawnMoves)
                        == " 2e1c+ 1d1c+ 1d1c");
        // muso002: 4eの桂が香の利きを開く場合、移動先ごとに成・不成を並べる。
        pos_init("5g1l1/3+P2s2/3B1k2p/3np2p1/5N1+R1/5L1N1/5r3/9/8L b 4Pb3g3snl10p 21");
        const auto lanceKnightNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        auto lanceKnightMoves = generate_check_moves(pos).moves;
        const Move lanceKnight = USIEngine::to_move(pos, "4e5c+");
        const bool lanceKnightOrdered = lanceKnightNumbers
            && Mate::GpsDfpn::order_osl_generated_checks(pos, *lanceKnightNumbers, lanceKnightMoves);
        const bool lanceKnightRaw = lanceKnightOrdered && USIEngine::move(lanceKnightMoves)
            == " 4e5c+ 4e5c 4e3c+ 4e3c P*4d 2e3d 6c5d+ 6c5b+ 6c5d 6c5b";
        if (lanceKnightOrdered) Mate::GpsDfpn::order_osl_segments(pos, lanceKnightMoves);
        tester.test("GPS OSL orders lance-opening knight promotion pairs",
                    lanceKnight.is_ok() && Mate::GpsDfpn::osl_lance_blocker_knight_move(pos, lanceKnight)
                    && lanceKnightRaw && USIEngine::move(lanceKnightMoves)
                        == " P*4d 4e5c+ 4e5c 4e3c+ 4e3c 2e3d 6c5d+ 6c5d 6c5b+ 6c5b");
        // muso002: 香の遮り駒の馬をまとめ、別の角の成・不成を分断しない。
        pos_init("5g1l1/3+P2s1p/3B1kp2/4p3P/1+R3+B1p1/5L3/5rN2/6N2/8L b N3P3g3snl9p 1");
        const auto lanceHorseNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        auto lanceHorseMoves = generate_check_moves(pos).moves;
        const bool lanceHorseOrdered = lanceHorseNumbers
            && Mate::GpsDfpn::order_osl_generated_checks(pos, *lanceHorseNumbers, lanceHorseMoves);
        if (lanceHorseOrdered) Mate::GpsDfpn::order_osl_segments(pos, lanceHorseMoves);
        tester.test("GPS OSL keeps a lance-opening horse in its generation phase",
                    lanceHorseOrdered && USIEngine::move(lanceHorseMoves)
                        == " 4e8i 4e7h 4e1h 4e2g 4e5f 4e3f 4e5e N*5e 4e3e N*3e 4e5d P*4d 4e1b 4e6g 4e4d 4e3d 4e2c 6c5d+ 6c5d 6c5b+ 6c5b");
        pos_init("5g1l1/3+P2s2/5k2p/3n5/4+B+BGp1/5L3/5rN2/6N2/8L b 6Pr2g3snl9p 1");
        const auto lanceHorseGoldNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        auto lanceHorseGoldMoves = generate_check_moves(pos).moves;
        const bool lanceHorseGoldOrdered = lanceHorseGoldNumbers
            && Mate::GpsDfpn::order_osl_generated_checks(pos, *lanceHorseGoldNumbers, lanceHorseGoldMoves);
        if (lanceHorseGoldOrdered) Mate::GpsDfpn::order_osl_segments(pos, lanceHorseGoldMoves);
        tester.test("GPS OSL orders direct gold checks before lance-opening horse",
                    lanceHorseGoldOrdered && USIEngine::move(lanceHorseGoldMoves)
                        == " 3e4d 4e8i 4e7h 4e1h 4e2g 4e5f 4e3f 4e5d 5e4d 4e4d P*4d 4e3d 4e6c 4e7b 4e1b 4e8a 4e6g 4e2c 3e3d 5e6e 5e5d 5e3c");
        pos_init("5+B1l1/3+P4p/5ks2/3n4P/5G1p1/3+B1L3/5rN2/6N2/8L b 7Pr3g3snl7p 1");
        const auto lanceGoldNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        auto lanceGoldMoves = generate_check_moves(pos).moves;
        const bool lanceGoldOrdered = lanceGoldNumbers
            && Mate::GpsDfpn::order_osl_generated_checks(pos, *lanceGoldNumbers, lanceGoldMoves);
        if (lanceGoldOrdered) Mate::GpsDfpn::order_osl_segments(pos, lanceGoldMoves);
        tester.test("GPS OSL keeps a lance-opening gold in its generation phase",
                    lanceGoldOrdered && USIEngine::move(lanceGoldMoves)
                        == " 6f4d 4e5e 4e3e P*4d 4e5d 4e4d 4e3d 6f6e 4a5b 6f7f 6f3c 4a4b 4a3b");
        // muso028: 香の利きを開く銀の３手は、角の直接王手と別の生成段階。
        pos_init("5k1+Pl/3gp4/1+P1l5/6p+S1/9/5SP1N/B5B2/1+n1r1L3/5N1Sg b Pr2gsnl12p 9");
        const auto lanceSilverNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        auto lanceSilverMoves = generate_check_moves(pos).moves;
        const bool lanceSilverOrdered = lanceSilverNumbers
            && Mate::GpsDfpn::order_osl_generated_checks(pos, *lanceSilverNumbers, lanceSilverMoves);
        if (lanceSilverOrdered) Mate::GpsDfpn::order_osl_segments(pos, lanceSilverMoves);
        tester.test("GPS OSL keeps a lance-opening silver in its generation phase",
                    lanceSilverOrdered && USIEngine::move(lanceSilverMoves)
                        == " 9g4b+ 4f5g 4f5e 4f3e P*4b 2a3a 9g3a+");
        // muso031h: 香の利きを開く成銀も、別の馬の王手と同じ区間に入れない。
        pos_init("6gk1/8n/P2n1n+B1p/4+R2+S1/3p2pLP/5Pl2/9/2N4PG/3G1+p3 b 4Prbg3s2l6p 29");
        const auto lanceProSilverNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        auto lanceProSilverMoves = generate_check_moves(pos).moves;
        const bool lanceProSilverOrdered = lanceProSilverNumbers
            && Mate::GpsDfpn::order_osl_generated_checks(pos, *lanceProSilverNumbers, lanceProSilverMoves);
        if (lanceProSilverOrdered) Mate::GpsDfpn::order_osl_segments(pos, lanceProSilverMoves);
        tester.test("GPS OSL keeps a lance-opening promoted silver in its generation phase",
                    lanceProSilverOrdered && USIEngine::move(lanceProSilverMoves)
                        == " 3c2b 2d3d 2d1d 2d1c 3c4c 3c3b 3c1a");
        // muso005: 玉から２升離れた角も、香の利きを開く角の段階にまとめる。
        pos_init("+r2k2ln1/5l3/2pBS1pnp/3L1pP1s/3s1N3/R4N3/9/9/9 b 2Pb4gsl11p 1");
        const auto distantLanceBishopNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        auto distantLanceBishopMoves = generate_check_moves(pos).moves;
        const bool distantLanceBishopOrdered = distantLanceBishopNumbers
            && Mate::GpsDfpn::order_osl_generated_checks(pos, *distantLanceBishopNumbers, distantLanceBishopMoves);
        const auto distantLanceBishopRaw = distantLanceBishopMoves;
        if (distantLanceBishopOrdered) Mate::GpsDfpn::order_osl_segments(pos, distantLanceBishopMoves);
        tester.test("GPS OSL orders a distant lance-opening bishop",
                    distantLanceBishopOrdered && USIEngine::move(distantLanceBishopRaw)
                      == " 5c6b+ 5c6b 6c7b+ 6c8a+ 6c5d+ 6c5b+ 6c4a+ 6c7d+ 6c8e+ P*6b 5c5b+ 5c5b 9f9a+ 6c7b 6c8a 6c5d 6c5b 6c4a 6c7d 6c8e 9f9a"
                    && USIEngine::move(distantLanceBishopMoves)
                      == " 5c6b+ 5c6b 6c8e+ 6c5d+ 6c5b+ P*6b 6c4a+ 6c7d+ 6c7b+ 6c8a+ 5c5b+ 5c5b 9f9a+ 6c8e 6c5d 6c5b 6c4a 6c7d 6c7b 6c8a 9f9a");
        // muso003: 角の直接王手も、龍の利きを開く場合は飛車の段階で生成する。
        pos_init("nn7/1LS1p4/1p7/1k1B1+R3/1s3l3/+nP7/3n5/2P6/9 b Grb3g2s2l14p 1");
        const auto rookOpeningNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        auto rookOpeningMoves = generate_check_moves(pos).moves;
        const bool rookOpeningOrdered = rookOpeningNumbers
            && Mate::GpsDfpn::order_osl_generated_checks(pos, *rookOpeningNumbers, rookOpeningMoves);
        if (rookOpeningOrdered) Mate::GpsDfpn::order_osl_segments(pos, rookOpeningMoves);
        tester.test("GPS OSL orders bishop checks that open a rook line",
                    rookOpeningOrdered && USIEngine::move(rookOpeningMoves)
                      == " 8f8e 7b8c+ 6d1i 6d2h 6d3g 6d5e G*7e 6d5c+ 6d5c 6d4b+ 6d4b 6d3a+ 6d3a 6d4f 6d7e G*9e G*7d G*9d 6d7c+ 6d7c");
        pos_init("4k4/9/3LGL3/9/9/9/9/4r4/4K4 b P 1");
        const auto checkedNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        auto checkedMoves = generate_check_moves(pos).moves;
        const auto beforeCheckedMoves = checkedMoves;
        const auto checkedEscapes = Mate::GpsDfpn::generate_escape_moves(pos).moves;
        auto wrongTurnNumbers = checkedNumbers;
        const bool wrongTurn = wrongTurnNumbers && !checkedEscapes.empty()
                            && bool(wrongTurnNumbers->apply(checkedEscapes.front()));
        tester.test("GPS OSL raw check ordering rejects mismatched turn",
                    wrongTurn && !Mate::GpsDfpn::order_osl_raw_checks(pos, *wrongTurnNumbers, checkedMoves)
                    && checkedMoves == beforeCheckedMoves);
        pos_init("5b2g/6k1b/5n1rK/6S2/7Rg/9/9/9/9 b p 2");
        const auto counterNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        auto counterChecks = generate_check_moves(pos).moves;
        const bool counterOrdered = counterNumbers && Mate::GpsDfpn::order_osl_generated_checks(pos, *counterNumbers, counterChecks);
        if (counterOrdered)
            Mate::GpsDfpn::order_osl_segments(pos, counterChecks);
        tester.test("GPS OSL orders counterchecks while in check",
                    counterOrdered && USIEngine::move(counterChecks) == " 3d2c+ 3d2c 2e2c+");
        pos_init("1ns1g1sn1/2rgk2b1/lpppp1p1G/5P3/p5P1p/b8/P1PPP1N1P/LG1S3+p1/1N1KS3L b RL3p 59");
        using Mate::GpsDfpn::OslEscapePhase;
        using Mate::GpsDfpn::osl_escape_phase;
        tester.test("GPS OSL escape phases classify captures king and blocks",
                    osl_escape_phase(pos, USIEngine::to_move(pos, "9g9f")) == std::make_pair(OslEscapePhase::Capture, 0)
                    && osl_escape_phase(pos, USIEngine::to_move(pos, "6i5h")) == std::make_pair(OslEscapePhase::King, 0)
                    && osl_escape_phase(pos, USIEngine::to_move(pos, "8h8g")) == std::make_pair(OslEscapePhase::BlockMove, 2)
                    && osl_escape_phase(pos, USIEngine::to_move(pos, "R*7h")) == std::make_pair(OslEscapePhase::BlockDrop, 1)
                    && !osl_escape_phase(pos, Move::none()));
        const auto escapeInput = Mate::GpsDfpn::generate_escape_moves(pos).moves;
        const auto escapeOrderSfen = pos.sfen();
        const auto escapeOrderKey = pos.key();
        const auto escapeGenerated = Mate::GpsDfpn::osl_escape_generated_order(pos, escapeInput);
        tester.test("GPS OSL full-width initial escape generation order",
                    escapeGenerated && USIEngine::move(*escapeGenerated)
                        == " 9g9f 6i5h 6i7i 8h7h L*7h R*7h 8h8g L*8g R*8g"
                    && pos.key() == escapeOrderKey && pos.sfen() == escapeOrderSfen);
        const auto cheapEscapes = Mate::GpsDfpn::osl_escape_cheap_order(pos, escapeInput);
        tester.test("GPS OSL cheap escapes retain one drop per blocking square",
                    cheapEscapes && USIEngine::move(*cheapEscapes)
                        == " 9g9f 6i5h 6i7i 8h7h L*7h 8h8g L*8g"
                    && pos.key() == escapeOrderKey && pos.sfen() == escapeOrderSfen);
        const auto escapeNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        const auto dfpnEscapes = escapeNumbers ? Mate::GpsDfpn::osl_escape_dfpn_order(pos, *escapeNumbers, escapeInput)
                                                : std::nullopt;
        tester.test("GPS OSL dfpn escapes combine cheap and full orders",
                    dfpnEscapes && USIEngine::move(*dfpnEscapes)
                        == " 9g9f 6i7i 6i5h 8h7h L*7h L*8g 8h8g R*7h R*8g"
                    && pos.key() == escapeOrderKey && pos.sfen() == escapeOrderSfen);
        pos_init("l1gs1s2B/r2k1g3/p2ppp2n/1pL4p1/6p1p/nPP1PPPPP/P1+nPS4/2GK2G1L/L1SR3N1 b Bp 51");
        const auto unpromotedEscapes = Mate::GpsDfpn::generate_escape_moves(pos).moves;
        const auto initialEscapes = Mate::GpsDfpn::osl_escape_generated_order(pos, unpromotedEscapes);
        tester.test("GPS OSL initial escape generation defers unpromoted bishop",
                    initialEscapes && USIEngine::move(*initialEscapes)
                        == " 7h7g 1a7g+ 6h7g 6h5i 6h5h"
                    && std::find(unpromotedEscapes.begin(), unpromotedEscapes.end(), USIEngine::to_move(pos, "1a7g"))
                         != unpromotedEscapes.end());
        const auto unpromotedNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        const auto finalEscapes = unpromotedNumbers
                                ? Mate::GpsDfpn::osl_escape_dfpn_order(pos, *unpromotedNumbers, unpromotedEscapes)
                                : std::nullopt;
        tester.test("GPS OSL dfpn escapes append deferred unpromoted bishop",
                    finalEscapes && USIEngine::move(*finalEscapes)
                        == " 7h7g 1a7g+ 6h5i 6h5h 6h7g 1a7g");
        pos_init("9/9/9/4K4/b8/3B5/k8/P8/9 w - 2");
        const auto delayNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        const auto delayInput = Mate::GpsDfpn::generate_escape_moves(pos).moves;
        const auto noDelay = delayNumbers ? Mate::GpsDfpn::osl_escape_dfpn_order(pos, *delayNumbers, delayInput) : std::nullopt;
        const auto withDelay = delayNumbers ? Mate::GpsDfpn::osl_escape_dfpn_order(pos, *delayNumbers, delayInput, SQ_98) : std::nullopt;
        const auto delayedCheap = delayNumbers ? Mate::GpsDfpn::osl_escape_dfpn_order(pos, *delayNumbers, delayInput, SQ_98, false) : std::nullopt;
        const auto invalidDelay = delayNumbers ? Mate::GpsDfpn::osl_escape_dfpn_order(pos, *delayNumbers, delayInput, Square(SQ_NB + 1)) : std::nullopt;
        tester.test("GPS OSL dfpn delayed escape uses last move destination",
                    noDelay && withDelay && !invalidDelay
                    && USIEngine::move(*noDelay) == " 9g8f 9g9f 9g8g 9g9h"
                    && USIEngine::move(*withDelay) == " 9g9h 9g8f 9g9f 9g8g"
                    && delayedCheap && USIEngine::move(*delayedCheap) == " 9g9h");
#if defined(GPS_DFPN_TRACE_COMPARE)
        {
            // muso005: オラクル受方局面の保存済みlast_to=8aで、飛車合いが先になる。
            auto oraclePos = std::make_unique<Position>();
            const bool ready = !oraclePos->set("1R1k2ln1/2b2l3/1Bp3pnp/5pP1s/3s1N3/5N3/9/9/9 w 2S5Pr4g2l8p 1").has_value();
            const auto numbers = Mate::GpsDfpn::OslPieceNumbers::from_position(*oraclePos);
            const auto moves = Mate::GpsDfpn::generate_escape_moves(*oraclePos).moves;
            const auto order = numbers ? Mate::GpsDfpn::osl_escape_dfpn_order(*oraclePos, *numbers, moves, SQ_81)
                                       : std::nullopt;
            tester.test("GPS oracle escape order uses saved destination in muso005",
                        ready && order && USIEngine::move(*order) == " R*7a L*7a G*7a 6a5b 6a6b");

            auto recapturePos = std::make_unique<Position>();
            const bool recaptureReady = !recapturePos->set("3+R1kln1/2bP1l3/1Bp1S1pnp/5pP1s/3s1N3/5N3/9/9/9 w RSL5P4gl7p 1").has_value();
            std::vector<Mate::GpsDfpn::OslHistoryMove> history{
                {make_move_promote(SQ_81, SQ_71, B_ROOK), true},
                {make_move_drop(PAWN, SQ_61, WHITE), false},
                {make_move(SQ_71, SQ_61, B_DRAGON), true}};
            const auto delay = Mate::GpsDfpn::osl_recorded_delay_square(SQ_41, SQ_NB, history);
            const auto recaptureNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(*recapturePos);
            const auto recaptureMoves = Mate::GpsDfpn::generate_escape_moves(*recapturePos).moves;
            const auto recaptureOrder = recaptureNumbers
              ? Mate::GpsDfpn::osl_escape_dfpn_order(*recapturePos, *recaptureNumbers, recaptureMoves, delay)
              : std::nullopt;
            tester.test("GPS oracle recapture history delays escape ordering in muso005",
                        recaptureReady && delay == SQ_61 && recaptureOrder && recaptureOrder->size() >= 3
                        && USIEngine::move((*recaptureOrder)[0]) == "7b6a"
                        && USIEngine::move((*recaptureOrder)[1]) == "L*5a"
                        && USIEngine::move((*recaptureOrder)[2]) == "P*5a");
        }
#endif
        {
            // 部分幅の１手が解決済みでも、全幅の未解決応手の合流は証明されない。
            using namespace Mate::GpsDfpn;
            auto target = std::make_unique<Position>();
            const bool ready = !target->set("l2s5/2p1l+R3/slkp5/2N1p4/L1+B3+r2/9/1pP3B2/9/9 w 2N2P4g2sn11p 1").has_value();
            const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*target)};
            HistorySearchContext context(100, 32);
            const auto started = context.start(*target, history, BLACK, 0, 3);
            RecordTable records(BLACK);
            PathTable paths(BLACK);
            PathEncoding path(WHITE);
            auto defense = prepare_defense_node(*target, records, paths, path, false, nullptr, false, nullptr,
                                                &context, 3);
            const char* solvedMoves[] = {"3e3g", "5d5e", "3e5e", "S*5e", "N*5e", "G*5e", "3e4f"};
            for (std::size_t i = 0; i < defense.children.size(); ++i)
                for (const char* token : solvedMoves)
                    if (defense.children[i].move == USIEngine::to_move(*target, token)) defense.record.solved.set(i);
            const auto iteration = select_defense_iteration(*target, defense, path, 0, ProofDisproof(3, 46),
                                                             1, 0, 10000, true);
            tester.test("GPS full defense does not infer convergence from a solved partial move",
                        ready && started == HistoryStatus::Ready && defense.status == DefenseNodeStatus::Ready
                        && defense.children.size() == 15 && defense.record.solved.count() == 7
                        && !defense.record.false_branch && !iteration.false_branch && iteration.proof_sum == 8
                        && iteration.status == DefenseIterationStatus::Threshold);
        }
        {
            auto target = std::make_unique<Position>();
            const bool ready = !target->set("l2s5/2p1l4/slk1+R4/2Npp4/L1+B3+r2/9/1pP6/9/9 w S3NPb4gs12p 1").has_value();
            const auto numbers = Mate::GpsDfpn::OslPieceNumbers::from_position(*target);
            const auto escapes = Mate::GpsDfpn::generate_escape_moves(*target).moves;
            const auto cheap = numbers ? Mate::GpsDfpn::osl_escape_dfpn_order(*target, *numbers, escapes, SQ_53, false) : std::nullopt;
            const auto full = numbers ? Mate::GpsDfpn::osl_escape_dfpn_order(*target, *numbers, escapes, SQ_53, true) : std::nullopt;
            tester.test("GPS grandparent delay keeps interposition in full width",
                        ready && cheap && full && USIEngine::move(*cheap) == " 5b5c"
                        && std::find(full->begin(), full->end(), USIEngine::to_move(*target, "S*6c")) != full->end());
        }
        using Mate::GpsDfpn::OslHistoryMove;
        std::vector<OslHistoryMove> suitableHistory = {
            {make_move(SQ_45, SQ_55, W_ROOK), false},
            {make_move_drop(GOLD, SQ_57, BLACK), false},
            {make_move(SQ_55, SQ_57, W_ROOK), true}};
        const bool suitableMoves = Mate::GpsDfpn::osl_grandparent_suitable(suitableHistory);
        const bool newDelaySquare = Mate::GpsDfpn::osl_recorded_delay_square(SQ_59, SQ_NB, suitableHistory) == SQ_57;
        const bool savedDelaySquare = Mate::GpsDfpn::osl_recorded_delay_square(SQ_59, SQ_58, suitableHistory) == SQ_58;
        suitableHistory[1].captured = true;
        const bool captureRejected = !Mate::GpsDfpn::osl_grandparent_suitable(suitableHistory);
        suitableHistory[1].captured = false;
        suitableHistory[2].move = make_move(SQ_45, SQ_57, W_ROOK);
        const bool originRejected = !Mate::GpsDfpn::osl_grandparent_suitable(suitableHistory);
        suitableHistory.pop_back();
        tester.test("GPS delay history requires an uncaptured interposition and recapture",
                    suitableMoves && newDelaySquare && savedDelaySquare && captureRejected && originRejected
                    && !Mate::GpsDfpn::osl_grandparent_suitable(suitableHistory)
                    && Mate::GpsDfpn::osl_recorded_delay_square(SQ_59, SQ_NB, suitableHistory) == SQ_59);
        Mate::GpsDfpn::RecordTable delayRecords(BLACK);
        Mate::GpsDfpn::PathTable delayPaths(BLACK);
        const Mate::GpsDfpn::PathEncoding delayPath(WHITE);
        auto firstDelayNode = Mate::GpsDfpn::prepare_defense_node(pos, delayRecords, delayPaths, delayPath, false,
                                                                  noDelay ? &*noDelay : nullptr);
        bool delayedRecordValid = noDelay && withDelay && firstDelayNode.status == Mate::GpsDfpn::DefenseNodeStatus::Ready
                               && !firstDelayNode.children.empty();
        Move rememberedEscape = Move::none();
        if (delayedRecordValid)
        {
            rememberedEscape = firstDelayNode.children.front().move;
            firstDelayNode.record.solved.set(0);
            firstDelayNode.record.dag_moves.set(0);
            const auto stored = firstDelayNode.record_for_table();
            delayedRecordValid = stored && delayRecords.store(pos.board_key(), *stored);
        }
        const auto secondDelayNode = Mate::GpsDfpn::prepare_defense_node(pos, delayRecords, delayPaths, delayPath, false,
                                                                          withDelay ? &*withDelay : nullptr);
        const auto remembered = std::find_if(secondDelayNode.children.begin(), secondDelayNode.children.end(),
                                              [rememberedEscape](const auto& child) { return child.move == rememberedEscape; });
        delayedRecordValid = delayedRecordValid && secondDelayNode.status == Mate::GpsDfpn::DefenseNodeStatus::Ready
                          && remembered != secondDelayNode.children.end() && remembered != secondDelayNode.children.begin()
                          && remembered->skipped
                          && secondDelayNode.record.dag_moves.test(std::size_t(remembered - secondDelayNode.children.begin()));
        tester.test("GPS defense record follows moves when last destination changes", delayedRecordValid);
        const auto cheapSubset = delayedCheap ? Mate::GpsDfpn::RecordMoveSubset::make(delayInput, *delayedCheap) : std::nullopt;
        const Move omittedEscape = USIEngine::to_move(pos, "9g8f");
        const auto omittedIt = std::find(delayInput.begin(), delayInput.end(), omittedEscape);
        Mate::GpsDfpn::Record delayedCanonical;
        if (omittedIt != delayInput.end())
            delayedCanonical.solved.set(std::size_t(omittedIt - delayInput.begin()));
        const auto cheapRecord = cheapSubset ? cheapSubset->select(delayedCanonical) : std::nullopt;
        const auto restoredRecord = cheapSubset && cheapRecord ? cheapSubset->merge(delayedCanonical, *cheapRecord) : std::nullopt;
        tester.test("GPS partial escape record preserves a delayed full-width move",
                    omittedIt != delayInput.end() && cheapRecord && cheapRecord->solved.count() == 0
                    && restoredRecord && restoredRecord->solved.test(std::size_t(omittedIt - delayInput.begin()))
                    && restoredRecord->solved.count() == 1);
        Mate::GpsDfpn::RecordTable partialRecords(BLACK);
        partialRecords.store(pos.board_key(), delayedCanonical);
        auto partialDefense = Mate::GpsDfpn::prepare_defense_node(pos, partialRecords, delayPaths, delayPath, false,
                                                                 delayedCheap ? &*delayedCheap : nullptr, true);
        const bool partialReady = partialDefense.status == Mate::GpsDfpn::DefenseNodeStatus::Ready
                               && partialDefense.children.size() == 1 && partialDefense.record.need_full_width == 0;
        if (partialReady) partialDefense.record.solved.set(0);
        const auto mergedPartial = partialDefense.record_for_table();
        tester.test("GPS partial defense node preserves omitted solved moves",
                    partialReady && mergedPartial && mergedPartial->solved.count() == 2
                    && omittedIt != delayInput.end()
                    && mergedPartial->solved.test(std::size_t(omittedIt - delayInput.begin())));
        {
            using namespace Mate::GpsDfpn;
            const std::vector<ExactHistoryPosition> hist{ExactHistoryPosition(pos)};
            HistorySearchContext context(100, 32);
            const auto started = context.start(pos, hist, BLACK, 0, 3);
            Record initial(pos.hand_of(BLACK), pos.hand_of(WHITE));
            if (omittedIt != delayInput.end()) initial.solved.set(std::size_t(omittedIt - delayInput.begin()));
            const bool initialSaved = context.store(pos, 3, Move::none(), PIECE_NB, initial);
            auto part = prepare_defense_node(pos, partialRecords, delayPaths, delayPath, false,
                                             delayedCheap ? &*delayedCheap : nullptr, true, nullptr,
                                             &context, 3);
            bool ok = started == HistoryStatus::Ready && initialSaved && part.status == DefenseNodeStatus::Ready
                   && part.children.size() == 1;
            if (ok) {
                const auto iteration = select_defense_iteration(pos, part, delayPath, 0, ProofDisproof(100, 100),
                                                                 1, 0, 100, true);
                ok = iteration.status == DefenseIterationStatus::Descend && iteration.selected == 0;
            }
            Record childResult;
            childResult.proof_disproof = ProofDisproof(3, 4);
            if (ok) ok = update_history_defense_child(pos, part, 0, context, &childResult) == ChildUpdateStatus::Continue
                      && part.children[0].state.record.proof_disproof == childResult.proof_disproof;
            if (ok) part.record.solved.set(0);
            if (ok) {
                const auto exhausted = select_defense_iteration(pos, part, delayPath, 0, ProofDisproof(100, 100),
                                                                 1, 0, 100, true);
                ok = exhausted.status == DefenseIterationStatus::NoCandidate;
            }
            ok = ok && save_history_defense_node(pos, context, part);
            Record restored;
            ok = ok && context.probe(pos, 3, Move::none(), PIECE_NB, restored)
               && restored.solved.count() == 2
               && omittedIt != delayInput.end() && restored.solved.test(std::size_t(omittedIt - delayInput.begin()));
            part.record.proof_disproof = ProofDisproof::checkmate();
            ok = ok && !save_history_defense_node(pos, context, part);
            tester.test("GPS history partial escape preserves canonical children and rejects partial mate", ok);
        }
        {
            using namespace Mate::GpsDfpn;
            const std::vector<ExactHistoryPosition> hist{ExactHistoryPosition(pos)};
            BoundedArena arena(1024 * 1024);
            ConcurrentHistoryRecordTable shared(arena, 100, 32, 8, false);
            HistorySearchContext first(100, 32, nullptr, 0, true, false, &shared, 0);
            HistorySearchContext second(100, 32, nullptr, 0, true, false, &shared, 1);
            bool ok = first.start(pos, hist, BLACK, 0, 3) == HistoryStatus::Ready
                   && second.start(pos, hist, BLACK, 0, 3) == HistoryStatus::Ready
                   && shared.activate_parallel();
            auto partial = prepare_defense_node(pos, partialRecords, delayPaths, delayPath, false,
                                               delayedCheap ? &*delayedCheap : nullptr, true, nullptr, &first, 3);
            ok = ok && partial.status == DefenseNodeStatus::Ready && partial.children.size() == 1;
            auto full = prepare_defense_node(pos, partialRecords, delayPaths, delayPath, false,
                                            nullptr, false, nullptr, &second, 3);
            ok = ok && full.status == DefenseNodeStatus::Ready && full.record.need_full_width == 1
                    && save_history_defense_node(pos, second, full);
            if (ok) partial.record.solved.set(0);
            ok = ok && save_history_defense_node(pos, first, partial);
            const auto retryPartial = prepare_defense_node(pos, partialRecords, delayPaths, delayPath, false,
                                                           delayedCheap ? &*delayedCheap : nullptr, true, nullptr,
                                                           &first, 3);
            ok = ok && retryPartial.status == DefenseNodeStatus::NeedsFullWidth;
            const auto resumed = prepare_defense_node(pos, partialRecords, delayPaths, delayPath, false,
                                                      nullptr, false, nullptr, &first, 3);
            const Move selected = delayedCheap && !delayedCheap->empty() ? delayedCheap->front() : Move::none();
            const auto child = std::find_if(resumed.children.begin(), resumed.children.end(),
                                            [selected](const auto& c) { return c.move == selected; });
            ok = ok && resumed.status == DefenseNodeStatus::Ready && resumed.record.need_full_width == 1
                    && child != resumed.children.end() && child->skipped;
            Record final(pos.hand_of(BLACK), pos.hand_of(WHITE));
            final.proof_disproof = ProofDisproof::checkmate();
            final.set_proof_pieces(HAND_ZERO);
            ok = ok && second.store(pos, 3, Move::none(), PIECE_NB, final)
                    && save_history_defense_node(pos, first, partial);
            const auto afterFinal = prepare_defense_node(pos, partialRecords, delayPaths, delayPath, false,
                                                         delayedCheap ? &*delayedCheap : nullptr, true, nullptr,
                                                         &first, 3);
            tester.test("GPS history defense resumes concurrent full width or final record",
                        ok && afterFinal.status == DefenseNodeStatus::Final
                        && afterFinal.record.proof_disproof.is_checkmate_success());
        }
#if !defined(__EMSCRIPTEN__)
        {
            using namespace Mate::GpsDfpn;
            const std::vector<ExactHistoryPosition> hist{ExactHistoryPosition(pos)};
            BoundedArena arena(1024 * 1024);
            ConcurrentHistoryRecordTable shared(arena, 100, 32, 8, false);
            HistorySearchContext staleContext(100, 32, nullptr, 0, true, false, &shared, 0);
            HistorySearchContext fullContext(100, 32, nullptr, 0, true, false, &shared, 1);
            bool ready = staleContext.start(pos, hist, BLACK, 0, 3) == HistoryStatus::Ready
                      && fullContext.start(pos, hist, BLACK, 0, 3) == HistoryStatus::Ready
                      && shared.activate_parallel();
            auto partial = prepare_defense_node(pos, partialRecords, delayPaths, delayPath, false,
                                                delayedCheap ? &*delayedCheap : nullptr, true, nullptr,
                                                &staleContext, 3);
            ready = ready && partial.status == DefenseNodeStatus::Ready && partial.children.size() == 1;
            if (ready) partial.record.solved.set(0);
            std::atomic<int> phase{0};
            std::atomic<bool> ok{ready};
            auto wait = [&](int target) {
                while (phase.load(std::memory_order_acquire) < target) std::this_thread::yield();
            };
            std::thread staleWorker([&] {
                wait(1);
                if (!save_history_defense_node(pos, staleContext, partial)) ok.store(false);
                phase.store(2, std::memory_order_release);
                wait(3);
                if (!save_history_defense_node(pos, staleContext, partial)) ok.store(false);
                phase.store(4, std::memory_order_release);
            });
            std::thread fullWorker([&] {
                auto full = prepare_defense_node(pos, partialRecords, delayPaths, delayPath, false,
                                                 nullptr, false, nullptr, &fullContext, 3);
                if (full.status != DefenseNodeStatus::Ready || full.record.need_full_width != 1
                    || !save_history_defense_node(pos, fullContext, full)) ok.store(false);
                phase.store(1, std::memory_order_release);
                wait(2);
                Record merged;
                const Move selected = delayedCheap && !delayedCheap->empty() ? delayedCheap->front() : Move::none();
                const auto selectedIt = std::find(delayInput.begin(), delayInput.end(), selected);
                if (!fullContext.probe(pos, 3, Move::none(), PIECE_NB, merged)
                    || merged.need_full_width != 1 || selectedIt == delayInput.end()
                    || !merged.solved.test(std::size_t(selectedIt - delayInput.begin()))) ok.store(false);
                Record final(pos.hand_of(BLACK), pos.hand_of(WHITE));
                final.proof_disproof = ProofDisproof::checkmate();
                final.set_proof_pieces(HAND_ZERO);
                if (!fullContext.store(pos, 3, Move::none(), PIECE_NB, final)) ok.store(false);
                phase.store(3, std::memory_order_release);
                wait(4);
            });
            staleWorker.join();
            fullWorker.join();
            const auto afterFinal = prepare_defense_node(pos, partialRecords, delayPaths, delayPath, false,
                                                         delayedCheap ? &*delayedCheap : nullptr, true, nullptr,
                                                         &staleContext, 3);
            tester.test("GPS stale partial defense cannot undo concurrent full-width or final history record",
                        ok.load() && afterFinal.status == DefenseNodeStatus::Final
                        && afterFinal.record.proof_disproof.is_checkmate_success());
        }
#endif // !defined(__EMSCRIPTEN__)
        partialDefense.record.need_full_width = 1;
        partialDefense.record.last_to = SQ_98;
        partialDefense.record.node_count = 100;
        const auto widenedRecord = partialDefense.record_for_table();
        const bool widenedStored = widenedRecord && partialRecords.store(pos.board_key(), *widenedRecord);
        bool disposableStored = false;
        if (!delayInput.empty())
        {
            pos.do_move(delayInput.back());
            const Mate::GpsDfpn::Record disposable(pos.hand_of(BLACK), pos.hand_of(WHITE));
            disposableStored = partialRecords.store(pos.board_key(), disposable);
            pos.undo_move(delayInput.back());
        }
        const auto removedRecords = partialRecords.collect(10);
        const auto loadedWidened = partialRecords.probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
        const auto widenedNode = Mate::GpsDfpn::prepare_defense_node(pos, partialRecords, delayPaths, delayPath, false,
                                                                    withDelay ? &*withDelay : nullptr);
        const auto omittedChild = std::find_if(widenedNode.children.begin(), widenedNode.children.end(),
                                                [omittedEscape](const auto& child) { return child.move == omittedEscape; });
        tester.test("GPS partial defense widening survives record storage and collection",
                    widenedStored && disposableStored && removedRecords == 1
                    && loadedWidened.need_full_width == 1 && loadedWidened.last_to == SQ_98
                    && loadedWidened.solved.count() == 2 && widenedNode.status == Mate::GpsDfpn::DefenseNodeStatus::Ready
                    && omittedChild != widenedNode.children.end() && omittedChild->skipped);
        Mate::GpsDfpn::RecordTable fullWidthRecords(BLACK);
        Mate::GpsDfpn::Record fullWidthRecord(pos.hand_of(BLACK), pos.hand_of(WHITE));
        fullWidthRecord.need_full_width = 1;
        fullWidthRecords.store(pos.board_key(), fullWidthRecord);
        const auto invalidPartial = Mate::GpsDfpn::prepare_defense_node(pos, fullWidthRecords, delayPaths, delayPath,
                                                                         false, delayedCheap ? &*delayedCheap : nullptr, true);
        tester.test("GPS partial defense node requests full width after widening",
                    invalidPartial.status == Mate::GpsDfpn::DefenseNodeStatus::NeedsFullWidth);
        pos_init("9/9/9/K5G1R/8B/9/5s2k/9/9 b Prbgsnlp 1");
        const auto cheapEmptySfen = pos.sfen();
        const Move cheapEmptyCheck = USIEngine::to_move(pos, "1e4h");
        const bool cheapEmptyLegal = cheapEmptyCheck.is_ok() && pos.pseudo_legal(cheapEmptyCheck, true)
                                  && pos.legal(cheapEmptyCheck) && pos.gives_check(cheapEmptyCheck);
        bool cheapNeedsFull = false;
        if (cheapEmptyLegal)
        {
            pos.do_move(cheapEmptyCheck);
            const auto numbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
            const auto escapes = Mate::GpsDfpn::generate_escape_moves(pos).moves;
            const auto cheap = numbers ? Mate::GpsDfpn::osl_escape_dfpn_order(pos, *numbers, escapes, SQ_48, false) : std::nullopt;
            const auto full = numbers ? Mate::GpsDfpn::osl_escape_dfpn_order(pos, *numbers, escapes, SQ_48, true) : std::nullopt;
            cheapNeedsFull = cheap && cheap->empty() && full && !full->empty() && full->size() == escapes.size();
            if (cheapNeedsFull)
            {
                Mate::GpsDfpn::RecordTable records(BLACK);
                Mate::GpsDfpn::PathTable paths(BLACK);
                const Mate::GpsDfpn::PathEncoding path(WHITE);
                const auto partial = Mate::GpsDfpn::prepare_defense_node(pos, records, paths, path, false, &*cheap, true);
                const auto complete = Mate::GpsDfpn::prepare_defense_node(pos, records, paths, path, false, &*full);
                cheapNeedsFull = partial.status == Mate::GpsDfpn::DefenseNodeStatus::NeedsFullWidth
                              && !partial.record.proof_disproof.is_final()
                              && complete.status == Mate::GpsDfpn::DefenseNodeStatus::Ready
                              && complete.record.need_full_width == 1;
            }
            pos.undo_move(cheapEmptyCheck);
        }
        tester.test("GPS empty cheap escapes still require full width", cheapNeedsFull && pos.sfen() == cheapEmptySfen);
        pos_init("4k4/9/3LGL3/9/9/9/9/9/4K4 b P 1");
        const auto numberedSfen = pos.sfen();
        const auto numberedKey = pos.key();
        const auto numbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        tester.test("GPS OSL piece numbers distinguish board and hand",
                    numbers && numbers->number_at(SQ_59) == 30 && numbers->number_at(SQ_51) == 31
                    && numbers->number_at(SQ_63) == 32 && numbers->number_at(SQ_43) == 33
                    && numbers->number_at(SQ_53) == 26 && numbers->number_at(SQ_NB) == -1
                    && numbers->number_at(SQ_55) == -1 && numbers->piece(0)
                    && numbers->piece(0)->piece == B_PAWN && numbers->piece(0)->square == SQ_NB
                    && !numbers->piece(-1) && !numbers->piece(40)
                    && pos.key() == numberedKey && pos.sfen() == numberedSfen);
        pos_init("9/9/2G1k1G2/9/2GG2G2/9/4N4/9/K3R4 b - 1");
        tester.test("GPS OSL piece numbers reject excess pieces",
                    !Mate::GpsDfpn::OslPieceNumbers::from_position(pos));
        pos_init("9/9/9/9/9/9/9/9/4K4 b P 1");
        const auto singleKing = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        tester.test("GPS OSL piece numbers permit a missing king",
                    singleKing && singleKing->number_at(SQ_59) == 30 && !singleKing->piece(31));
        pos_init("4k4/9/4p4/4R4/9/9/9/9/4K4 b P 1");
        const auto traceSfen = pos.sfen();
        const auto traceKey = pos.key();
        auto traceNumbers = Mate::GpsDfpn::OslPieceNumbers::from_position(pos);
        bool traceOk = bool(traceNumbers);
        std::vector<Move> traceMoves;
        std::vector<Mate::GpsDfpn::OslPieceNumbers::Undo> traceUndos;
        for (const char* token : {"5d5c+", "5a4a", "P*5b"})
        {
            if (!traceOk) break;
            const Move move = USIEngine::to_move(pos, token);
            const auto saved = traceNumbers->apply(move);
            if (!saved) { traceOk = false; break; }
            traceMoves.push_back(move);
            traceUndos.push_back(*saved);
            pos.do_move(move);
        }
        traceOk &= traceNumbers && traceNumbers->number_at(SQ_53) == 38
                && traceNumbers->piece(38)->piece == B_DRAGON
                && traceNumbers->number_at(SQ_52) == 0 && traceNumbers->piece(0)->piece == B_PAWN
                && traceNumbers->piece(1)->square == SQ_NB && traceNumbers->turn() == WHITE;
        if (traceNumbers)
            traceOk &= !traceNumbers->apply(Move::null()) && traceNumbers->turn() == WHITE
                    && !traceNumbers->apply(make_move_drop(PAWN, SQ_NB, WHITE))
                    && !traceNumbers->apply(make_move(SQ_NB, SQ_51, WHITE, PAWN))
                    && !traceNumbers->apply(make_move_drop(PAWN, SQ_52, WHITE))
                    && traceNumbers->number_at(SQ_52) == 0;
        while (!traceMoves.empty())
        {
            pos.undo_move(traceMoves.back());
            traceNumbers->undo(traceUndos.back());
            traceMoves.pop_back();
            traceUndos.pop_back();
        }
        traceOk &= traceNumbers && traceNumbers->number_at(SQ_53) == 0
                && traceNumbers->piece(0)->piece == W_PAWN && traceNumbers->number_at(SQ_54) == 38
                && traceNumbers->piece(38)->piece == B_ROOK && traceNumbers->piece(1)->square == SQ_NB
                && traceNumbers->turn() == BLACK && pos.key() == traceKey && pos.sfen() == traceSfen;
        tester.test("GPS OSL piece numbers follow capture promotion and drop and undo", traceOk);
        pos_init("9/9/9/9/9/9/9/9/4K4 b P 1");
        tester.test("GPS checking moves need a defender king", generate_check_moves(pos).moves.empty());
        {
            using namespace Mate::GpsDfpn;
            HistoryGpsSearch search;
            pos_init("l+B1g1ks1l/1+P2g4/p3ppng1/3p1b2p/9/2p5P/PG1P3K1/5+r3/LN6L w R2SN3Psn5p 86");
            std::vector<ExactHistoryPosition> defenseHistory{ExactHistoryPosition(pos)};
            Move lastDefenseHistoryMove = Move::none();
            bool defenseReplay = true;
            for (const char* token : {"4h5g", "2g2h", "5g4h", "2h2g", "4h5g", "2g2h",
                                      "5g4h", "2h2g", "4h5g", "2g2h", "5g4h"})
            {
                const Move move = USIEngine::to_move(pos, token);
                if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)) { defenseReplay = false; break; }
                pos.do_move(move);
                defenseHistory.emplace_back(pos);
                lastDefenseHistoryMove = move;
            }
            if (defenseReplay)
            {
                HistorySearchContext context(100, 32);
                const auto started = context.start(pos, defenseHistory, WHITE, 11, 1);
                RecordTable records(WHITE);
                PathTable paths(WHITE);
                PathEncoding path(WHITE);
                path.push(lastDefenseHistoryMove);
                const auto prior = pos.sfen();
                const auto pending = prepare_defense_node(pos, records, paths, path, false, nullptr, false,
                                                          nullptr, &context, 1);
                const auto adjudicated = prepare_defense_node(pos, records, paths, path, false, nullptr, false,
                                                              nullptr, &context, 1, Move::none(), PIECE_NB, true);
                const Move repetitionMove = USIEngine::to_move(pos, "2h2g");
                const auto repetition = context.probe_child(pos, repetitionMove, 0, pos.piece_on(repetitionMove.to_sq()));
                defenseReplay = started == HistoryStatus::Ready && repetition.status == HistoryStatus::Fourfold
                             && repetition.fourfold == FourfoldCheck::WhiteOnly
                             && pending.status == DefenseNodeStatus::Ready
                             && adjudicated.status == DefenseNodeStatus::Final
                             && adjudicated.record.proof_disproof.is_checkmate_fail()
                             && adjudicated.record.best_move == repetitionMove && pos.sfen() == prior;
            }
            tester.test("GPS history defense adjudicates a checking repetition", defenseReplay);
            pos_init("4k4/9/9/9/9/9/9/9/4K4 b - 1");
            const auto noCheckSfen = pos.sfen();
            const std::vector<ExactHistoryPosition> noCheckHistory{ExactHistoryPosition(pos)};
            const auto noCheck = search.run(pos, noCheckHistory, 0, 100, 10, 0);
            const auto noTable = search.run(pos, noCheckHistory, 0, 100, 0, 0);
            std::atomic<bool> stopped{true};
            const auto interrupted = search.run(pos, noCheckHistory, 0, 100, 10, 0, &stopped);
            tester.test("GPS history recursion handles terminal, table limit and stop",
                        noCheck.status() == HistoryGpsStatus::Complete && noCheck.nodes() == 1 && noCheck.plies() == 0
                        && noCheck.outcome() == HistoryGpsOutcome::NoMateWithinDepth
                        && noTable.status() == HistoryGpsStatus::TableLimit && noTable.nodes() == 1
                        && noTable.outcome() == HistoryGpsOutcome::Unresolved && !noTable.mate_move().is_ok()
                        && interrupted.status() == HistoryGpsStatus::Stopped && interrupted.nodes() == 0
                        && interrupted.outcome() == HistoryGpsOutcome::Unresolved && !interrupted.mate_move().is_ok()
                        && pos.sfen() == noCheckSfen);
            pos_init("4k4/9/3LGL3/9/9/9/9/9/9 b G 1");
            const auto mateSfen = pos.sfen();
            const std::vector<ExactHistoryPosition> mateHistory{ExactHistoryPosition(pos)};
            const auto mate = search.run(pos, mateHistory, 1, 10000, 10000, 0);
            const auto limited = search.run(pos, mateHistory, 1, 1, 10000, 0);
            tester.test("GPS history recursion proves a one-ply mate within its limits",
                        mate.status() == HistoryGpsStatus::Complete && mate.outcome() == HistoryGpsOutcome::MateWithinDepth && mate.plies() == 1
                        && mate.mate_move().is_ok() && limited.status() == HistoryGpsStatus::NodeLimit
                        && limited.nodes() <= 1 && pos.sfen() == mateSfen);
            pos_init("8k/9/6G2/9/4B4/9/9/9/K8 b - 1");
            const auto threeSfen = pos.sfen();
            const std::vector<ExactHistoryPosition> threeHistory{ExactHistoryPosition(pos)};
            const auto shallow = search.run(pos, threeHistory, 1, 10000, 10000, 0);
            const auto three = search.run(pos, threeHistory, 3, 10000, 10000, 0);
            tester.test("GPS history recursion proves mate within three plies",
                        shallow.status() == HistoryGpsStatus::Complete && shallow.outcome() == HistoryGpsOutcome::MateWithinDepth
                        && three.status() == HistoryGpsStatus::Complete && three.outcome() == HistoryGpsOutcome::MateWithinDepth
                        && three.mate_move() == USIEngine::to_move(pos, "3c2c") && pos.sfen() == threeSfen);
            std::vector<ExactHistoryPosition> replayed{ExactHistoryPosition(pos)};
            bool legal = true;
            for (const char* text : {"9i8i", "1a1b", "8i9i", "1b1a"})
            {
                const auto move = USIEngine::to_move(pos, text);
                if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)) { legal = false; break; }
                pos.do_move(move);
                replayed.emplace_back(pos);
            }
            const auto withHistorySfen = pos.sfen();
            const auto withHistory = search.run(pos, replayed, 3, 10000, 10000, 4);
            tester.test("GPS history recursion solves mate within three plies after a legal cycle",
                        legal && replayed.size() == 5 && withHistory.status() == HistoryGpsStatus::Complete
                        && withHistory.outcome() == HistoryGpsOutcome::MateWithinDepth
                        && withHistory.mate_move() == USIEngine::to_move(pos, "3c2c")
                        && pos.sfen() == withHistorySfen);
            HistoryGpsSearch partialCycle;
            partialCycle.set_osl_partial_study(true);
            const auto cycleStudy = partialCycle.run(pos, replayed, 3, 10000, 10000, 4);
            tester.test("GPS partial study preserves mate after a legal history cycle",
                        legal && cycleStudy.status() == HistoryGpsStatus::Complete
                        && cycleStudy.outcome() == withHistory.outcome()
                        && cycleStudy.mate_move() == withHistory.mate_move() && pos.sfen() == withHistorySfen);
            pos_init("pk7/9/G8/2LKP4/9/9/9/9/9 b Bn 1");
            const auto exactThreeSfen = pos.sfen();
            const std::vector<ExactHistoryPosition> exactThreeHistory{ExactHistoryPosition(pos)};
            const auto onePly = search.run(pos, exactThreeHistory, 1, 10000, 10000, 0);
            const auto threePly = search.run(pos, exactThreeHistory, 3, 10000, 10000, 0);
            tester.test("GPS history recursion handles a mate requiring three plies",
                        onePly.status() == HistoryGpsStatus::Complete && onePly.outcome() == HistoryGpsOutcome::NoMateWithinDepth
                        && threePly.status() == HistoryGpsStatus::Complete && threePly.outcome() == HistoryGpsOutcome::MateWithinDepth
                        && threePly.mate_move() == USIEngine::to_move(pos, "B*6c") && pos.sfen() == exactThreeSfen);
            HistoryGpsSearch partialSearch;
            partialSearch.set_osl_partial_study(true);
            HistoryGpsSearch d2Search;
            d2Search.set_osl_partial_study(true);
            d2Search.set_d2_study(true);
            const auto d2One = d2Search.run(pos, exactThreeHistory, 1, 100000, 100000, 0);
            const auto d2Three = d2Search.run(pos, exactThreeHistory, 3, 100000, 100000, 0);
            tester.test("GPS history D2 study respects the mate depth",
                        d2One.outcome() == HistoryGpsOutcome::NoMateWithinDepth
                        && d2Three.outcome() == HistoryGpsOutcome::MateWithinDepth && pos.sfen() == exactThreeSfen);
            {
                BoundedArena arena(4 * 1024 * 1024);
                ConcurrentHistoryRecordTable records(arena, 10000, 4, 256, false);
                HistoryGpsSearch proving;
                proving.set_d2_study(true);
                const auto result = proving.run(pos, exactThreeHistory, 3, 10000, 10000, 0,
                                                nullptr, 0, 4096, true, false, nullptr,
                                                nullptr, nullptr, nullptr, &records);
                HistorySearchContext inspect(10000, 4, nullptr, 0, true, false, &records);
                bool ok = result.outcome() == HistoryGpsOutcome::MateWithinDepth
                       && proving.d2_study_calls() > 0 && result.mate_move().is_ok()
                       && inspect.start(pos, exactThreeHistory, BLACK, 0, 3) == HistoryStatus::Ready;
                if (ok) {
                    const auto status = inspect.visit_child(pos, result.mate_move(), [&](HistoryStatus state) {
                        if (state != HistoryStatus::Ready) { ok = false; return; }
                        const auto escapes = generate_escape_moves(pos);
                        if (!escapes.in_check || escapes.moves.empty()) { ok = false; return; }
                        for (Move escape : escapes.moves) {
                            const Piece captured = pos.piece_on(escape.to_sq());
                            const auto childStatus = inspect.visit_child(pos, escape, [&](HistoryStatus childState) {
                                Record proof;
                                ok = ok && childState == HistoryStatus::Ready
                                   && inspect.probe(pos, 1, escape, captured, proof)
                                   && proof.proof_disproof == ProofDisproof::checkmate();
                            });
                            ok = ok && childStatus == HistoryStatus::Ready;
                        }
                    });
                    ok = ok && status == HistoryStatus::Ready;
                }
                tester.test("GPS D2 stores checkmate rather than a defense leaf for every escape",
                            ok && pos.sfen() == exactThreeSfen);
            }
            const auto partialOne = partialSearch.run(pos, exactThreeHistory, 1, 100000, 100000, 0);
            const auto partialThree = partialSearch.run(pos, exactThreeHistory, 3, 100000, 100000, 0);
            tester.test("GPS partial study respects mate depth and restores position",
                        partialOne.outcome() == HistoryGpsOutcome::NoMateWithinDepth
                        && partialThree.outcome() == HistoryGpsOutcome::MateWithinDepth && pos.sfen() == exactThreeSfen);
            HistoryGpsSearch returnStudy;
            returnStudy.set_osl_partial_study(true);
            returnStudy.set_osl_full_width_return_study(true);
            const auto returnOne = returnStudy.run(pos, exactThreeHistory, 1, 100000, 100000, 0);
            const auto returnThree = returnStudy.run(pos, exactThreeHistory, 3, 100000, 100000, 0);
            tester.test("GPS full-width return study respects mate depth and restores position",
                        returnOne.outcome() == HistoryGpsOutcome::NoMateWithinDepth
                        && returnThree.outcome() == HistoryGpsOutcome::MateWithinDepth && pos.sfen() == exactThreeSfen);
            {
                // 未確定記録を共有表に残して中断し、同じ条件で再開して詰みまで確定する。
                BoundedArena arena(4 * 1024 * 1024);
                ConcurrentHistoryRecordTable records(arena, 10000, 4, 256, false);
                HistoryGpsSearch first, resumed;
                first.set_osl_partial_study(true);
                first.set_osl_full_width_return_study(true);
                resumed.set_osl_partial_study(true);
                resumed.set_osl_full_width_return_study(true);
                const auto interrupted = first.run(pos, exactThreeHistory, 3, 2, 10000, 0,
                                                   nullptr, 0, 4096, false, false, nullptr,
                                                   nullptr, nullptr, nullptr, &records);
                const auto continued = resumed.run(pos, exactThreeHistory, 3, 10000, 10000, 0,
                                                   nullptr, 0, 4096, true, false, nullptr,
                                                   nullptr, nullptr, nullptr, &records);
                tester.test("GPS partial study resolves mate after shared-table node limit",
                            interrupted.status() == HistoryGpsStatus::NodeLimit
                            && interrupted.outcome() == HistoryGpsOutcome::Unresolved
                            && continued.status() == HistoryGpsStatus::Complete
                            && continued.outcome() == HistoryGpsOutcome::MateWithinDepth
                            && continued.mate_move() == returnThree.mate_move()
                            && !continued.mate_line().empty() && pos.sfen() == exactThreeSfen);
            }
            pos_init("9/3k4g/1G7/9/9/r8/9/9/4K4 b - 1");
            const auto d2NoMateSfen = pos.sfen();
            const std::vector<ExactHistoryPosition> d2NoMateHistory{ExactHistoryPosition(pos)};
            const auto d2NoMate = d2Search.run(pos, d2NoMateHistory, 5, 100000, 100000, 0);
            tester.test("GPS history D2 study keeps a refuted root unproven",
                        d2Search.d2_study_calls() > 0 && d2NoMate.outcome() == HistoryGpsOutcome::NoMateWithinDepth
                        && !d2NoMate.mate_move().is_ok() && pos.sfen() == d2NoMateSfen);
            tester.test("GPS history D2 study detects a no-check escape",
                        d2Search.d2_study_no_checks() > 0 && d2NoMate.outcome() == HistoryGpsOutcome::NoMateWithinDepth
                        && pos.sfen() == d2NoMateSfen);
            HistoryGpsSearch deferNoChecks;
            deferNoChecks.set_d2_study(true);
            deferNoChecks.set_d2_defer_no_checks_study(true);
            const auto deferredNoMate = deferNoChecks.run(pos, d2NoMateHistory, 5, 100000, 100000, 0);
            tester.test("GPS D2 comparison can defer no-check refutation",
                        deferNoChecks.d2_study_calls() > 0 && deferNoChecks.d2_study_no_checks() == 0
                        && deferredNoMate.outcome() == HistoryGpsOutcome::NoMateWithinDepth
                        && pos.sfen() == d2NoMateSfen);
            {
                auto target = std::make_unique<Position>();
                const bool ready = !target->set("l2s5/1sp1l+R3/3p5/1kN1p4/Ll1+r5/9/1pP6/9/9 b P2b4g2s3n12p 2").has_value();
                tester.test("GPS D2 comparison position has no legal checks",
                            ready && generate_check_moves(*target).moves.empty()
                            && osl_attack_estimate(*target) == ProofDisproof(3, 1));
            }
            {
                // 中断前の部分幅の閾値到達と、再開後の再訪を経て詰みまで到達する例を調べる。
                const char* positions[] = {
                    "lnS2R1nl/1p1+S5/1kp1ppp1b/p2p4p/7p1/2rGKP2P/PPNP5/3S+b4/L1G5L b GSgn4p 75",
                    "l6r1/2sg2+Np1/2n1s1+P2/p1pk4p/1p3P1P1/P1PSgp2P/1PNP2g2/2K1N4/L3+r2bL w G3Pbslp 112",
                    "9/3+N1b1k1/2np1p2g/3sLPnpp/prp1p1p2/2PB4l/1pSPP2S1/rPKSg+l3/1NG6 w Pgl3p 126",
                    "lnR4nl/b1+N2s3/pks1pp1g1/2P3p1p/1p7/2KS1PPpP/PPNP5/2+r6/3+l4L w BG2P2gs2p 124",
                    "lnkg3nl/1rs6/2ppS+Bp2/p1+b2p2P/1p1N5/2P3Pp1/1P1PPPN2/P2S1KS+l1/2G2G2L b GPr2p 55",
                };
                bool ok = true, exercised = false;
                for (const char* sfen : positions) {
                    pos_init(sfen);
                    const auto original = pos.sfen();
                    const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(pos)};
                    BoundedArena arena(16 * 1024 * 1024);
                    ConcurrentHistoryRecordTable records(arena, 30000, 8, 256, false);
                    HistoryGpsSearch first, resumed, fresh;
                    for (auto* searcher : {&first, &resumed, &fresh}) {
                        searcher->set_osl_partial_study(true);
                        searcher->set_osl_full_width_return_study(true);
                    }
                    const auto interrupted = first.run(pos, history, 7, 500, 30000, 0, nullptr, 0, 4096,
                                                       false, false, nullptr, nullptr, nullptr, nullptr, &records);
                    const auto continued = resumed.run(pos, history, 7, 100000, 30000, 0, nullptr, 0, 4096,
                                                       true, false, nullptr, nullptr, nullptr, nullptr, &records);
                    const auto baseline = fresh.run(pos, history, 7, 100000, 30000, 0);
                    if (std::string(sfen).find("l6r1/") == 0) {
                        HistoryGpsSearch grouped, exhausted, reclaimed;
                        for (auto* searcher : {&grouped, &exhausted, &reclaimed}) {
                            searcher->set_osl_partial_study(true);
                            searcher->set_osl_full_width_return_study(true);
                            searcher->set_d2_study(true);
                            searcher->set_twofold_search(true);
                        }
                        grouped.set_dag_presence_study(65536);
                        exhausted.set_dag_presence_study(1);
                        reclaimed.set_dag_presence_study(2048);
                        const auto withGroups = grouped.run(pos, history, 30, 100000, 30000, 0,
                                                            nullptr, 0, 4096, true, true);
                        const auto withoutSpace = exhausted.run(pos, history, 30, 100000, 30000, 0,
                                                                 nullptr, 0, 4096, true, true);
                        const auto withGc = reclaimed.run(pos, history, 30, 100000, 30000, 0,
                                                           nullptr, 0, 4096, true, true);
                        const auto validLine = [&](const std::vector<Move>& line) {
                            bool valid = !line.empty() && line.size() <= 30;
                            std::vector<Move> played;
                            for (Move move : line) {
                                if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                                    || (pos.side_to_move() == history.front().turn && !pos.gives_check(move))) {
                                    valid = false; break;
                                }
                                pos.do_move(move);
                                played.push_back(move);
                            }
                            if (valid) {
                                const auto escapes = generate_escape_moves(pos);
                                valid = escapes.in_check && escapes.moves.empty();
                            }
                            while (!played.empty()) { pos.undo_move(played.back()); played.pop_back(); }
                            return valid && pos.sfen() == original;
                        };
                        const bool groupedOk = withGroups.outcome() == HistoryGpsOutcome::MateWithinDepth
                                            && validLine(withGroups.mate_line()) && grouped.dag_presence_groups() > 0
                                            && grouped.dag_presence_failures() == 0 && grouped.dag_presence_used_bytes() > 0
                                            && grouped.dag_presence_used_bytes() <= 65536;
                        grouped.set_twofold_search(false);
                        const auto fourfold = grouped.run(pos, history, 30, 100000, 30000, 0,
                                                          nullptr, 0, 4096, true, true);
                        BoundedArena resumeArena(16 * 1024 * 1024);
                        ConcurrentHistoryRecordTable resumeRecords(resumeArena, 30000, 31, 256, false);
                        std::atomic<std::uint64_t> resumeNodes{0};
                        HistoryGpsSearch interruptedSearch, resumedSearch;
                        for (auto* searcher : {&interruptedSearch, &resumedSearch}) {
                            searcher->set_osl_partial_study(true);
                            searcher->set_osl_full_width_return_study(true);
                            searcher->set_d2_study(true);
                            searcher->set_twofold_search(true);
                            searcher->set_dag_presence_study(65536);
                        }
                        const auto stopped = interruptedSearch.run(pos, history, 30, 20, 30000, 0,
                                                                   nullptr, 0, 4096, false, true, nullptr,
                                                                   nullptr, nullptr, nullptr, &resumeRecords, &resumeNodes);
                        const auto continuedStudy = resumedSearch.run(pos, history, 30, 100000, 30000, 0,
                                                                      nullptr, 0, 4096, true, true, nullptr,
                                                                      nullptr, nullptr, nullptr, &resumeRecords, &resumeNodes);
                        tester.test("GPS bounded DAG presence groups visited children and tolerates exhaustion",
                                    groupedOk && fourfold.outcome() == HistoryGpsOutcome::MateWithinDepth
                                    && validLine(fourfold.mate_line())
                                    && withoutSpace.outcome() == HistoryGpsOutcome::MateWithinDepth
                                    && validLine(withoutSpace.mate_line())
                                    && exhausted.dag_presence_failures() > 0 && exhausted.dag_presence_groups() == 0
                                    && pos.sfen() == original);
                        tester.test("GPS bounded DAG presence resumes shared search to mate",
                                    stopped.status() == HistoryGpsStatus::NodeLimit
                                    && stopped.outcome() == HistoryGpsOutcome::Unresolved
                                    && continuedStudy.outcome() == HistoryGpsOutcome::MateWithinDepth
                                    && validLine(continuedStudy.mate_line()) && resumeNodes.load() <= 100000);
                        tester.test("GPS DAG presence GC preserves mate result",
                                    withGc.outcome() == HistoryGpsOutcome::MateWithinDepth && validLine(withGc.mate_line())
                                    && reclaimed.dag_presence_collections() > 0 && reclaimed.dag_presence_collected() > 0
                                    && reclaimed.dag_presence_refreshes() > 0
                                    && reclaimed.dag_presence_used_bytes() <= 2048 && pos.sfen() == original);
#if !defined(__EMSCRIPTEN__)
                        {
                            constexpr unsigned workers = 4;
                            constexpr std::uint64_t nodeLimit = 100000;
                            BoundedArena parallelArena(16 * 1024 * 1024);
                            ConcurrentHistoryRecordTable parallelRecords(parallelArena, 30000, 8, 256, false);
                            std::array<std::unique_ptr<Position>, workers> roots;
                            bool ready = parallelRecords.configure_workers(workers) && parallelRecords.activate_parallel();
                            for (auto& root : roots) {
                                root = std::make_unique<Position>();
                                ready = root->copy_mate_history_from(pos, 0, 7) && ready;
                            }
                            std::atomic<std::uint64_t> nodes{0};
                            std::atomic<unsigned> waiting{0};
                            std::atomic<bool> start{false};
                            std::array<HistoryGpsResult, workers> results;
                            std::vector<std::thread> threads;
                            if (ready) for (unsigned i = 0; i < workers; ++i) threads.emplace_back([&, i] {
                                HistoryGpsSearch worker;
                                worker.set_osl_partial_study(true);
                                worker.set_osl_full_width_return_study(true);
                                worker.set_d2_study(true);
                                worker.set_twofold_search(true);
                                worker.set_dag_presence_study(2048);
                                worker.set_cross_history_frontier_study(true);
                                worker.set_dominance_frontier_study(true);
                                worker.set_cross_history_refresh_study(true);
                                worker.set_grandparent_delay_study(true);
                                worker.set_verified_short_mate_study(true);
                                waiting.fetch_add(1, std::memory_order_release);
                                while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
                                results[i] = worker.run(*roots[i], history, 7, nodeLimit, 30000, 0,
                                                        nullptr, 0, 4096, false, true, nullptr,
                                                        nullptr, nullptr, nullptr, &parallelRecords, &nodes, nullptr, i);
                            });
                            if (ready) {
                                while (waiting.load(std::memory_order_acquire) != workers) std::this_thread::yield();
                                start.store(true, std::memory_order_release);
                            }
                            for (auto& thread : threads) thread.join();
                            int winner = -1;
                            for (unsigned i = 0; i < workers; ++i) {
                                ready = ready && roots[i]->sfen() == original
                                     && results[i].outcome() != HistoryGpsOutcome::NoMateWithinDepth;
                                if (winner < 0 && results[i].outcome() == HistoryGpsOutcome::MateWithinDepth)
                                    winner = static_cast<int>(i);
                            }
                            if (winner >= 0) {
                                HistoryGpsSearch restorer;
                                restorer.set_twofold_search(true);
                                restorer.restore_shared_line(pos, history, 7, nodeLimit, 30000, 0, nullptr,
                                                             parallelRecords, nodes, results[winner]);
                            }
                            // cshogiの独立全幅探索で、７手以内に詰む初手はこの３手。
                            const auto isVerifiedFirst = [&](Move move) {
                                return move == USIEngine::to_move(pos, "B*6i")
                                    || move == USIEngine::to_move(pos, "B*8i")
                                    || move == USIEngine::to_move(pos, "5f6g");
                            };
                            tester.test("GPS parallel dominance frontier study resolves and reconstructs mate",
                                        ready && winner >= 0 && nodes.load() <= nodeLimit
                                        && results[winner].outcome() == HistoryGpsOutcome::MateWithinDepth
                                        && isVerifiedFirst(results[winner].mate_move())
                                        && results[winner].mate_line().size() <= 7
                                        && validLine(results[winner].mate_line()) && pos.sfen() == original);
                        }
#endif // !defined(__EMSCRIPTEN__)
                    }
                    std::vector<Move> played;
                    bool lineOk = !continued.mate_line().empty() && continued.mate_line().size() <= 7;
                    for (Move move : continued.mate_line()) {
                        if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)) {
                            lineOk = false;
                            break;
                        }
                        if (pos.side_to_move() == history.front().turn && !pos.gives_check(move)) {
                            lineOk = false;
                            break;
                        }
                        pos.do_move(move);
                        played.push_back(move);
                    }
                    if (lineOk) {
                        const auto escapes = generate_escape_moves(pos);
                        lineOk = escapes.in_check && escapes.moves.empty();
                    }
                    while (!played.empty()) { pos.undo_move(played.back()); played.pop_back(); }
                    const bool entered = first.partial_study_thresholds() > 0 && resumed.partial_study_revisits() > 0;
                    exercised = exercised || (entered && interrupted.status() == HistoryGpsStatus::NodeLimit
                                              && continued.outcome() == HistoryGpsOutcome::MateWithinDepth);
                    ok = ok && continued.outcome() == HistoryGpsOutcome::MateWithinDepth
                         && baseline.outcome() == continued.outcome() && lineOk
                         && pos.sfen() == original;
                }
                tester.test("GPS partial threshold revisit can resume to mate", ok && exercised);
            }
            // 問題集の５手詰めとして収録された局面だが、３手以内に詰む。
            // 最終手は離れた駒を動かす開き王手で、旧mate_1plyの検出対象外だった。
            pos_init("2p2+PSnl/6+Rs1/p3p2pk/1+B1N1p2p/9/6p2/PP1+pPP1SP/L3+l2RK/3b2GNL b 3GSN4p 145");
            const auto discoveredMateSfen = pos.sfen();
            const std::vector<ExactHistoryPosition> discoveredMateHistory{ExactHistoryPosition(pos)};
            const auto discoveredMate = d2Search.run(pos, discoveredMateHistory, 3, 100000, 100000, 0);
            bool discoveredOk = discoveredMate.outcome() == HistoryGpsOutcome::MateWithinDepth
                             && pos.sfen() == discoveredMateSfen;
            for (const char* token : {"3a2b", "1c2d"}) {
                const Move move = USIEngine::to_move(pos, token);
                if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)) {
                    discoveredOk = false;
                    break;
                }
                pos.do_move(move);
            }
            const Move discovered = USIEngine::to_move(pos, "2g1f");
            const auto checks = generate_check_moves(pos);
            discoveredOk = discoveredOk && discovered.is_ok() && pos.pseudo_legal(discovered, true)
                        && pos.legal(discovered) && pos.gives_check(discovered)
                        && std::find(checks.moves.begin(), checks.moves.end(), discovered) != checks.moves.end();
            if (discoveredOk) {
                pos.do_move(discovered);
                const auto escapes = generate_escape_moves(pos);
                discoveredOk = escapes.in_check && escapes.moves.empty();
                pos.undo_move(discovered);
            }
            tester.test("GPS D2 study finds a mate involving a distant discovered check", discoveredOk);
            pos_init("l2sk4/2p1l4/sl1p5/4p+R3/L1+B3+r2/9/1pP6/9/9 b B3NP4g2s1n12p 1");
            const auto partialSfen = pos.sfen();
            const std::vector<ExactHistoryPosition> partialHistory{ExactHistoryPosition(pos)};
            const auto limitedStudy = partialSearch.run(pos, partialHistory, 15, 2000, 10000, 0);
            tester.test("GPS partial study visits partial defenses and respects interruption",
                        partialSearch.partial_study_nodes() > 0 && partialSearch.partial_study_widenings() > 0
                        && partialSearch.partial_study_thresholds() > 0 && partialSearch.partial_study_revisits() > 0
                        && limitedStudy.nodes() <= 2000
                        && limitedStudy.status() == HistoryGpsStatus::NodeLimit
                        && limitedStudy.outcome() == HistoryGpsOutcome::Unresolved && pos.sfen() == partialSfen);
            HistoryGpsSearch delayedOsl;
            delayedOsl.set_osl_partial_study(true);
            delayedOsl.set_d2_study(true);
            delayedOsl.set_osl_activation_nodes(512);
            const auto beforeActivation = delayedOsl.run(pos, partialHistory, 15, 512, 10000, 0);
            const bool stayedInactive = delayedOsl.partial_study_nodes() == 0 && delayedOsl.d2_study_calls() == 0;
            const auto afterActivation = delayedOsl.run(pos, partialHistory, 15, 2000, 10000, 0);
            tester.test("GPS activates partial and D2 search only after the node threshold",
                        stayedInactive && beforeActivation.status() == HistoryGpsStatus::NodeLimit
                        && beforeActivation.nodes() <= 512 && afterActivation.nodes() <= 2000
                        && delayedOsl.partial_study_nodes() > 0 && delayedOsl.d2_study_calls() > 0
                        && pos.sfen() == partialSfen);
            const auto limitedReturn = returnStudy.run(pos, partialHistory, 15, 2000, 10000, 0);
            tester.test("GPS partial study can return to parent after widening",
                        returnStudy.partial_study_nodes() > 0 && returnStudy.partial_study_widenings() > 0
                        && limitedReturn.status() == HistoryGpsStatus::NodeLimit && limitedReturn.nodes() <= 2000
                        && limitedReturn.outcome() == HistoryGpsOutcome::Unresolved && pos.sfen() == partialSfen);
            const auto limitedD2 = d2Search.run(pos, partialHistory, 15, 2000, 10000, 0);
            tester.test("GPS history D2 study estimates unresolved child positions",
                        d2Search.d2_study_calls() > 0 && d2Search.d2_study_estimates() > 0
                        && limitedD2.status() == HistoryGpsStatus::NodeLimit && limitedD2.nodes() <= 2000
                        && limitedD2.outcome() == HistoryGpsOutcome::Unresolved && pos.sfen() == partialSfen);
            {
                HistoryGpsSearch masks;
                masks.set_osl_partial_study(true);
                masks.set_osl_full_width_return_study(true);
                masks.set_d2_study(true);
                masks.set_dag_presence_study(1024 * 1024);
                const auto limited = masks.run(pos, partialHistory, 15, 2000, 10000, 0);
                tester.test("GPS DAG study restores bounded masks during search",
                            limited.status() == HistoryGpsStatus::NodeLimit
                            && limited.outcome() == HistoryGpsOutcome::Unresolved && limited.nodes() <= 2000
                            && masks.dag_mask_hits() > 0 && masks.dag_presence_groups() > 0
                            && masks.dag_presence_used_bytes() <= 1024 * 1024 && pos.sfen() == partialSfen);
            }
            {
                HistoryGpsSearch cross;
                cross.set_osl_partial_study(true);
                cross.set_osl_full_width_return_study(true);
                cross.set_d2_study(true);
                cross.set_twofold_search(true);
                cross.set_dag_presence_study(1024 * 1024);
                cross.set_cross_history_frontier_study(true);
                const auto limited = cross.run(pos, partialHistory, 15, 2000, 10000, 0,
                                               nullptr, 0, 4096, false, true);
                tester.test("GPS cross-history frontier study respects limits",
                            limited.status() == HistoryGpsStatus::NodeLimit
                            && limited.outcome() == HistoryGpsOutcome::Unresolved && limited.nodes() <= 2000
                            && cross.cross_history_frontier_hits() > 0
                            && cross.dag_presence_used_bytes() <= 1024 * 1024 && pos.sfen() == partialSfen);
            }
            {
                HistoryGpsSearch grouped;
                grouped.set_osl_partial_study(true);
                grouped.set_osl_full_width_return_study(true);
                grouped.set_d2_study(true);
                grouped.set_twofold_search(true);
                grouped.set_dag_presence_study(1024 * 1024);
                grouped.set_cross_history_frontier_study(true);
                grouped.set_long_check_study(true);
                const auto limited = grouped.run(pos, partialHistory, 15, 2000, 10000, 0,
                                                 nullptr, 0, 4096, false, true);
                tester.test("GPS long-check study groups visited checks within bounded search",
                            limited.status() == HistoryGpsStatus::NodeLimit
                            && limited.outcome() == HistoryGpsOutcome::Unresolved
                            && grouped.long_check_study_groups() > 0
                            && grouped.dag_presence_used_bytes() <= 1024 * 1024 && pos.sfen() == partialSfen);
            }
            {
                HistoryGpsSearch dominance;
                dominance.set_osl_partial_study(true);
                dominance.set_osl_full_width_return_study(true);
                dominance.set_d2_study(true);
                dominance.set_d2_defer_no_checks_study(true);
                dominance.set_grandparent_delay_study(true);
                dominance.set_twofold_search(true);
                dominance.set_dag_presence_study(1024 * 1024);
                dominance.set_cross_history_frontier_study(true);
                dominance.set_dominance_frontier_study(true);
                dominance.set_cross_history_refresh_study(true);
                dominance.set_long_check_study(true);
                const auto limited = dominance.run(pos, partialHistory, 15, 2000, 10000, 0,
                                                   nullptr, 0, 4096, false, true);
                tester.test("GPS dominance study uses bounded hints and respects interruption",
                            limited.status() == HistoryGpsStatus::NodeLimit
                            && limited.outcome() == HistoryGpsOutcome::Unresolved
                            && limited.nodes() <= 2000 && dominance.dominance_frontier_hits() > 0
                            && dominance.cross_history_refresh_hits() > 0
                            && dominance.grandparent_delay_nodes() > 0
                            && dominance.dag_presence_used_bytes() <= 1024 * 1024 && pos.sfen() == partialSfen);
            }
            {
                HistoryGpsSearch verified;
                verified.set_osl_partial_study(true);
                verified.set_osl_full_width_return_study(true);
                verified.set_d2_study(true);
                verified.set_d2_defer_no_checks_study(true);
                verified.set_grandparent_delay_study(true);
                verified.set_twofold_search(true);
                verified.set_dag_presence_study(8 * 1024 * 1024);
                verified.set_cross_history_frontier_study(true);
                verified.set_dominance_frontier_study(true);
                verified.set_cross_history_refresh_study(true);
                verified.set_long_check_study(true);
                verified.set_verified_short_mate_study(true);
                const auto limited = verified.run(pos, partialHistory, 30, 20000, 50000, 0,
                                                  nullptr, 0, 4096, false, true);
                tester.test("GPS verified short mate hints preserve bounded search",
                            limited.status() == HistoryGpsStatus::NodeLimit
                            && limited.outcome() == HistoryGpsOutcome::Unresolved && limited.nodes() <= 20000
                            && verified.verified_short_mate_attempts() > 0 && verified.verified_short_mate_hits() > 0
                            && verified.dag_presence_used_bytes() <= 8 * 1024 * 1024 && pos.sfen() == partialSfen);
            }
            for (std::size_t capacity : {std::size_t(1), std::size_t(2048)}) {
                HistoryGpsSearch limitedHints;
                limitedHints.set_osl_partial_study(true);
                limitedHints.set_osl_full_width_return_study(true);
                limitedHints.set_d2_study(true);
                limitedHints.set_d2_defer_no_checks_study(true);
                limitedHints.set_grandparent_delay_study(true);
                limitedHints.set_twofold_search(true);
                limitedHints.set_dag_presence_study(capacity);
                limitedHints.set_cross_history_frontier_study(true);
                limitedHints.set_dominance_frontier_study(true);
                limitedHints.set_cross_history_refresh_study(true);
                limitedHints.set_long_check_study(true);
                limitedHints.set_verified_short_mate_study(true);
                const auto result = limitedHints.run(pos, partialHistory, 30, 20000, 50000, 0,
                                                     nullptr, 0, 4096, false, true);
                tester.test(std::string("GPS mate hints tolerate research capacity ") + std::to_string(capacity),
                            result.status() == HistoryGpsStatus::NodeLimit
                            && result.outcome() == HistoryGpsOutcome::Unresolved && result.nodes() <= 20000
                            && limitedHints.dag_presence_used_bytes() <= capacity
                            && (capacity == 1 ? limitedHints.dag_presence_failures() > 0
                                              : limitedHints.dag_presence_collected() > 0)
                            && pos.sfen() == partialSfen);
            }
            {
                BoundedArena arena(16 * 1024 * 1024);
                ConcurrentHistoryRecordTable records(arena, 10000, 16, 256, false);
                std::atomic<std::uint64_t> nodes{0};
                HistoryGpsSearch firstStudy, resumedStudy;
                firstStudy.set_osl_partial_study(true);
                resumedStudy.set_osl_partial_study(true);
                const auto first = firstStudy.run(pos, partialHistory, 15, 1000, 10000, 0,
                                                  nullptr, 0, 4096, false, false, nullptr, nullptr, nullptr,
                                                  nullptr, &records, &nodes);
                const auto firstNodes = nodes.load();
                const auto resumed = resumedStudy.run(pos, partialHistory, 15, 3000, 10000, 0,
                                                      nullptr, 0, 4096, false, false, nullptr, nullptr, nullptr,
                                                      nullptr, &records, &nodes);
                tester.test("GPS partial study resumes shared records after node limit",
                            first.status() == HistoryGpsStatus::NodeLimit && firstNodes > 0 && firstNodes <= 1000
                            && resumed.status() == HistoryGpsStatus::NodeLimit && nodes.load() > firstNodes
                            && nodes.load() <= 3000 && first.outcome() == HistoryGpsOutcome::Unresolved
                            && resumed.outcome() == HistoryGpsOutcome::Unresolved
                            && firstStudy.partial_study_nodes() + resumedStudy.partial_study_nodes() > 0
                            && firstStudy.partial_study_thresholds() + resumedStudy.partial_study_thresholds() > 0
                            && resumedStudy.partial_study_revisits() > 0
                            && pos.sfen() == partialSfen);
            }
            {
                BoundedArena arena(16 * 1024 * 1024);
                ConcurrentHistoryRecordTable records(arena, 10000, 16, 256, false);
                std::atomic<std::uint64_t> nodes{0};
                HistoryGpsSearch firstStudy, resumedStudy;
                firstStudy.set_osl_partial_study(true);
                resumedStudy.set_osl_partial_study(true);
                firstStudy.set_osl_full_width_return_study(true);
                resumedStudy.set_osl_full_width_return_study(true);
                const auto first = firstStudy.run(pos, partialHistory, 15, 1000, 10000, 0,
                                                  nullptr, 0, 4096, false, false, nullptr, nullptr, nullptr,
                                                  nullptr, &records, &nodes);
                const auto firstNodes = nodes.load();
                const auto resumed = resumedStudy.run(pos, partialHistory, 15, 3000, 10000, 0,
                                                      nullptr, 0, 4096, false, false, nullptr, nullptr, nullptr,
                                                      nullptr, &records, &nodes);
                tester.test("GPS full-width return study resumes shared records after node limit",
                            first.status() == HistoryGpsStatus::NodeLimit && firstNodes > 0 && firstNodes <= 1000
                            && resumed.status() == HistoryGpsStatus::NodeLimit && nodes.load() > firstNodes
                            && nodes.load() <= 3000 && first.outcome() == HistoryGpsOutcome::Unresolved
                            && resumed.outcome() == HistoryGpsOutcome::Unresolved
                            && firstStudy.partial_study_widenings() + resumedStudy.partial_study_widenings() > 0
                            && resumedStudy.partial_study_revisits() > 0 && pos.sfen() == partialSfen);
            }
#if !defined(__EMSCRIPTEN__)
            for (bool twofold : {true, false}) for (unsigned workerCount : {1u, 4u}) {
                // 実探索中に候補を生成・再検証する。候補を直接注入する試験とは別経路。
                constexpr unsigned maxWorkers = 4;
                constexpr std::uint64_t limit = 80000;
                BoundedArena arena(64 * 1024 * 1024);
                ConcurrentHistoryRecordTable records(arena, 100000, 31, 4096, false);
                std::array<std::unique_ptr<Position>, maxWorkers> roots;
                bool ready = records.configure_workers(workerCount) && records.activate_parallel();
                for (auto& root : roots) {
                    root = std::make_unique<Position>();
                    ready = root->copy_mate_history_from(pos, 0, 30) && ready;
                }
                std::atomic<std::uint64_t> nodes{0}, attempts{0}, hits{0};
                std::atomic<unsigned> waiting{0};
                std::atomic<bool> start{false};
                std::array<HistoryGpsResult, maxWorkers> results;
                std::vector<std::thread> threads;
                if (ready) for (unsigned i = 0; i < workerCount; ++i) threads.emplace_back([&, i] {
                    HistoryGpsSearch worker;
                    worker.set_osl_partial_study(true);
                    worker.set_osl_full_width_return_study(true);
                    worker.set_d2_study(true);
                    worker.set_d2_defer_no_checks_study(true);
                    worker.set_grandparent_delay_study(true);
                    worker.set_twofold_search(twofold);
                    worker.set_dag_presence_study(8 * 1024 * 1024);
                    worker.set_cross_history_frontier_study(true);
                    worker.set_dominance_frontier_study(true);
                    worker.set_cross_history_refresh_study(true);
                    worker.set_long_check_study(true);
                    worker.set_verified_short_mate_study(true);
                    waiting.fetch_add(1, std::memory_order_release);
                    while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
                    results[i] = worker.run(*roots[i], partialHistory, 30, limit, 100000, 0,
                                            nullptr, 0, 4096, false, true, nullptr, nullptr, nullptr,
                                            nullptr, &records, &nodes, nullptr, i);
                    attempts.fetch_add(worker.verified_short_mate_attempts(), std::memory_order_relaxed);
                    hits.fetch_add(worker.verified_short_mate_hits(), std::memory_order_relaxed);
                });
                if (ready) {
                    while (waiting.load(std::memory_order_acquire) != workerCount) std::this_thread::yield();
                    start.store(true, std::memory_order_release);
                }
                for (auto& thread : threads) thread.join();
                bool ok = ready && nodes.load() <= limit && attempts.load() > 0 && hits.load() > 0
                       && hits.load() <= attempts.load() && pos.sfen() == partialSfen;
                for (unsigned i = 0; i < workerCount; ++i)
                    ok = ok && roots[i]->sfen() == partialSfen
                         && results[i].outcome() == HistoryGpsOutcome::Unresolved;
                tester.test(std::string("GPS search rechecks mate hints with ")
                                + (twofold ? "twofold" : "fourfold") + " repetition and "
                                + std::to_string(workerCount) + " workers", ok);
            }
            {
                constexpr unsigned workers = 4;
                constexpr std::uint64_t limit = 3000;
                BoundedArena arena(16 * 1024 * 1024);
                ConcurrentHistoryRecordTable records(arena, 10000, 16, 256, false);
                std::array<std::unique_ptr<Position>, workers> roots;
                bool ready = records.configure_workers(workers) && records.activate_parallel();
                for (auto& root : roots) {
                    root = std::make_unique<Position>();
                    ready = root->copy_mate_history_from(pos, 0, 15) && ready;
                }
                std::atomic<std::uint64_t> nodes{0}, partialNodes{0};
                std::array<HistoryGpsResult, workers> results;
                std::vector<std::thread> threads;
                if (ready) for (unsigned i = 0; i < workers; ++i) threads.emplace_back([&, i] {
                    HistoryGpsSearch worker;
                    worker.set_osl_partial_study(true);
                    results[i] = worker.run(*roots[i], partialHistory, 15, limit, 10000, 0,
                                            nullptr, 0, 4096, false, false, nullptr, nullptr, nullptr,
                                            nullptr, &records, &nodes, nullptr, i);
                    partialNodes.fetch_add(worker.partial_study_nodes(), std::memory_order_relaxed);
                });
                for (auto& thread : threads) thread.join();
                bool ok = ready && nodes.load() <= limit && partialNodes.load() > 0 && pos.sfen() == partialSfen;
                for (unsigned i = 0; i < workers; ++i)
                    ok = ok && roots[i]->sfen() == partialSfen
                         && results[i].outcome() != HistoryGpsOutcome::NoMateWithinDepth;
                tester.test("GPS parallel partial study shares node budget and restores positions", ok);
            }
            {
                constexpr unsigned workers = 4;
                constexpr std::uint64_t limit = 3000;
                BoundedArena arena(16 * 1024 * 1024);
                ConcurrentHistoryRecordTable records(arena, 10000, 16, 256, false);
                std::array<std::unique_ptr<Position>, workers> roots;
                bool ready = records.configure_workers(workers) && records.activate_parallel();
                for (auto& root : roots) {
                    root = std::make_unique<Position>();
                    ready = root->copy_mate_history_from(pos, 0, 15) && ready;
                }
                std::atomic<std::uint64_t> nodes{0};
                std::atomic<unsigned> bounded{0};
                std::atomic<std::size_t> collected{0};
                std::array<HistoryGpsResult, workers> results;
                std::vector<std::thread> threads;
                if (ready) for (unsigned i = 0; i < workers; ++i) threads.emplace_back([&, i] {
                    HistoryGpsSearch worker;
                    worker.set_osl_partial_study(true);
                    worker.set_dag_presence_study(2048);
                    results[i] = worker.run(*roots[i], partialHistory, 15, limit, 10000, 0,
                                            nullptr, 0, 4096, false, false, nullptr, nullptr, nullptr,
                                            nullptr, &records, &nodes, nullptr, i);
                    if (worker.dag_presence_used_bytes() > 0 && worker.dag_presence_used_bytes() <= 2048)
                        bounded.fetch_add(1, std::memory_order_relaxed);
                    collected.fetch_add(worker.dag_presence_collected(), std::memory_order_relaxed);
                });
                for (auto& thread : threads) thread.join();
                bool ok = ready && nodes.load() <= limit && bounded.load() == workers && collected.load() > 0
                       && pos.sfen() == partialSfen;
                for (unsigned i = 0; i < workers; ++i)
                    ok = ok && roots[i]->sfen() == partialSfen
                         && results[i].outcome() != HistoryGpsOutcome::NoMateWithinDepth;
                tester.test("GPS parallel DAG presence collects bounded worker tables", ok);
            }
            {
                constexpr unsigned workers = 4;
                constexpr std::uint64_t limit = 12000;
                BoundedArena arena(16 * 1024 * 1024);
                ConcurrentHistoryRecordTable records(arena, 20000, 16, 256, false);
                std::array<std::unique_ptr<Position>, workers> roots;
                bool ready = records.configure_workers(workers) && records.activate_parallel();
                for (auto& root : roots) {
                    root = std::make_unique<Position>();
                    ready = root->copy_mate_history_from(pos, 0, 15) && ready;
                }
                std::atomic<std::uint64_t> nodes{0}, widenings{0};
                std::array<HistoryGpsResult, workers> results;
                std::vector<std::thread> threads;
                if (ready) for (unsigned i = 0; i < workers; ++i) threads.emplace_back([&, i] {
                    HistoryGpsSearch worker;
                    worker.set_osl_partial_study(true);
                    worker.set_osl_full_width_return_study(true);
                    results[i] = worker.run(*roots[i], partialHistory, 15, limit, 20000, 0,
                                            nullptr, 0, 4096, false, false, nullptr, nullptr, nullptr,
                                            nullptr, &records, &nodes, nullptr, i);
                    widenings.fetch_add(worker.partial_study_widenings(), std::memory_order_relaxed);
                });
                for (auto& thread : threads) thread.join();
                bool ok = ready && nodes.load() <= limit && widenings.load() > 0 && pos.sfen() == partialSfen;
                for (unsigned i = 0; i < workers; ++i)
                    ok = ok && roots[i]->sfen() == partialSfen
                         && results[i].outcome() == HistoryGpsOutcome::Unresolved;
                tester.test("GPS parallel full-width return study shares node budget and restores positions", ok);
            }
            {
                std::atomic<bool> stop{false}, done{false};
                std::atomic<std::uint64_t> progress{0};
                std::thread interrupter([&] {
                    while (progress.load(std::memory_order_relaxed) < 2000
                           && !done.load(std::memory_order_acquire)) std::this_thread::yield();
                    stop.store(true, std::memory_order_relaxed);
                });
                const auto stopped = partialSearch.run(pos, partialHistory, 15, 1000000, 100000, 0,
                                                       &stop, 0, 4096, false, false, &progress);
                done.store(true, std::memory_order_release);
                interrupter.join();
                tester.test("GPS partial study stops during search and restores position",
                            progress.load() >= 2000 && stopped.status() == HistoryGpsStatus::Stopped
                            && stopped.nodes() >= 2000 && partialSearch.partial_study_nodes() > 0
                            && stopped.outcome() == HistoryGpsOutcome::Unresolved && pos.sfen() == partialSfen);
            }
            {
                BoundedArena arena(16 * 1024 * 1024);
                ConcurrentHistoryRecordTable records(arena, 20000, 16, 256, false);
                std::atomic<bool> stop{false}, done{false};
                std::atomic<std::uint64_t> nodes{0};
                HistoryGpsSearch stoppedStudy, resumedStudy;
                stoppedStudy.set_osl_partial_study(true);
                resumedStudy.set_osl_partial_study(true);
                stoppedStudy.set_osl_full_width_return_study(true);
                resumedStudy.set_osl_full_width_return_study(true);
                std::thread interrupter([&] {
                    while (nodes.load(std::memory_order_relaxed) < 2000
                           && !done.load(std::memory_order_acquire)) std::this_thread::yield();
                    stop.store(true, std::memory_order_relaxed);
                });
                const auto stopped = stoppedStudy.run(pos, partialHistory, 15, 100000, 20000, 0,
                                                      &stop, 0, 4096, false, false, nullptr, nullptr, nullptr,
                                                      nullptr, &records, &nodes);
                done.store(true, std::memory_order_release);
                interrupter.join();
                const auto stoppedNodes = nodes.load();
                stop.store(false, std::memory_order_relaxed);
                const auto resumed = resumedStudy.run(pos, partialHistory, 15, stoppedNodes + 2000, 20000, 0,
                                                       &stop, 0, 4096, false, false, nullptr, nullptr, nullptr,
                                                       nullptr, &records, &nodes);
                tester.test("GPS full-width return study resumes shared records after stop",
                            stoppedNodes >= 2000 && stopped.status() == HistoryGpsStatus::Stopped
                            && stopped.outcome() == HistoryGpsOutcome::Unresolved
                            && resumed.status() == HistoryGpsStatus::NodeLimit
                            && resumed.outcome() == HistoryGpsOutcome::Unresolved
                            && nodes.load() > stoppedNodes && nodes.load() <= stoppedNodes + 2000
                            && stoppedStudy.partial_study_widenings() + resumedStudy.partial_study_widenings() > 0
                            && resumedStudy.partial_study_revisits() > 0 && pos.sfen() == partialSfen);
            }
            {
                std::atomic<bool> stop{false}, done{false};
                std::atomic<std::uint64_t> progress{0};
                std::thread interrupter([&] {
                    while (progress.load(std::memory_order_relaxed) < 2000
                           && !done.load(std::memory_order_acquire)) std::this_thread::yield();
                    stop.store(true, std::memory_order_relaxed);
                });
                const auto stopped = d2Search.run(pos, partialHistory, 15, 1000000, 100000, 0,
                                                  &stop, 0, 4096, false, false, &progress);
                done.store(true, std::memory_order_release);
                interrupter.join();
                tester.test("GPS history D2 study stops during search and restores position",
                            progress.load() >= 2000 && stopped.status() == HistoryGpsStatus::Stopped
                            && d2Search.d2_study_calls() > 0 && stopped.outcome() == HistoryGpsOutcome::Unresolved
                            && pos.sfen() == partialSfen);
            }
#endif
            std::atomic<bool> stopPartial{true};
            const auto stoppedPartial = partialSearch.run(pos, partialHistory, 15, 2000, 10000, 0, &stopPartial);
            tester.test("GPS partial study stops before searching", stoppedPartial.status() == HistoryGpsStatus::Stopped
                        && stoppedPartial.nodes() == 0 && pos.sfen() == partialSfen);
            pos_init("4k4/9/9/9/9/9/9/9/4K4 b 2R2B4G4S4N4L18P 1");
            const auto fiveSfen = pos.sfen();
            const std::vector<ExactHistoryPosition> fiveHistory{ExactHistoryPosition(pos)};
            const auto five = search.run(pos, fiveHistory, 5, 10000, 10000, 0);
            HistoryGpsSearch delayedSmall;
            delayedSmall.set_osl_partial_study(true);
            delayedSmall.set_d2_study(true);
            delayedSmall.set_osl_activation_nodes(2000);
            const auto delayedFive = delayedSmall.run(pos, fiveHistory, 5, 10000, 10000, 0);
            tester.test("GPS delayed OSL search preserves the short search order",
                        five.nodes() < 2000 && delayedFive.status() == five.status()
                        && delayedFive.nodes() == five.nodes() && delayedFive.mate_move() == five.mate_move()
                        && delayedSmall.partial_study_nodes() == 0 && delayedSmall.d2_study_calls() == 0
                        && pos.sfen() == fiveSfen);
            HistoryGpsSearch d2Only;
            d2Only.set_d2_study(true);
            const auto d2OnlyFive = d2Only.run(pos, fiveHistory, 5, 100000, 100000, 0);
            tester.test("GPS history D2 study works without partial defenses",
                        d2Only.d2_study_calls() > 0 && d2OnlyFive.outcome() == five.outcome()
                        && d2OnlyFive.mate_move().is_ok() && pos.sfen() == fiveSfen);
            const auto d2Five = d2Search.run(pos, fiveHistory, 5, 100000, 100000, 0,
                                              nullptr, 0, 4096, true);
            bool d2Line = d2Five.outcome() == HistoryGpsOutcome::MateWithinDepth
                       && !d2Five.mate_line().empty() && d2Search.d2_study_calls() > 0;
            std::vector<Move> d2Played;
            for (Move move : d2Five.mate_line()) {
                if (!pos.pseudo_legal(move, true) || !pos.legal(move)
                    || (pos.side_to_move() == BLACK && !pos.gives_check(move))) { d2Line = false; break; }
                pos.do_move(move);
                d2Played.push_back(move);
            }
            d2Line &= bool(pos.checkers()) && MoveList<LEGAL_ALL>(pos).size() == 0;
            while (!d2Played.empty()) { pos.undo_move(d2Played.back()); d2Played.pop_back(); }
            tester.test("GPS history D2 study proves and restores a legal mate line", d2Line && pos.sfen() == fiveSfen);
            bool d2Limits = true;
            for (std::uint64_t budget = 1; budget <= 64; ++budget) {
                const auto limitedD2 = d2Search.run(pos, fiveHistory, 5, budget, 100000, 0);
                d2Limits &= limitedD2.nodes() <= budget
                         && limitedD2.outcome() != HistoryGpsOutcome::NoMateWithinDepth && pos.sfen() == fiveSfen;
            }
            tester.test("GPS history D2 study preserves the node limit", d2Limits);
            const auto partialFive = partialSearch.run(pos, fiveHistory, 5, 100000, 100000, 0);
            bool partialLimits = partialFive.outcome() == five.outcome() && partialFive.mate_move().is_ok();
            for (std::uint64_t budget = 1; budget <= 64; ++budget) {
                const auto limitedPartial = partialSearch.run(pos, fiveHistory, 5, budget, 100000, 0);
                partialLimits &= limitedPartial.nodes() <= budget
                              && limitedPartial.outcome() != HistoryGpsOutcome::NoMateWithinDepth && pos.sfen() == fiveSfen;
            }
            tester.test("GPS partial study preserves node limits and five-ply outcome", partialLimits);
            const auto fiveExact = search.run(pos, fiveHistory, 5, five.nodes() + 1, 10000, 0);
            const auto fiveBefore = search.run(pos, fiveHistory, 5, five.nodes(), 10000, 0);
            constexpr std::size_t tableBytes = 16 * 1024 * 1024;
            const auto fiveBounded = search.run(pos, fiveHistory, 5, 10000, 10000, 0, nullptr, tableBytes);
            const auto fiveScan = search.run(pos, fiveHistory, 5, 10000, 10000, 0, nullptr, tableBytes, 0);
            std::atomic<std::uint64_t> carriedProgress{0};
            const auto carriedLimit = search.run(pos, fiveHistory, 5, 7, 10000, 0, nullptr, tableBytes,
                                                 4096, false, false, &carriedProgress,
                                                 nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 7);
            const bool carriedAtLimit = carriedLimit.status() == HistoryGpsStatus::NodeLimit
                && carriedProgress.load(std::memory_order_relaxed) == 7 && carriedLimit.nodes() == 0;
            const auto carriedOne = search.run(pos, fiveHistory, 5, 8, 10000, 0, nullptr, tableBytes,
                                               4096, false, false, &carriedProgress,
                                               nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 7);
            tester.test("GPS search consumes remaining budget after earlier work", carriedAtLimit
                        && carriedOne.status() == HistoryGpsStatus::NodeLimit
                        && carriedProgress.load(std::memory_order_relaxed) == 8 && carriedOne.nodes() == 1);
            bool equivalentBudgets = true;
            for (std::uint64_t budget = 1; budget <= 32; ++budget) {
                const auto fresh = search.run(pos, fiveHistory, 5, budget, 10000, 0, nullptr, tableBytes);
                const auto carried = search.run(pos, fiveHistory, 5, budget + 7, 10000, 0, nullptr, tableBytes,
                                                4096, false, false, &carriedProgress,
                                                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 7);
                equivalentBudgets &= fresh.status() == carried.status() && fresh.nodes() == carried.nodes()
                    && fresh.outcome() == carried.outcome() && fresh.mate_move() == carried.mate_move()
                    && carriedProgress.load(std::memory_order_relaxed) == 7 + carried.nodes();
            }
            tester.test("GPS earlier work preserves decisions for the same remaining node budget", equivalentBudgets);
            std::atomic<std::uint64_t> lineProgress{999};
            const auto fiveLine = search.run(pos, fiveHistory, 5, 10000, 10000, 0, nullptr, tableBytes,
                                             4096, true, false, &lineProgress);
            std::atomic<std::size_t> sharedPeak{0};
            BoundedArena sharedArena(tableBytes, nullptr, &sharedPeak);
            const auto sharedLine = search.run(pos, fiveHistory, 5, 10000, 10000, 0, nullptr, 0,
                                               4096, true, false, nullptr, &sharedArena, &sharedPeak);
            const auto sharedAgain = search.run(pos, fiveHistory, 5, 10000, 10000, 0, nullptr, 0,
                                                4096, true, false, nullptr, &sharedArena, &sharedPeak);
            std::atomic<std::size_t> parallelPeak{0};
            BoundedArena parallelArena(tableBytes, nullptr, &parallelPeak);
            ConcurrentHistoryRecordTable parallelRecords(parallelArena, 10000, 6, 256, false);
            const auto pilotResult = search.run(pos, fiveHistory, 5, 10000, 10000, 0, nullptr, 0,
                                                4096, false, false, nullptr, nullptr, nullptr, nullptr, &parallelRecords);
            const bool activated = parallelRecords.activate_parallel();
            const auto parallelResult = search.run(pos, fiveHistory, 5, 10000, 10000, 0, nullptr, 0,
                                                   4096, false, false, nullptr, nullptr, nullptr, nullptr, &parallelRecords);
            tester.test("GPS shared history search reports arena peak before and after parallel activation",
                        activated && pilotResult.outcome() == five.outcome() && parallelResult.outcome() == five.outcome()
                        && pilotResult.record_bytes_peak() > 0 && parallelResult.record_bytes_peak() > 0
                        && pilotResult.record_bytes_peak() <= parallelResult.record_bytes_peak()
                        && parallelResult.record_bytes_peak() == parallelPeak.load(std::memory_order_relaxed)
                        && parallelResult.record_bytes_peak() <= tableBytes);
            void* peakMarker = parallelArena.allocate(1024 * 1024);
            std::atomic<std::uint64_t> restoreNodes{pilotResult.nodes()};
            auto restoredPilot = pilotResult;
            search.restore_shared_line(pos, fiveHistory, 5, 10000, 10000, 0, nullptr,
                                       parallelRecords, restoreNodes, restoredPilot);
            tester.test("GPS shared line restoration refreshes arena peak",
                        peakMarker && parallelPeak.load(std::memory_order_relaxed) > pilotResult.record_bytes_peak()
                        && restoredPilot.outcome() == HistoryGpsOutcome::MateWithinDepth
                        && !restoredPilot.mate_line().empty()
                        && restoredPilot.record_bytes_peak() == parallelPeak.load(std::memory_order_relaxed));
            parallelArena.release(peakMarker);
            void* occupied = sharedArena.allocate(32);
            const auto occupiedResult = search.run(pos, fiveHistory, 5, 10000, 10000, 0, nullptr, 0,
                                                   4096, true, false, nullptr, &sharedArena, &sharedPeak);
            sharedArena.release(occupied);
            const auto shortLineBudget = search.run(pos, fiveHistory, 5, five.nodes() + 1, 10000, 0,
                                                    nullptr, tableBytes, 4096, true);
            const auto tinyTable = search.run(pos, fiveHistory, 5, 10000, 10000, 0, nullptr, BoundedArena::minimum_capacity());
            bool legalLine = fiveLine.outcome() == HistoryGpsOutcome::MateWithinDepth && !fiveLine.mate_line().empty()
                          && fiveLine.mate_line().size() <= 5 && fiveLine.mate_line().front() == fiveLine.mate_move();
            std::vector<Move> played;
            for (Move move : fiveLine.mate_line())
            {
                if (!pos.pseudo_legal(move, true) || !pos.legal(move)
                    || (pos.side_to_move() == BLACK && !pos.gives_check(move))) { legalLine = false; break; }
                pos.do_move(move);
                played.push_back(move);
            }
            legalLine &= bool(pos.checkers()) && MoveList<LEGAL_ALL>(pos).size() == 0;
            while (!played.empty()) { pos.undo_move(played.back()); played.pop_back(); }
            tester.test("GPS history recursion proves a mate requiring five plies",
                        five.status() == HistoryGpsStatus::Complete && five.outcome() == HistoryGpsOutcome::MateWithinDepth
                        && five.mate_move() == USIEngine::to_move(pos, "R*5c")
                        && five.nodes() > 1 && fiveExact.status() == HistoryGpsStatus::Complete
                        && fiveExact.outcome() == HistoryGpsOutcome::MateWithinDepth && fiveExact.nodes() == five.nodes()
                        && fiveBefore.status() == HistoryGpsStatus::NodeLimit
                        && fiveBefore.nodes() < five.nodes()
                        && fiveBounded.outcome() == five.outcome() && fiveBounded.mate_move() == five.mate_move()
                        && fiveBounded.nodes() == five.nodes() && fiveBounded.record_bytes_peak() > 0
                        && fiveBounded.record_bytes_peak() <= tableBytes
                        && fiveScan.outcome() == fiveBounded.outcome() && fiveScan.mate_move() == fiveBounded.mate_move()
                        && fiveScan.nodes() == fiveBounded.nodes() && fiveScan.record_bytes_peak() <= tableBytes
                        && legalLine && fiveLine.nodes() == five.nodes() + fiveLine.mate_line().size() + 1
                        && lineProgress.load(std::memory_order_relaxed) == fiveLine.nodes()
                        && sharedLine.outcome() == fiveLine.outcome() && sharedLine.mate_line() == fiveLine.mate_line()
                        && sharedAgain.mate_line() == fiveLine.mate_line() && sharedAgain.nodes() == fiveLine.nodes()
                        && sharedLine.record_bytes_peak() && sharedLine.record_bytes_peak() <= tableBytes
                        && occupied && occupiedResult.status() == HistoryGpsStatus::Invalid && sharedArena.used() == 0
                        && shortLineBudget.status() == HistoryGpsStatus::NodeLimit
                        && shortLineBudget.outcome() == HistoryGpsOutcome::Unresolved
                        && shortLineBudget.mate_line().empty() && !shortLineBudget.mate_move().is_ok()
                        && shortLineBudget.nodes() <= five.nodes() + 1
                        && tinyTable.status() == HistoryGpsStatus::TableLimit
                        && tinyTable.outcome() == HistoryGpsOutcome::Unresolved && !tinyTable.mate_move().is_ok()
                        && tinyTable.record_bytes_peak() <= BoundedArena::minimum_capacity() && pos.sfen() == fiveSfen);
        }
        pos_init("4k4/9/5R3/9/9/9/9/9/K8 b - 1");
        const auto promotionChecks = generate_check_moves(pos).moves;
        const Move promoteCheck = make_move_promote(SQ_43, SQ_53, B_ROOK);
        const Move plainCheck = make_move(SQ_43, SQ_53, B_ROOK);
        const auto promotedIt = std::find(promotionChecks.begin(), promotionChecks.end(), promoteCheck);
        tester.test("GPS checking promotion and non-promotion are adjacent and stable",
                    promotedIt != promotionChecks.end() && std::next(promotedIt) != promotionChecks.end()
                    && *std::next(promotedIt) == plainCheck
                    && promotionChecks == generate_check_moves(pos).moves);
        {
            using namespace Mate::GpsDfpn;
            const auto original = pos.sfen();
            const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(pos)};
            HistorySearchContext context(100, 2);
            bool equivalent = context.start(pos, history, BLACK, 0, 1) == HistoryStatus::Ready;
            for (Move move : promotionChecks) {
                const Piece captured = pos.piece_on(move.to_sq());
                const auto normal = context.probe_child(pos, move, 1, captured);
                const auto known = context.probe_child<true>(pos, move, 1, captured);
                equivalent = equivalent && pos.gives_check(move) && normal.status == HistoryStatus::Ready
                          && known.status == normal.status && known.found == normal.found
                          && known.fourfold == normal.fourfold && known.record.stands == normal.record.stands
                          && known.record.proof_disproof == normal.record.proof_disproof && pos.sfen() == original;
            }
            tester.test("GPS known checking probes preserve promotion and non-promotion", equivalent);
        }
        using namespace Mate::GpsDfpn;
        RecordTable promotionRecords(BLACK);
        PathTable promotionPaths(BLACK);
        const PathEncoding promotionPath(BLACK);
        const auto promotionNode = prepare_attack_node(pos, promotionRecords, promotionPaths, promotionPath);
        const auto promotionIteration = select_attack_iteration(pos, promotionNode, promotionPath,
                                                                 ProofDisproof(1000, 1000), 1, 0, 10000, false);
        const auto promotionIndex = std::size_t(std::distance(promotionChecks.begin(), promotedIt));
        tester.test("GPS attack iteration handles promotion pair",
                    promotionIteration.status == AttackIterationStatus::Descend
                    && promotionIndex < 63
                    && promotionIteration.dag_moves.test(promotionIndex)
                    && promotionIteration.dag_moves.test(promotionIndex + 1));
        {
            const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(pos)};
            HistorySearchContext context(1, 2);
            const auto ready = context.start(pos, history, BLACK, 0, 1);
            auto node = prepare_attack_node(pos, promotionRecords, promotionPaths, promotionPath,
                                            false, nullptr, nullptr, &context, 5);
            const auto result = select_attack_iteration(pos, node, promotionPath, ProofDisproof(99, 199),
                                                        1, 0, 10000, false);
            bool deferredSafe = promotionIndex + 1 < node.children.size();
            if (deferredSafe) {
                auto choices = node;
                choices.children = {node.children[promotionIndex], node.children[promotionIndex + 1]};
                choices.record = Record(pos.hand_of(BLACK), pos.hand_of(WHITE));
                for (auto& child : choices.children) {
                    child.state.record.proof_disproof = ProofDisproof(1, 1);
                    child.state.proof_cost = 0;
                }
                const auto deferred = select_attack_iteration(pos, choices, promotionPath, ProofDisproof(99, 199),
                                                              1, 0, 10000, false, 0, nullptr, false, true);
                ChildMask blockedPromote;
                blockedPromote.set(0);
                const auto afterCycle = select_attack_iteration(pos, choices, promotionPath, ProofDisproof(99, 199),
                                                                1, 0, 10000, false, 0, &blockedPromote, false, true);
                choices.record.solved.set(0);
                choices.children[0].skipped = true;
                const auto afterRefutation = select_attack_iteration(pos, choices, promotionPath, ProofDisproof(99, 199),
                                                                     1, 0, 10000, false, 0, nullptr, false, true);
                deferredSafe = deferred.status == AttackIterationStatus::Descend && deferred.selected == 0
                            && deferred.unpromoted_deferred && deferred.disproof_sum == 1 && !deferred.dag_moves.count()
                            && afterCycle.status == AttackIterationStatus::Descend && afterCycle.selected == 1
                            && !afterCycle.unpromoted_deferred
                            && afterRefutation.status == AttackIterationStatus::Descend && afterRefutation.selected == 1
                            && !afterRefutation.unpromoted_deferred;
            }
            tester.test("GPS history defers unpromoted move only while promotion remains available", deferredSafe);
            if (promotionIndex + 1 < node.children.size()) {
                // 研究用DAG印は、先に処理した成り手の集計後に成り・不成の対を発見する。
                // 最初の集計と印の再利用時では、反証数の集計が異なることを記録する。
                auto choices = node;
                choices.children = {node.children[promotionIndex], node.children[promotionIndex + 1]};
                choices.record = Record(pos.hand_of(BLACK), pos.hand_of(WHITE));
                for (auto& child : choices.children) {
                    child.state.record.proof_disproof = ProofDisproof(9, 4);
                    child.state.proof_cost = 0;
                }
                ChildMask visited, emptyDag;
                visited.set(0); visited.set(1);
                const auto first = select_attack_iteration(pos, choices, promotionPath, ProofDisproof(1000, 1000),
                                                           1, 0, 10000, false, 0, nullptr, false, true,
                                                           &visited, &emptyDag);
                const auto next = select_attack_iteration(pos, choices, promotionPath, ProofDisproof(1000, 1000),
                                                          1, 0, 10000, false, 0, nullptr, false, true,
                                                          &visited, &first.dag_moves);
                tester.test("GPS study promotion DAG marks apply after first child",
                            first.status == AttackIterationStatus::Descend && first.disproof_sum == 8
                            && first.dag_moves.test(0) && first.dag_moves.test(1)
                            && next.status == AttackIterationStatus::Descend && next.disproof_sum == 4);
            }
            std::uint64_t sum = 0;
            for (const auto& child : node.children) sum += child.state.record.proof_disproof.disproof();
            const bool countedAll = result.disproof_sum == restrict_sum(sum, result.minimum, RootDisproofThreshold);
            auto pair = node;
            pair.children.resize(2);
            pair.record = Record(pos.hand_of(BLACK), pos.hand_of(WHITE));
            for (auto& child : pair.children) { child.state.record.proof_disproof = ProofDisproof(1, 1); child.state.proof_cost = 0; }
            ChildMask blocked;
            blocked.set(0);
            const auto alternate = select_attack_iteration(pos, pair, promotionPath, ProofDisproof(99, 199),
                                                           1, 0, 10000, false, 0, &blocked);
            blocked.set(1);
            const auto allBlocked = select_attack_iteration(pos, pair, promotionPath, ProofDisproof(99, 199),
                                                            1, 0, 10000, false, 0, &blocked);
            node.record.dag_moves.set(0);
            const auto badDag = select_attack_iteration(pos, node, promotionPath, ProofDisproof(99, 199),
                                                        1, 0, 10000, false);
            const bool noDagSave = !save_history_attack_node(pos, context, node);
            node.record.dag_moves.reset();
            const bool cleanSave = save_history_attack_node(pos, context, node);
            auto tainted = node.record;
            tainted.dag_moves.set(0);
            const bool taintedStored = context.store(pos, 5, Move::none(), PIECE_NB, tainted);
            const auto rejectedRecord = prepare_attack_node(pos, promotionRecords, promotionPaths, promotionPath,
                                                             false, nullptr, nullptr, &context, 5);
            const auto restarted = context.start(pos, history, BLACK, 0, 1);
            const auto stale = select_attack_iteration(pos, node, promotionPath, ProofDisproof(99, 199),
                                                       1, 0, 10000, false);
            tester.test("GPS history attack iteration counts both promotion choices",
                        ready == HistoryStatus::Ready && node.status == AttackNodeStatus::Ready
                        && result.status == AttackIterationStatus::Descend && countedAll
                        && alternate.status == AttackIterationStatus::Descend && alternate.selected == 1
                        && alternate.minimum == 1 && alternate.disproof_sum == 2
                        && allBlocked.status == AttackIterationStatus::Blocked
                        && result.dag_moves.count() == 0 && badDag.status == AttackIterationStatus::Unsupported
                        && noDagSave && cleanSave && taintedStored && rejectedRecord.status == AttackNodeStatus::Unsupported
                        && restarted == HistoryStatus::Ready && stale.status == AttackIterationStatus::Unsupported);
        }
        {
            pos_init("5B1n1/8k/6Rpp/9/9/9/1+p7/9/K8 b rb4g4s3n4l15p 1");
            const auto before = pos.sfen();
            const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(pos)};
            HistoryGpsSearch search;
            search.set_osl_partial_study(true);
            const auto result = search.run(pos, history, 5, 100000, 100000, 0);
            tester.test("GPS history study finds an unpromoted bishop mate",
                        result.outcome() == HistoryGpsOutcome::MateWithinDepth
                        && result.mate_move() == USIEngine::to_move(pos, "4a2c") && pos.sfen() == before);
        }
        using Mate::GpsDfpn::generate_escape_moves;
        pos_init("4k4/9/9/9/4r4/9/9/9/4K4 b G 1");
        auto gpsEscape = generate_escape_moves(pos);
        tester.test("GPS escape includes interposition", gpsEscape.in_check
                    && std::find(gpsEscape.moves.begin(), gpsEscape.moves.end(),
                                 make_move_drop(GOLD, SQ_58, BLACK)) != gpsEscape.moves.end());
        pos_init("4k4/9/9/9/4r4/9/6b2/9/4K4 b G 1");
        gpsEscape = generate_escape_moves(pos);
        tester.test("GPS double check is unblockable", Mate::GpsDfpn::unblockable_check(pos));
        tester.test("GPS double check permits only king moves", gpsEscape.in_check
                    && !gpsEscape.moves.empty()
                    && std::all_of(gpsEscape.moves.begin(), gpsEscape.moves.end(), [&](Move move) {
                           return !move.is_drop() && type_of(pos.moved_piece(move)) == KING;
                       }));
        pos_init("4k4/9/9/9/9/9/5n3/9/4K4 b - 1");
        tester.test("GPS knight check is unblockable", Mate::GpsDfpn::unblockable_check(pos));
        pos_init("4k4/9/9/9/9/9/9/9/4K4 b - 1");
        gpsEscape = generate_escape_moves(pos);
        tester.test("GPS non-check position is distinct from no escape",
                    !gpsEscape.in_check && gpsEscape.moves.empty());
        pos_init("4k4/4P4/3LGL3/9/9/9/9/9/4K4 w - 1");
        gpsEscape = generate_escape_moves(pos);
        tester.test("GPS no escape retains in-check status", gpsEscape.in_check && gpsEscape.moves.empty());
        using namespace Mate::GpsDfpn;
        Record adjacent(pos.hand_of(BLACK), pos.hand_of(WHITE));
        tester.test("GPS adjacent mate needs no monopolized proof pieces",
                    unblockable_check(pos) && set_defense_leaf(pos, gpsEscape, adjacent)
                    && adjacent.proof_disproof == ProofDisproof::no_escape()
                    && adjacent.proof_pieces() == HAND_ZERO);
        pos_init("3lkl3/3p1p3/9/9/4R4/9/9/9/4K4 w G 1");
        gpsEscape = generate_escape_moves(pos);
        Record distant(pos.hand_of(BLACK), pos.hand_of(WHITE));
        tester.test("GPS distant mate records monopolized proof pieces",
                    !unblockable_check(pos) && set_defense_leaf(pos, gpsEscape, distant)
                    && distant.proof_pieces() == pos.hand_of(BLACK));
        pos_init("4k4/9/9/9/9/9/9/9/4K4 b g 1");
        Record noCheck(pos.hand_of(BLACK), pos.hand_of(WHITE));
        auto gpsChecks = generate_check_moves(pos);
        tester.test("GPS no-check leaf records defender pieces",
                    set_attack_leaf(pos, gpsChecks, noCheck)
                    && noCheck.proof_disproof == ProofDisproof::no_checkmate()
                    && noCheck.disproof_pieces() == pos.hand_of(WHITE));
        Record notMated(pos.hand_of(BLACK), pos.hand_of(WHITE));
        tester.test("GPS non-check position is not a defense leaf",
                    !set_defense_leaf(pos, generate_escape_moves(pos), notMated));
        pos_init("4k4/9/3LGL3/9/9/9/9/9/4K4 b P 1");
        Record attackHasMoves(pos.hand_of(BLACK), pos.hand_of(WHITE));
        tester.test("GPS attack with checks is not a leaf",
                    !set_attack_leaf(pos, generate_check_moves(pos), attackHasMoves));
        pos_init("4k4/9/9/9/9/9/9/9/4K4 b R 1");
        {
            RecordTable collisionGuard(BLACK);
            Record record(pos.hand_of(BLACK), pos.hand_of(WHITE));
            record.proof_disproof = ProofDisproof(3, 4);
            record.best_move = make_move_drop(GOLD, SQ_55, BLACK); // 持駒に金がない。
            bool ok = collisionGuard.store(pos.board_key(), record)
                   && collisionGuard.probe(pos).proof_disproof == ProofDisproof::unknown();
            record.best_move = USIEngine::to_move(pos, "R*1e"); // 合法だが王手ではない。
            ok = ok && record.best_move.is_ok() && pos.pseudo_legal(record.best_move, true)
                 && pos.legal(record.best_move) && !pos.gives_check(record.best_move)
                 && collisionGuard.store(pos.board_key(), record)
                 && collisionGuard.probe(pos).proof_disproof == ProofDisproof::unknown();
            record.best_move = USIEngine::to_move(pos, "R*5b");
            ok = ok && record.best_move.is_ok() && pos.gives_check(record.best_move)
                 && collisionGuard.store(pos.board_key(), record)
                 && collisionGuard.probe(pos).proof_disproof == record.proof_disproof
                 && collisionGuard.probe(pos).best_move == record.best_move;
            tester.test("GPS board table rejects illegal and nonchecking stored moves", ok);
        }
        {
            // muso004: 桂を持つ局面の不詰は、桂のない攻方局面でも成立する。
            auto source = std::make_unique<Position>();
            auto target = std::make_unique<Position>();
            source->set("l8/2psl+R3/s1kp5/2N+rp4/Ll7/9/1pP6/9/9 b NP2b4g2s2n12p 15");
            target->set("l8/2psl+R3/s1kp5/2N+rp4/Ll7/9/1pP6/9/9 b P2b4g2s3n12p 13");
            RecordTable table(BLACK);
            Record noMate(source->hand_of(BLACK), source->hand_of(WHITE));
            noMate.proof_disproof = ProofDisproof::no_checkmate();
            noMate.set_disproof_pieces(source->hand_of(WHITE));
            noMate.best_move = USIEngine::to_move(*source, "N*6e");
            const bool stored = noMate.best_move.is_ok() && source->pseudo_legal(noMate.best_move, true)
                             && source->legal(noMate.best_move) && source->gives_check(noMate.best_move)
                             && source->board_key() == target->board_key()
                             && table.store(source->board_key(), noMate);
            const auto reused = table.probe(*target);
            bool dominance = false;
            auto rawReused = table.probe(target->board_key(), target->hand_of(BLACK), target->hand_of(WHITE),
                                         &dominance);
            const auto validated = table.validate_probe(*target, std::move(rawReused), dominance);
            BoundedArena arena(1024 * 1024);
            ConcurrentPositionRecordTable shared(arena, true);
            const bool sharedStored = shared.store(source->board_key(), BLACK, noMate);
            const auto sharedReused = shared.probe(*target, BLACK);
            RecordTable collision(BLACK);
            Record invalid(target->hand_of(BLACK), target->hand_of(WHITE));
            invalid.proof_disproof = ProofDisproof::no_checkmate();
            invalid.set_disproof_pieces(target->hand_of(WHITE));
            invalid.best_move = noMate.best_move;
            const bool collisionStored = collision.store(target->board_key(), invalid);
            tester.test("GPS dominance reuses no-mate without unavailable attack drop",
                        stored && reused.proof_disproof.is_checkmate_fail() && !reused.best_move.is_ok()
                        && dominance && validated.proof_disproof == reused.proof_disproof
                        && validated.best_move == reused.best_move
                        && sharedStored && sharedReused.proof_disproof.is_checkmate_fail()
                        && !sharedReused.best_move.is_ok()
                        && collisionStored && !collision.probe(*target).proof_disproof.is_final());
        }
        {
            // muso004: 受方に桂がない局面では、証明元の桂合いを使わず詰みだけ引き継ぐ。
            auto source = std::make_unique<Position>();
            auto target = std::make_unique<Position>();
            source->set("l2sk4/2p1l4/sl1pg1+B2/2N1p4/L1+B6/9/1pP6/9/9 w R2NPr3g2sn12p 14");
            target->set("l2sk4/2p1l4/sl1pg1+B2/2N1p4/L1+B6/9/1pP6/9/9 w R3NPr3g2s12p 14");
            RecordTable table(BLACK);
            Record mate(source->hand_of(BLACK), source->hand_of(WHITE));
            mate.proof_disproof = ProofDisproof::checkmate();
            mate.set_proof_pieces(HAND_ZERO);
            mate.best_move = USIEngine::to_move(*source, "N*4b");
            const bool stored = mate.best_move.is_ok() && source->pseudo_legal(mate.best_move, true)
                             && source->legal(mate.best_move) && !target->pseudo_legal(mate.best_move, true)
                             && source->board_key() == target->board_key()
                             && table.store(source->board_key(), mate);
            const auto reused = table.probe(*target);
            bool dominance = false;
            auto rawReused = table.probe(target->board_key(), target->hand_of(BLACK), target->hand_of(WHITE),
                                         &dominance);
            const auto validated = table.validate_probe(*target, std::move(rawReused), dominance);
            BoundedArena arena(1024 * 1024);
            ConcurrentPositionRecordTable shared(arena, true);
            const bool sharedStored = shared.store(source->board_key(), BLACK, mate);
            const auto sharedReused = shared.probe(*target, BLACK);
            RecordTable collision(BLACK);
            Record invalid(target->hand_of(BLACK), target->hand_of(WHITE));
            invalid.proof_disproof = ProofDisproof::checkmate();
            invalid.set_proof_pieces(HAND_ZERO);
            invalid.best_move = mate.best_move;
            const bool collisionStored = collision.store(target->board_key(), invalid);
            RecordTable badDominance(BLACK);
            Record occupied = mate;
            occupied.best_move = make_move_drop(KNIGHT, SQ_51, WHITE); // 5aには玉がいる。
            const bool badStored = badDominance.store(source->board_key(), occupied);
            const bool rejectedOccupied = !badDominance.probe(*target).proof_disproof.is_final();
            occupied.best_move = make_move_drop(KNIGHT, SQ_32, WHITE); // 王手を回避しない。
            const bool badEscapeStored = badDominance.store(source->board_key(), occupied);
            tester.test("GPS dominance reuses mate without unavailable defense drop",
                        stored && reused.proof_disproof.is_checkmate_success() && !reused.best_move.is_ok()
                        && dominance && validated.proof_disproof == reused.proof_disproof
                        && validated.best_move == reused.best_move
                        && sharedStored && sharedReused.proof_disproof.is_checkmate_success()
                        && !sharedReused.best_move.is_ok()
                        && collisionStored && !collision.probe(*target).proof_disproof.is_final()
                        && badStored && rejectedOccupied && badEscapeStored
                        && !badDominance.probe(*target).proof_disproof.is_final());
        }
        const Move longRook = make_move_drop(ROOK, SQ_55, BLACK);
        const Move nearRook = make_move_drop(ROOK, SQ_52, BLACK);
        auto longGroup = long_check_group(pos, longRook, ProofDisproof::unknown(), true);
        tester.test("GPS groups distant rook check", longGroup && *longGroup == LongCheckGroup::Rook);
        tester.test("GPS does not group adjacent rook check",
                    !long_check_group(pos, nearRook, ProofDisproof::unknown(), true));
        tester.test("GPS skips grouping without path or for final child",
                    !long_check_group(pos, longRook, ProofDisproof::unknown(), false)
                    && !long_check_group(pos, longRook, ProofDisproof::no_checkmate(), true));
        pos_init("4k4/9/9/9/9/9/4+R4/9/4K4 b - 1");
        const Move dragonMove = make_move(SQ_57, SQ_55, B_DRAGON);
        const auto dragonGroup = long_check_group(pos, dragonMove, ProofDisproof::unknown(), true);
        tester.test("GPS groups unprotected distant dragon move",
                    dragonGroup && *dragonGroup == LongCheckGroup::Rook);
        pos_init("4k4/4r4/9/9/9/9/4+R4/9/4K4 b - 1");
        tester.test("GPS keeps defended dragon destination separate",
                    !long_check_group(pos, dragonMove, ProofDisproof::unknown(), true));
        pos_init("4k4/9/9/9/4r4/9/9/9/4K4 b G 1");
        const Move sacrifice = make_move_drop(GOLD, SQ_57, BLACK);
        const Move protectedBlock = make_move_drop(GOLD, SQ_58, BLACK);
        tester.test("GPS groups unprotected interposition",
                    is_sacrifice_block(pos, sacrifice, ProofDisproof::unknown(), true));
        tester.test("GPS keeps defended or final interposition separate",
                    !is_sacrifice_block(pos, protectedBlock, ProofDisproof::unknown(), true)
                    && !is_sacrifice_block(pos, sacrifice, ProofDisproof::checkmate(), true)
                    && !is_sacrifice_block(pos, sacrifice, ProofDisproof::unknown(), false));
        pos_init("4k4/9/9/4p4/9/9/9/9/4K4 b G 1");
        const Move goldDrop = make_move_drop(GOLD, SQ_55, BLACK);
        tester.test("GPS proof cost for attacked gold drop", attack_proof_cost(pos, goldDrop) == 4);
        pos_init("4k4/9/9/4ps3/9/9/4R4/9/4K4 b G 1");
        tester.test("GPS equal multiple effects halve proof cost", attack_proof_cost(pos, goldDrop) == 2);
        pos_init("4k4/9/9/9/9/9/4R4/9/4K4 b G 1");
        tester.test("GPS protected gold drop has no proof cost", attack_proof_cost(pos, goldDrop) == 0);
        pos_init("4k4/9/9/9/4p4/4G4/9/9/4K4 b - 1");
        const Move goldCapture = make_move(SQ_56, SQ_55, B_GOLD);
        tester.test("GPS captures have no proof cost", attack_proof_cost(pos, goldCapture) == 0);
        pos_init("4k4/9/9/9/9/4P4/9/9/4K4 w g 1");
        tester.test("GPS proof cost counts white attacker effects",
                    attack_proof_cost(pos, make_move_drop(GOLD, SQ_55, WHITE)) == 4);
        pos_init("4k4/9/9/4p4/9/9/9/9/4K4 b G 1");
        tester.test("GPS frontier estimate for equal effects",
                    attack_frontier_estimate(pos, goldDrop, 3) == ProofDisproof(4, 1));
        pos_init("4k4/9/9/4p4/9/9/4R4/9/4K4 b G 1");
        tester.test("GPS frontier estimate for supported check",
                    attack_frontier_estimate(pos, goldDrop, 3) == ProofDisproof(3, 2));
        pos_init("4k4/9/9/4ps3/9/9/4R4/9/4K4 b G 1");
        tester.test("GPS frontier estimate for multiple defending effects",
                    attack_frontier_estimate(pos, goldDrop, 3) == ProofDisproof(5, 1));
        pos_init("k3r4/9/9/9/4p4/4G4/9/9/4K4 b - 1");
        tester.test("GPS frontier estimate for pawn capture",
                    attack_frontier_estimate(pos, goldCapture, 3) == ProofDisproof(4, 1));
        pos_init("k3r4/9/9/9/4g4/4G4/9/9/4K4 b - 1");
        tester.test("GPS frontier estimate for gold capture",
                    attack_frontier_estimate(pos, goldCapture, 3) == ProofDisproof(3, 2));
        // OSL 3528a3fのProofNumberTable::attackEstimationを同じ局面で実行した値。
        // 双玉・片玉、先後、持駒と玉の位置が異なる局面を含む。
        struct AttackEstimateCase { const char* sfen; std::uint32_t proof, disproof; };
        const AttackEstimateCase oslAttackCases[] = {
            // zuko007 の受方候補。OSLのD2呼び出し結果と照合。
            {"1n1g5/2s6/1k1rp4/rBN6/9/1PN6/9/9/9 b BGS2g2sn4l16p 7", 1, 2},
            {"1n1g5/2s6/3rp4/SBk6/r8/1PN6/9/9/9 b BGS2gs2n4l16p 7", 1, 1},
            {"1n1g5/2s6/3rp4/kBN6/r8/1PN6/9/9/9 b BGS2g2sn4l16p 7", 1, 1},
            {"nn1S1R3/1L2p+b3/9/kL1R1g3/2S2l3/+nP1G5/3n5/2P2+B3/9 b 2g2sl15p 3", 1, 1},
            {"nn1S1R3/1L2p+b3/1k7/3R1g3/2S2l3/+nP1G5/3n5/2P2+B3/9 b 2g2s2l15p 5", 1, 2},
            {"nn3R3/1LS1p+b3/2k6/3R1g3/2S2l3/+nP1G5/3n5/2P2+B3/9 b 2g2s2l15p 7", 1, 3},
            {"1n3R3/1L2p+b3/1k7/3R1g3/5l3/+nP1G5/3n5/2P2+B3/9 b N2g4s2l15p 13", 2, 1},
            {"nn3R3/1LS1p+b3/+S8/R4g3/5l3/+n1k6/3n5/2P2+B3/9 b 3g2s2l16p 15", 3, 1},
            {"9/9/7G1/6+p1n/9/8P/5BkBp/8N/6+r2 b Pr3g4s2n4l14p 15", 4, 1},
            {"9/9/6k2/7+pn/9/6+B1P/6L1p/6B2/8+r b NPr4g4s2n3l14p 17", 6, 1},
            {"2p1g+P3/1P1p1pp2/l1P1g1S+r1/P1B1P1+p2/1p3l3/2k6/9/N1+B6/1r7 b GSN2Pg2s2n2l5p 3", 1, 6},
            {"l2g3nl/1k5b1/2s1+B+PPgp/p1p6/2s4p1/P3Kp3/3P4P/1P+rS5/LN2S3L w RN4P2gn3p 100", 4, 1},
            {"l2g3nl/1k5b1/2s1+B+PPgp/p1p6/2s1K2p1/P1+r2p3/3P4P/1P1S5/LN2S3L w RN4P2gn3p 102", 2, 2},
            {"l7l/3gk4/pl2p1npp/1N1p1gp2/Pn5P1/4PS3/1K1P4P/1P7/1s1+r4L w RBGSNbgs6p 134", 1, 9},
            {"l2gk2g1/6s2/pB+L1pp1pp/2p3P2/4+B2P1/P1+s6/3PP1K1P/1p1S5/L1G2+r1NL w RNgs2n5p 78", 3, 6},
        };
        bool estimatesMatch = true;
        for (const auto& sample : oslAttackCases) {
            pos_init(sample.sfen);
            const auto estimate = osl_attack_estimate(pos);
            estimatesMatch &= estimate.proof() == sample.proof && estimate.disproof() == sample.disproof;
        }
        tester.test("GPS OSL fixed-depth attack estimates match reference", estimatesMatch);
        pos_init("9/9/9/9/9/9/9/9/4K4 b P 1");
        tester.test("GPS fixed-depth estimate without defender king is unknown",
                    osl_attack_estimate(pos) == ProofDisproof::unknown());
        auto shortRook = liberty_pattern(ROOK, 1, false, 0xff);
        auto longRookPattern = liberty_pattern(ROOK, 1, true, 0xff);
        auto shortGold = liberty_pattern(GOLD, 1, false, 0xff);
        auto longGold = liberty_pattern(GOLD, 1, true, 0xff);
        auto shortKing = liberty_pattern(KING, 1, false, 0xff);
        tester.test("GPS liberty patterns distinguish short and long piece effects",
                    shortRook.has_effect && longRookPattern.has_effect && shortGold.has_effect
                    && !longGold.has_effect && shortKing.liberty == 0 && !shortKing.has_effect);
        tester.test("GPS liberty pattern retains minimum one", liberty_pattern(ROOK, 1, false, 0).liberty == 1);
        // OSLのProofNumberTableの計算結果から独立に生成した全パターンのハッシュ。
        std::uint64_t libertyHash = 14695981039346656037ull;
        for (int type = PAWN; type <= DRAGON; ++type)
            for (int isLong = 0; isLong < 2; ++isLong)
                for (unsigned dir = 0; dir < 8; ++dir)
                    for (int mask = 0; mask < 256; ++mask)
                    {
                        const auto value = liberty_pattern(PieceType(type), dir, bool(isLong), std::uint8_t(mask));
                        libertyHash = (libertyHash ^ (value.liberty * 2 + value.has_effect)) * 1099511628211ull;
                    }
        tester.test("GPS liberty patterns match OSL for all masks and directions",
                    libertyHash == 15539989664734491427ull);
        pos_init("9/9/9/9/4k4/9/9/9/K8 b - 1");
        tester.test("GPS central king has eight liberty squares",
                    king_liberty_mask(pos, BLACK, false) == 0xff);
        pos_init("4k4/9/9/9/9/9/9/9/4K4 b - 1");
        const auto edgeKing = king_liberty_mask(pos, BLACK, false);
        const auto interiorKing = king_liberty_mask(pos, BLACK, true);
        tester.test("GPS edge liberty filters outer ranks",
                    edgeKing == 0x1f && interiorKing == 0x07);
        pos_init("9/9/4k4/9/4R4/9/9/9/K8 b - 1");
        const auto xray = king_liberty_mask(pos, BLACK, false);
        tester.test("GPS king move exposes slider ray", !(xray & (1u << 6)));
        pos_init("4K4/9/9/9/9/9/9/9/4k4 w - 1");
        tester.test("GPS liberty directions rotate with attacking color",
                    king_liberty_mask(pos, WHITE, false) == 0xf8
                    && king_liberty_mask(pos, WHITE, true) == 0xe0);
        // cshogiのGPS将棋移植版から取得した、盤端補正の前後の値。
        struct LibertyCase { const char* sfen; int raw; int edge; };
        const LibertyCase libertyCases[] = {
            {"4k4/9/9/9/9/9/9/9/4K4 b - 1", 31, 7},
            {"4K4/9/9/9/9/9/9/9/4k4 w - 1", 248, 224},
            {"9/9/9/9/4k4/9/9/9/K8 b - 1", 255, 255},
            {"9/9/4k4/9/4R4/9/9/9/K8 b - 1", 189, 189},
            {"4k4/9/3LGL3/9/9/9/9/9/4K4 b P 1", 0, 0},
            {"4k4/9/9/9/9/9/3lgl3/9/4K4 w p 1", 0, 0},
            {"4k4/9/9/9/4r4/9/9/9/4K4 b G 1", 31, 7},
            {"3lkl3/3p1p3/9/9/4R4/9/9/9/4K4 w G 1", 31, 7},
            {"9/9/9/9/4k4/9/4G4/9/K3R4 b - 1", 248, 248},
            {"9/9/9/9/4k4/9/4G4/9/K3R4 w - 1", 22, 4},
            {"k8/9/9/9/9/9/9/9/8K b - 1", 11, 1},
            {"k8/9/9/9/9/9/9/9/8K w - 1", 11, 1},
            {"4k4/4p4/3g1s3/9/9/9/9/9/4K4 b RB 1", 29, 5},
            {"4k4/9/9/9/4r4/9/6b2/9/4K4 b G 1", 31, 7},
            {"4k4/9/9/9/9/4B4/9/9/4K4 b P 1", 31, 7},
        };
        for (const auto& c : libertyCases)
        {
            pos_init(c.sfen);
            tester.test(std::string("GPS liberty matches cshogi: ") + c.sfen,
                        king_liberty_mask(pos, pos.side_to_move(), false) == c.raw
                        && king_liberty_mask(pos, pos.side_to_move(), true) == c.edge);
        }
        pos_init("9/9/9/9/4k4/9/9/9/K8 b RNL 1");
        auto distantEstimate = liberty_proof_estimate(pos, make_move_drop(ROOK, SQ_57, BLACK), 0, false);
        auto adjacentEstimate = liberty_proof_estimate(pos, make_move_drop(ROOK, SQ_56, BLACK), 0, false);
        auto knightEstimate = liberty_proof_estimate(pos, make_move_drop(KNIGHT, SQ_47, BLACK), 0, false);
        tester.test("GPS liberty estimate accounts for long checks and king capture",
                    distantEstimate && *distantEstimate == 2 && adjacentEstimate && *adjacentEstimate == 2);
        tester.test("GPS knight liberty estimate has minimum one", knightEstimate && *knightEstimate == 1);
        pos_init("9/9/9/9/4k4/9/9/4R4/K8 b R 1");
        auto supportedEstimate = liberty_proof_estimate(pos, make_move_drop(ROOK, SQ_56, BLACK), 0, false);
        tester.test("GPS supported checking drop adjusts king capture", supportedEstimate && *supportedEstimate == 1);
        pos_init("9/9/9/9/9/9/9/9/K8 b R 1");
        tester.test("GPS liberty estimate requires defending king",
                    !liberty_proof_estimate(pos, make_move_drop(ROOK, SQ_56, BLACK), 0, false));
        pos_init("4k4/9/9/9/9/9/4G4/9/K3R4 b - 1");
        tester.test("GPS additional effect finds rook behind direct attacker",
                    has_additional_attack(pos, SQ_56, BLACK));
        pos_init("4k4/9/9/9/9/9/4G4/9/K8 b - 1");
        tester.test("GPS additional effect needs a second piece",
                    !has_additional_attack(pos, SQ_56, BLACK));
        pos_init("4k4/9/9/9/9/9/4G4/9/K3r4 b - 1");
        tester.test("GPS additional effect requires friendly piece",
                    !has_additional_attack(pos, SQ_56, BLACK));
        pos_init("k3r4/9/4g4/9/9/9/9/9/4K4 w - 1");
        tester.test("GPS additional effect works for white",
                    has_additional_attack(pos, SQ_54, WHITE));
        pos_init("9/9/9/9/4k4/9/4G4/9/K3R4 b - 1");
        const Move goldAdvance = make_move(SQ_57, SQ_56, B_GOLD);
        const auto withShadow = liberty_proof_estimate(pos, goldAdvance, 0);
        const auto withoutShadow = liberty_proof_estimate(pos, goldAdvance, 0, false);
        tester.test("GPS liberty estimate uses additional effect",
                    withShadow && withoutShadow && *withShadow == 1 && *withoutShadow == 2);
        // cshogiのGPS将棋移植版で同じSFEN・指し手を用いて取得した値。
        struct EstimateCase {
            const char* sfen; const char* usi; int mask, liberty, proof, disproof, cost;
        };
        const EstimateCase estimateCases[] = {
            {"9/9/9/9/4k4/9/9/9/K8 b RNL 1", "R*5g", 255, 7, 7, 2, 0},
            {"9/9/9/9/4k4/9/9/9/K8 b RNL 1", "R*5f", 255, 5, 6, 1, 3},
            {"9/9/9/9/4k4/9/9/9/K8 b RNL 1", "N*4g", 255, 8, 8, 2, 0},
            {"9/9/9/9/4k4/9/9/4R4/K8 b R 1", "R*5f", 189, 4, 4, 2, 0},
            {"9/9/9/9/4k4/9/4G4/9/K3R4 b - 1", "5g5f", 248, 3, 4, 1, 4},
            {"4k4/9/9/4p4/9/9/9/9/4K4 b G 1", "G*5e", 7, 2, 3, 1, 4},
            {"4k4/9/9/4p4/9/9/4R4/9/4K4 b G 1", "G*5e", 7, 2, 2, 2, 0},
            {"4k4/9/9/4ps3/9/9/4R4/9/4K4 b G 1", "G*5e", 7, 2, 4, 1, 2},
            {"k3r4/9/9/9/4p4/4G4/9/9/4K4 b - 1", "5f5e", 1, 1, 2, 1, 0},
            {"k3r4/9/9/9/4g4/4G4/9/9/4K4 b - 1", "5f5e", 1, 1, 1, 2, 0},
            {"4K4/9/9/9/9/9/9/9/4k4 w r 1", "R*5g", 224, 3, 3, 2, 0},
            {"4k4/9/3LGL3/9/9/9/9/9/4K4 b P 1", "5c4b", 0, 1, 1, 2, 0},
        };
        for (const auto& c : estimateCases)
        {
            pos_init(c.sfen);
            const Move move = USIEngine::to_move(pos, c.usi);
            const auto mask = king_liberty_mask(pos, pos.side_to_move(), true);
            const auto liberty = move.is_ok() ? liberty_proof_estimate(pos, move, mask) : std::nullopt;
            bool matches = mask == c.mask && liberty && *liberty == std::uint32_t(c.liberty);
            if (liberty)
            {
                const auto estimate = attack_frontier_estimate(pos, move, *liberty);
                matches &= estimate.proof() == std::uint32_t(c.proof)
                        && estimate.disproof() == std::uint32_t(c.disproof)
                        && attack_proof_cost(pos, move) == std::uint32_t(c.cost);
            }
            tester.test(std::string("GPS estimate matches cshogi: ") + c.usi + " " + c.sfen, matches);
        }
        pos_init("9/9/9/9/4k4/9/9/9/K8 b R 1");
        {
            // muso004の204回目で本家が使った、持駒の優劣による未確定値の初期化。
            Hand small = HAND_ZERO, large = HAND_ZERO;
            add_hand(small, PAWN);
            large = small;
            add_hand(large, KNIGHT);
            RecordTable fromLarge(BLACK), fromSmall(BLACK);
            Record more(large, HAND_ZERO), less(small, HAND_ZERO);
            more.proof_disproof = ProofDisproof(9, 4);
            less.proof_disproof = ProofDisproof(9, 4);
            const auto board = pos.board_key();
            const bool stored = fromLarge.store(board, more) && fromSmall.store(board, less);
            const auto proofHint = fromLarge.probe(board, small, HAND_ZERO);
            const auto disproofHint = fromSmall.probe(board, large, HAND_ZERO);
            const auto exact = fromLarge.probe(board, large, HAND_ZERO);
            tester.test("GPS initial dominance uses only the appropriate unresolved value",
                        stored && proofHint.proof_disproof == ProofDisproof(9, 1)
                        && disproofHint.proof_disproof == ProofDisproof(1, 4)
                        && exact.proof_disproof == ProofDisproof(9, 4)
                        && !proofHint.proof_disproof.is_final() && !disproofHint.proof_disproof.is_final());
        }
        {
            // 通常の64手と稀な64手超の印を、通常表・固定領域表で独立に保存する。
            BoundedArena arena(65536);
            bool compactRecordValid = true;
            {
                RecordList ordinary, bounded;
                Record value;
                value.proof_disproof = ProofDisproof(7, 9);
                value.node_count = 123;
                value.tried_oracle = 37;
                value.min_pdp = 23;
                value.working_threads = 5;
                value.need_full_width = 2;
                value.false_branch = value.dag_terminal = true;
                value.pieces_type = RecordBase::PiecesType::Proof;
                add_hand(value.pieces_candidate, KNIGHT);
                value.last_to = SQ_55;
                value.last_move = make_move(SQ_56, SQ_55, B_ROOK);
                value.best_move = value.last_move;
                value.last_captured = W_PAWN;
                value.solved.set(0); value.solved.set(63); value.solved.set(64); value.solved.set(130);
                value.dag_moves.set(1); value.dag_moves.set(65);
                compactRecordValid &= ordinary.store(value) && bounded.store(value, &arena);
                value.solved.reset(); value.dag_moves.reset();
                for (const auto* table : {&ordinary, &bounded}) {
                    Record read;
                    compactRecordValid &= table->probe_exact(HAND_ZERO, HAND_ZERO, read)
                        && read.proof_disproof == ProofDisproof(7, 9) && read.node_count == 123
                        && read.tried_oracle == 37 && read.min_pdp == 23 && read.working_threads == 5
                        && read.need_full_width == 2 && read.false_branch && read.dag_terminal
                        && read.pieces_type == RecordBase::PiecesType::Proof
                        && read.pieces_candidate == value.pieces_candidate && read.best_move == value.best_move
                        && read.last_to == SQ_55 && read.last_captured == W_PAWN
                        && read.solved.test(0) && read.solved.test(63) && read.solved.test(64)
                        && read.solved.test(130) && read.dag_moves.test(1) && read.dag_moves.test(65);
                }
                value.solved.set(2); value.dag_moves.set(129);
                compactRecordValid &= ordinary.store(value) && bounded.store(value, &arena);
                for (const auto* table : {&ordinary, &bounded}) {
                    Record read;
                    compactRecordValid &= table->probe_exact(HAND_ZERO, HAND_ZERO, read)
                        && read.solved.test(2) && !read.solved.test(64) && read.dag_moves.test(129)
                        && !read.dag_moves.test(65);
                }
                value.dag_moves.reset();
                const auto beforeShrink = arena.used();
                compactRecordValid &= ordinary.store(value) && bounded.store(value, &arena);
                compactRecordValid &= arena.used() < beforeShrink;
                for (const auto* table : {&ordinary, &bounded}) {
                    Record read;
                    compactRecordValid &= table->probe_exact(HAND_ZERO, HAND_ZERO, read)
                        && read.solved.test(2) && read.dag_moves == 0;
                }
            }
            tester.test("GPS compact position records retain extended flags and release storage",
                        compactRecordValid && arena.used() == 0);
        }
        {
            // リストの中間の記録だけを64手超へ拡張し、他の手駒構成とGCに影響しないことを確認する。
            const auto exerciseExtendedList = [](BoundedArena* arena) {
                Hand pawn = HAND_ZERO, twoPawns = HAND_ZERO;
                add_hand(pawn, PAWN);
                add_hand(twoPawns, PAWN); add_hand(twoPawns, PAWN);
                Record first(HAND_ZERO, twoPawns), middle(pawn, pawn), last(twoPawns, HAND_ZERO);
                first.proof_disproof = middle.proof_disproof = last.proof_disproof = ProofDisproof(7, 9);
                first.node_count = last.node_count = 100;
                middle.node_count = 1;
                RecordList records;
                if (!records.store(first, arena) || !records.store(middle, arena) || !records.store(last, arena))
                    return false;
                middle.solved.set(130);
                middle.dag_moves.set(65);
                if (!records.store(middle, arena) || records.size() != 3)
                    return false;
                Record result;
                if (!records.probe_exact(pawn, pawn, result) || !result.solved.test(130)
                    || !result.dag_moves.test(65))
                    return false;
                RecordList moved(std::move(records));
                if (records.size() != 0 || moved.collect(10) != 1 || moved.size() != 2)
                    return false;
                return !moved.probe_exact(pawn, pawn, result)
                    && moved.probe_exact(HAND_ZERO, twoPawns, result) && result.node_count == 100
                    && moved.probe_exact(twoPawns, HAND_ZERO, result) && result.node_count == 100;
            };
            BoundedArena arena(65536);
            const bool heap = exerciseExtendedList(nullptr);
            const bool bounded = exerciseExtendedList(&arena);
            tester.test("GPS extended record replacement preserves list and collection",
                        heap && bounded && arena.used() == 0);
        }
        {
            // 拡張印を追加できない場合、既存の固定長記録を変更しない。
            BoundedArena arena(4096);
            bool preserved = false;
            {
                RecordList table;
                Record original;
                original.proof_disproof = ProofDisproof(7, 9);
                original.solved.set(2);
                if (table.store(original, &arena)) {
                    std::vector<void*> blocks;
                    while (void* block = arena.allocate(64)) blocks.push_back(block);
                    while (void* block = arena.allocate(1)) blocks.push_back(block);
                    Record replacement = original;
                    replacement.proof_disproof = ProofDisproof(8, 10);
                    replacement.solved.set(64);
                    const bool refused = !table.store(replacement, &arena);
                    Record read;
                    preserved = refused && table.probe_exact(HAND_ZERO, HAND_ZERO, read)
                             && read.proof_disproof == original.proof_disproof
                             && read.solved.test(2) && !read.solved.test(64);
                    for (void* block : blocks) arena.release(block);
                }
            }
            tester.test("GPS compact record preserves existing value on extension allocation failure",
                        preserved && arena.used() == 0);
        }
        {
            // 通常形式へ戻す領域が一時的に不足しても、印の除去は失敗しない。
            BoundedArena arena(4096);
            bool updated = false;
            {
                RecordList table;
                Record value;
                value.proof_disproof = ProofDisproof(7, 9);
                value.solved.set(130);
                if (table.store(value, &arena)) {
                    std::vector<void*> blocks;
                    while (void* block = arena.allocate(64)) blocks.push_back(block);
                    while (void* block = arena.allocate(1)) blocks.push_back(block);
                    value.solved.reset(); value.solved.set(2);
                    value.proof_disproof = ProofDisproof(8, 10);
                    Record read;
                    updated = table.store(value, &arena) && table.probe_exact(HAND_ZERO, HAND_ZERO, read)
                           && read.proof_disproof == value.proof_disproof && read.solved.test(2)
                           && !read.solved.test(130);
                    for (void* block : blocks) arena.release(block);
                }
            }
            tester.test("GPS extended record updates without shrink allocation",
                        updated && arena.used() == 0);
        }
        {
            auto previousPos = std::make_unique<Position>();
            const bool positionReady = !previousPos->set("4k4/9/9/9/4p4/4R4/9/9/4K4 b G 1").has_value();
            const auto originalSfen = previousPos->sfen();
            const auto originalKey = previousPos->key();
            BoundedArena arena(65536);
            RecordTable ordinary(BLACK), bounded(BLACK, &arena);
            bool previousMoveValid = positionReady;
            for (const auto& test : {std::pair<const char*, Piece>{"5f5e", W_PAWN},
                                     {"5f4f", NO_PIECE}, {"G*4d", NO_PIECE}})
            {
                const Move move = USIEngine::to_move(*previousPos, test.first);
                if (!move.is_ok() || !previousPos->pseudo_legal(move, true) || !previousPos->legal(move))
                {
                    previousMoveValid = false;
                    break;
                }
                previousPos->do_move(move);
                Record value(previousPos->hand_of(BLACK), previousPos->hand_of(WHITE));
                value.set_last_move(move, previousPos->captured_piece());
                previousMoveValid &= value.last_captured == test.second
                                  && ordinary.store(previousPos->board_key(), value)
                                  && bounded.store(previousPos->board_key(), value);
                const auto normal = ordinary.probe(previousPos->board_key(), previousPos->hand_of(BLACK),
                                                   previousPos->hand_of(WHITE));
                const auto limited = bounded.probe(previousPos->board_key(), previousPos->hand_of(BLACK),
                                                    previousPos->hand_of(WHITE));
                Record transferred;
                transferred.set_from(value);
                previousMoveValid &= normal.last_move == move && normal.last_captured == test.second
                                  && limited.last_move == move && limited.last_captured == test.second
                                  && transferred.last_move == Move::none() && transferred.last_captured == PIECE_NB;
                previousPos->undo_move(move);
            }
            Record unknown;
            unknown.set_last_move(Move::none(), W_PAWN);
            tester.test("GPS records preserve previous move capture metadata",
                        previousMoveValid && unknown.last_captured == PIECE_NB
                        && previousPos->key() == originalKey && previousPos->sfen() == originalSfen);
        }
        {
            auto predecessorPos = std::make_unique<Position>();
            bool predecessorValid = true, sawCapture = false, sawDrop = false, sawPromotion = false;
            std::size_t examined = 0;
            for (const char* sfen : {"4k4/9/9/9/4p4/4R4/9/9/4K4 b G 1",
                                     "k8/9/4R4/9/9/9/9/9/4K4 b G 1",
                                     "4k4/9/9/9/4+P4/4r4/9/9/K8 w g 1"})
            {
                if (predecessorPos->set(sfen).has_value())
                {
                    predecessorValid = false;
                    break;
                }
                const auto beforeBoard = predecessorPos->board_key();
                const std::array<Hand, COLOR_NB> beforeHands{predecessorPos->hand_of(BLACK),
                                                              predecessorPos->hand_of(WHITE)};
                const Color beforeTurn = predecessorPos->side_to_move();
                const auto beforeSfen = predecessorPos->sfen();
                const auto beforeKey = predecessorPos->key();
                const auto moves = MoveList<LEGAL_ALL>(*predecessorPos);
                for (Move move : moves)
                {
                    const Piece captured = predecessorPos->piece_on(move.to_sq());
                    const auto next = successor_key(beforeBoard, beforeHands, beforeTurn, move, captured);
                    predecessorPos->do_move(move);
                    predecessorValid &= next && next->board == predecessorPos->board_key()
                                     && next->stands[BLACK] == predecessorPos->hand_of(BLACK)
                                     && next->stands[WHITE] == predecessorPos->hand_of(WHITE)
                                     && next->turn == predecessorPos->side_to_move();
                    Record record(predecessorPos->hand_of(BLACK), predecessorPos->hand_of(WHITE));
                    record.set_last_move(move, predecessorPos->captured_piece());
                    sawCapture |= record.last_captured != NO_PIECE;
                    sawDrop |= move.is_drop();
                    sawPromotion |= move.is_promote();
                    const auto previous = predecessor_key(predecessorPos->board_key(), record.stands,
                                                          predecessorPos->side_to_move(), record);
                    predecessorValid &= previous && previous->board == beforeBoard
                                     && previous->stands == beforeHands && previous->turn == beforeTurn;
                    Record unknown = record;
                    unknown.last_captured = PIECE_NB;
                    predecessorValid &= !predecessor_key(predecessorPos->board_key(), record.stands,
                                                         predecessorPos->side_to_move(), unknown);
                    predecessorPos->undo_move(move);
                    predecessorValid &= predecessorPos->key() == beforeKey && predecessorPos->sfen() == beforeSfen;
                    ++examined;
                }
            }
            tester.test("GPS predecessor and successor keys match legal moves and both hands",
                        predecessorValid && examined > 100 && sawCapture && sawDrop && sawPromotion);
            {
                // 合成元は金、対象は銀を取る。同一の移動でも対象側の銀でキーを更新する。
                auto source = std::make_unique<Position>();
                auto target = std::make_unique<Position>();
                source->set("4k4/9/9/4g4/4R4/9/9/9/4K4 b - 1");
                target->set("4k4/9/9/4s4/4R4/9/9/9/4K4 b - 1");
                const Move capture = USIEngine::to_move(*target, "5e5d");
                const std::array<Hand, COLOR_NB> hands{source->hand_of(BLACK), source->hand_of(WHITE)};
                const auto synthetic = successor_key(source->board_key(), hands, BLACK, capture,
                                                     target->piece_on(capture.to_sq()));
                const bool legal = capture.is_ok() && source->pseudo_legal(capture, true) && source->legal(capture)
                                && target->pseudo_legal(capture, true) && target->legal(capture);
                if (legal) source->do_move(capture);
                tester.test("GPS synthetic successor uses target capture piece",
                            legal && synthetic && hand_count(synthetic->stands[BLACK], SILVER) == 1
                            && !hand_exists(synthetic->stands[BLACK], GOLD)
                            && hand_count(source->hand_of(BLACK), GOLD) == 1
                            && synthetic->board == (source->board_key() ^ Zobrist::psq[W_GOLD][capture.to_sq()]
                                                    ^ Zobrist::psq[W_SILVER][capture.to_sq()]));
            }
            const auto board = predecessorPos->board_key();
            const std::array<Hand, COLOR_NB> emptyHands{HAND_ZERO, HAND_ZERO};
            Record invalid;
            invalid.set_last_move(make_move(SQ_55, SQ_54, B_ROOK), W_PAWN);
            const bool missingCapture = !predecessor_key(board, emptyHands, WHITE, invalid);
            invalid.set_last_move(make_move_drop(GOLD, SQ_54, BLACK), W_PAWN);
            const bool captureOnDrop = !predecessor_key(board, emptyHands, WHITE, invalid);
            invalid.set_last_move(make_move(SQ_55, SQ_54, B_ROOK), B_PAWN);
            const bool wrongColor = !predecessor_key(board, emptyHands, WHITE, invalid);
            invalid.set_last_move(Move(make_move(SQ_55, SQ_54, B_ROOK).to_u32() | MOVE_PROMOTE), NO_PIECE);
            const bool badPromotion = !predecessor_key(board, emptyHands, WHITE, invalid);
            auto fullHands = emptyHands;
            for (int i = 0; i < PIECE_BIT_MASK[GOLD]; ++i)
                add_hand(fullHands[BLACK], GOLD);
            invalid.set_last_move(make_move_drop(GOLD, SQ_54, BLACK), NO_PIECE);
            const bool fullHand = !predecessor_key(board, fullHands, WHITE, invalid);
            tester.test("GPS predecessor key rejects inconsistent move metadata",
                        missingCapture && captureOnDrop && wrongColor && badPromotion && fullHand);
            const Move drop = make_move_drop(GOLD, SQ_54, BLACK);
            const Move rookMove = make_move(SQ_55, SQ_54, B_ROOK);
            tester.test("GPS synthetic successor rejects inconsistent move metadata",
                        !successor_key(board, emptyHands, BLACK, drop, NO_PIECE)
                        && !successor_key(board, emptyHands, BLACK, drop, W_PAWN)
                        && !successor_key(board, emptyHands, WHITE, rookMove, NO_PIECE)
                        && !successor_key(board, emptyHands, BLACK, rookMove, B_PAWN)
                        && !successor_key(board, emptyHands, BLACK, rookMove, PIECE_NB)
                        && !successor_key(board, fullHands, BLACK, rookMove, W_GOLD));
        }
        {
            auto dagPos = std::make_unique<Position>();
            bool dagValid = !dagPos->set("4k4/9/9/9/4p4/4R4/9/9/4K4 b G 1").has_value();
            const auto rootBoard = dagPos->board_key();
            const auto rootBlack = dagPos->hand_of(BLACK);
            const auto rootSfen = dagPos->sfen();
            const auto rootKey = dagPos->key();
            const Move recorded = USIEngine::to_move(*dagPos, "5f5e");
            const Move pathMove = USIEngine::to_move(*dagPos, "5f4f");
            dagValid &= recorded.is_ok() && pathMove.is_ok() && dagPos->legal(recorded) && dagPos->legal(pathMove);
            tester.test("GPS DAG predecessor comparison includes the captured piece",
                        same_dag_predecessor(recorded, W_PAWN, recorded, W_PAWN)
                        && !same_dag_predecessor(recorded, W_PAWN, recorded, W_SILVER)
                        && same_dag_predecessor(recorded, PIECE_NB, recorded, W_SILVER)
                        && !same_dag_predecessor(recorded, W_PAWN, pathMove, NO_PIECE));
            RecordTable dagRecords(BLACK);
            BoundedArena sharedDagArena(8 * 1024 * 1024);
            ConcurrentPositionRecordTable sharedDagRecords(sharedDagArena, true);
            SharedPositionRecordView sharedDagView(sharedDagRecords, BLACK);
            Record ancestor;
            std::vector<Move> ancestorMoves(66, Move::none());
            ancestorMoves[0] = pathMove;
            ancestorMoves[65] = recorded;
            std::vector<DagTraceFrame> frames(6, {HASH_KEY(0), HAND_ZERO, Move::none(), nullptr, {}});
            frames[0] = {rootBoard, rootBlack, Move::none(), &ancestor, DagMoveView::from_moves(ancestorMoves)};
            frames[1].incoming_move = pathMove;
            if (dagValid)
            {
                dagPos->do_move(recorded);
                Record intermediate(dagPos->hand_of(BLACK), dagPos->hand_of(WHITE));
                intermediate.set_last_move(recorded, dagPos->captured_piece());
                dagValid &= dagRecords.store(dagPos->board_key(), intermediate);
                dagValid &= sharedDagView.store(dagPos->board_key(), intermediate);
                const Move reply = USIEngine::to_move(*dagPos, "5a4a");
                dagValid &= reply.is_ok() && dagPos->legal(reply);
                if (dagValid)
                {
                    dagPos->do_move(reply);
                    Record terminal(dagPos->hand_of(BLACK), dagPos->hand_of(WHITE));
                    terminal.set_last_move(reply, dagPos->captured_piece());
                    const auto found = trace_dag_source(dagPos->board_key(), terminal.stands,
                                                        dagPos->side_to_move(), terminal, dagRecords, frames, 0, 2);
                    dagValid &= found == DagTraceStatus::Found && terminal.dag_terminal
                             && ancestor.dag_moves.count() == 2 && ancestor.dag_moves.test(0)
                             && ancestor.dag_moves.test(65);
                    ancestor.dag_moves.reset();
                    terminal.dag_terminal = false;
                    const auto sharedFound = trace_dag_source(dagPos->board_key(), terminal.stands,
                                                              dagPos->side_to_move(), terminal, sharedDagView,
                                                              frames, 0, 2);
                    dagValid &= sharedFound == found && terminal.dag_terminal
                             && ancestor.dag_moves.count() == 2 && ancestor.dag_moves.test(0)
                             && ancestor.dag_moves.test(65);
#if defined(GPS_DFPN_TRACE_COMPARE)
                    ancestor.dag_moves.reset();
                    terminal.dag_terminal = false;
                    std::vector<DagTraceFrame> searchFrames(frames.begin(), frames.begin() + 5);
                    std::vector<OracleDagVisit> oracleFrames(2, {HASH_KEY(0), HAND_ZERO, Move::none()});
                    const auto fromOracle = trace_oracle_dag_source(*dagPos, terminal, dagRecords,
                                                                    searchFrames, oracleFrames, 3);
                    tester.test("GPS oracle DAG trace counts oracle depth and marks search ancestor",
                                fromOracle == DagTraceStatus::Found && terminal.dag_terminal
                                && ancestor.dag_moves.count() == 2 && ancestor.dag_moves.test(0)
                                && ancestor.dag_moves.test(65));
#endif
                    ancestor.dag_moves.reset();
                    terminal.dag_terminal = false;
                    const auto capped = trace_dag_source(dagPos->board_key(), terminal.stands,
                                                         dagPos->side_to_move(), terminal, dagRecords, frames, 0, 1);
                    dagValid &= capped == DagTraceStatus::NotFound && !terminal.dag_terminal
                             && ancestor.dag_moves.count() == 0;
                    auto missing = terminal;
                    missing.last_captured = PIECE_NB;
                    const auto noMetadata = trace_dag_source(dagPos->board_key(), missing.stands,
                                                             dagPos->side_to_move(), missing, dagRecords, frames, 0, 2);
                    dagValid &= noMetadata == DagTraceStatus::MissingPredecessor && !missing.dag_terminal
                             && ancestor.dag_moves.count() == 0;
                    frames[0].record = nullptr;
                    const auto badFrame = trace_dag_source(dagPos->board_key(), terminal.stands,
                                                           dagPos->side_to_move(), terminal, dagRecords, frames, 0, 2);
                    dagValid &= badFrame == DagTraceStatus::InvalidFrame && !terminal.dag_terminal;
                    frames[0].record = &ancestor;
                    frames[1].incoming_move = Move::none();
                    const auto badPath = trace_dag_source(dagPos->board_key(), terminal.stands,
                                                          dagPos->side_to_move(), terminal, dagRecords, frames, 0, 2);
                    dagValid &= badPath == DagTraceStatus::InvalidFrame && !terminal.dag_terminal
                             && ancestor.dag_moves.count() == 0;
                    frames[1].incoming_move = pathMove;
                    frames[0].moves = {};
                    const auto missingMoves = trace_dag_source(dagPos->board_key(), terminal.stands,
                                                               dagPos->side_to_move(), terminal, dagRecords, frames, 0, 2);
                    dagValid &= missingMoves == DagTraceStatus::InvalidFrame && !terminal.dag_terminal
                             && ancestor.dag_moves.count() == 0;
                    std::vector<Move> tooManyMoves(MAX_MOVES + 1, pathMove);
                    frames[0].moves = DagMoveView::from_moves(tooManyMoves);
                    const auto oversized = trace_dag_source(dagPos->board_key(), terminal.stands,
                                                            dagPos->side_to_move(), terminal, dagRecords, frames, 0, 2);
                    dagValid &= oversized == DagTraceStatus::InvalidFrame && !terminal.dag_terminal
                             && ancestor.dag_moves.count() == 0;
                    dagPos->undo_move(reply);
                }
                dagPos->undo_move(recorded);
            }
            tester.test("GPS DAG trace follows recorded predecessors and marks both moves",
                        dagValid && dagPos->key() == rootKey && dagPos->sfen() == rootSfen);
        }
        {
            // 同じ盤面・駒総数で手駒構成の異なる二つの証明から、直前手が一致するものを優先する。
            RecordTable oracleRecords(BLACK);
            const Hand rookHand = pos.hand_of(BLACK);
            Record first(HAND_ZERO, rookHand), second(rookHand, HAND_ZERO);
            first.proof_disproof = second.proof_disproof = ProofDisproof::checkmate();
            first.set_proof_pieces(HAND_ZERO);
            second.set_proof_pieces(HAND_ZERO);
            first.last_move = make_move(SQ_55, SQ_54, W_KING);
            second.last_move = make_move(SQ_55, SQ_56, W_KING);
            first.best_move = make_move_drop(ROOK, SQ_57, BLACK);
            second.best_move = make_move_drop(ROOK, SQ_58, BLACK);
            const bool stored = oracleRecords.store(pos.board_key(), first)
                             && oracleRecords.store(pos.board_key(), second);
            const auto preferred = oracleRecords.find_proof_oracle(pos.board_key(), rookHand, HAND_ZERO,
                                                                    second.last_move);
            const auto fallback = oracleRecords.find_proof_oracle(pos.board_key(), rookHand, HAND_ZERO,
                                                                   Move::none());
            BoundedArena oracleArena(8 * 1024 * 1024);
            ConcurrentPositionRecordTable sharedOracleRecords(oracleArena, true);
            const bool sharedStored = sharedOracleRecords.store(pos.board_key(), BLACK, first)
                                   && sharedOracleRecords.store(pos.board_key(), BLACK, second);
            const auto sharedPreferred = sharedOracleRecords.find_proof_oracle(pos.board_key(), BLACK, rookHand,
                                                                                HAND_ZERO, second.last_move);
            const auto sharedFallback = sharedOracleRecords.find_proof_oracle(pos.board_key(), BLACK, rookHand,
                                                                               HAND_ZERO, Move::none());
            tester.test("GPS proof oracle prefers matching previous move",
                        stored && preferred.best_move == second.best_move && fallback.best_move == first.best_move
                        && sharedStored && sharedPreferred.best_move == preferred.best_move
                        && sharedFallback.best_move == fallback.best_move);
        }
        {
            RecordTable saturatedRecords(BLACK);
            Record saturated(pos.hand_of(BLACK), pos.hand_of(WHITE));
            constexpr auto maxCount = std::numeric_limits<std::uint32_t>::max();
            saturated.node_count = maxCount - 1;
            const bool initialStored = saturatedRecords.store(pos.board_key(), saturated);
            const auto atMaximum = saturatedRecords.probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
            const bool maximumStored = saturatedRecords.store(pos.board_key(), atMaximum);
            const auto stillMaximum = saturatedRecords.probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
            const bool retained = saturatedRecords.store(pos.board_key(), stillMaximum)
                               && saturatedRecords.collect(10) == 0;
            tester.test("GPS unknown record node count saturates and survives collection",
                        initialStored && maximumStored && atMaximum.node_count == maxCount
                        && stillMaximum.proof_disproof == ProofDisproof::unknown()
                        && stillMaximum.node_count == maxCount && retained);
        }
        RecordTable gpsRecords(BLACK);
        PathTable gpsPaths(BLACK);
        const Move checkingDrop = make_move_drop(ROOK, SQ_57, BLACK);
        {
            const PathEncoding first(BLACK);
            auto second = first;
            second.push(checkingDrop);
            const auto exerciseTwins = [&](BoundedArena* arena) {
                TwinList source;
                if (!source.empty() || !source.push_front(first, arena) || !source.push_front(second, arena)
                    || source.size() != 2 || !source.contains(first) || !source.contains(second))
                    return false;
                TwinList moved(std::move(source));
                if (!source.empty() || moved.size() != 2 || !moved.contains(first) || !moved.contains(second))
                    return false;
                moved.clear();
                return moved.empty() && moved.size() == 0;
            };
            BoundedArena twinArena(4096);
            const bool heapTwins = exerciseTwins(nullptr);
            const bool boundedTwins = exerciseTwins(&twinArena) && twinArena.used() == 0;
            BoundedArena smallArena(BoundedArena::minimum_capacity());
            TwinList limited;
            const bool firstAdded = limited.push_front(first, &smallArena);
            const bool secondRejected = !limited.push_front(second, &smallArena);
            const bool retained = limited.size() == 1 && limited.contains(first) && !limited.contains(second);
            limited.clear();
            tester.test("GPS twin lists preserve entries, ownership and allocation failure",
                        heapTwins && boundedTwins && firstAdded && secondRejected && retained
                        && smallArena.used() == 0);
            TwinList mixed;
            const bool mixedAdded = mixed.push_front(first) && mixed.push_front(second, &twinArena);
            const bool mixedFound = mixed.size() == 2 && mixed.contains(first) && mixed.contains(second);
            mixed.clear();
            tester.test("GPS twin list releases mixed allocation sources",
                        mixedAdded && mixedFound && mixed.empty() && twinArena.used() == 0);
            PathTable table(BLACK, &twinArena);
            LoopToDominance loop;
            auto& record = table.allocate(pos.board_key(), pos.hand_of(BLACK), 0, loop);
            const bool added = table.add_twin(record, first) && table.add_twin(record, second);
            bool kept;
            {
                VisitLock visit(record);
                kept = table.collect() == 0 && table.twin_count() == 2 && record.twins.contains(first);
            }
            const bool collected = table.collect() == 1 && table.size() == 0 && table.twin_count() == 0;
            tester.test("GPS path collection retains active twins and frees removed twins",
                        added && kept && collected && twinArena.used() == 0);
        }
        const auto rootSfen = pos.sfen();
        const auto rootKey = pos.key();
        {
            const auto generated = generate_check_moves(pos);
            const auto original = generated.moves;
            auto reversed = original;
            std::reverse(reversed.begin(), reversed.end());
            RecordTable emptyRecords(BLACK);
            PathTable emptyPaths(BLACK);
            const PathEncoding path(BLACK);
            const auto ordered = prepare_attack_node(pos, emptyRecords, emptyPaths, path, false, &reversed, &generated);
            const auto nativeOrder = prepare_attack_node(pos, emptyRecords, emptyPaths, path, true, nullptr, &generated);
            const auto regenerated = prepare_attack_node(pos, emptyRecords, emptyPaths, path, true);
            bool same = ordered.status == AttackNodeStatus::Ready && ordered.children.size() == reversed.size()
                     && nativeOrder.status == regenerated.status
                     && nativeOrder.children.size() == regenerated.children.size();
            for (std::size_t i = 0; same && i < reversed.size(); ++i)
                same = ordered.children[i].move == reversed[i];
            for (std::size_t i = 0; same && i < nativeOrder.children.size(); ++i)
                same = nativeOrder.children[i].move == regenerated.children[i].move;
            tester.test("GPS attack node preserves generated and reordered moves",
                        same && generated.moves == original && pos.key() == rootKey && pos.sfen() == rootSfen);
        }
        {
            const auto checks = generate_check_moves(pos);
            bool same = !checks.moves.empty();
            for (const Move move : checks.moves)
            {
                pos.do_move(move);
                const auto childSfen = pos.sfen();
                const auto childKey = pos.key();
                const auto checkers = pos.checkers();
                pos.undo_move(move);
                pos.do_move(move, true);
                same &= bool(checkers) && pos.sfen() == childSfen && pos.key() == childKey
                     && pos.checkers() == checkers;
                pos.undo_move(move);
            }
            tester.test("GPS known-check move preserves child state",
                        same && pos.key() == rootKey && pos.sfen() == rootSfen);
        }
        {
            ChildMask solved, retried;
            solved.set(1); solved.set(65);
            const bool retry = retry_after_solved_progress(65, 1, solved, retried);
            const bool noSecondRetry = !retry_after_solved_progress(65, 0, solved, retried);
            const bool noProgress = !retry_after_solved_progress(3, 2, solved, retried);
            const bool outOfRange = !retry_after_solved_progress(MAX_MOVES, 0, solved, retried);
            tester.test("GPS retries a child with solved progress at most once",
                        retry && noSecondRetry && noProgress && outOfRange && retried.test(65) && !retried.test(3));
        }
        {
            ChildMask retried;
            const bool retry = retry_after_full_width_progress(65, 0, 1, retried);
            const bool noSecondRetry = !retry_after_full_width_progress(65, 0, 1, retried);
            const bool noProgress = !retry_after_full_width_progress(3, 1, 1, retried);
            const bool outOfRange = !retry_after_full_width_progress(MAX_MOVES, 0, 1, retried);
            tester.test("GPS retries a child with full-width progress at most once",
                        retry && noSecondRetry && noProgress && outOfRange && retried.test(65) && !retried.test(3));
        }
        const auto firstChild = probe_attack_child(pos, checkingDrop, gpsRecords, gpsPaths);
        const auto keyOnlyChild = probe_child_without_move(pos, checkingDrop, gpsRecords);
        RecordTable collisionRecords(BLACK);
        pos.do_move(checkingDrop);
        Record wrongTurnRecord(pos.hand_of(BLACK), pos.hand_of(WHITE));
        wrongTurnRecord.best_move = checkingDrop;
        wrongTurnRecord.proof_disproof = ProofDisproof::no_checkmate();
        const bool collisionStored = collisionRecords.store(pos.board_key(), wrongTurnRecord);
        pos.undo_move(checkingDrop);
        const auto collisionProbe = probe_child_without_move(pos, checkingDrop, collisionRecords);
        const auto collisionChild = probe_attack_child(pos, checkingDrop, collisionRecords, gpsPaths);
        tester.test("GPS child key lookup retains collision move validation",
                    keyOnlyChild && firstChild && collisionStored && collisionProbe
                    && collisionProbe->record.best_move == checkingDrop && collisionChild
                    && collisionChild->record.proof_disproof == firstChild->record.proof_disproof
                    && pos.key() == rootKey && pos.sfen() == rootSfen);
        std::optional<std::uint8_t> cachedLiberty;
        const auto cachedChild = probe_attack_child(pos, checkingDrop, gpsRecords, gpsPaths, &cachedLiberty);
        const Move nextCheck = make_move_drop(ROOK, SQ_56, BLACK);
        const auto nextChild = probe_attack_child(pos, nextCheck, gpsRecords, gpsPaths);
        const auto nextCachedChild = probe_attack_child(pos, nextCheck, gpsRecords, gpsPaths, &cachedLiberty);
        tester.test("GPS child probe initializes frontier and restores position",
                    firstChild && firstChild->record.proof_disproof == ProofDisproof(7, 2)
                    && !firstChild->path && pos.key() == rootKey && pos.sfen() == rootSfen);
        tester.test("GPS child probe reuses parent liberty mask",
                    cachedChild && firstChild && cachedLiberty
                    && *cachedLiberty == king_liberty_mask(pos, BLACK, true)
                    && cachedChild->record.proof_disproof == firstChild->record.proof_disproof
                    && cachedChild->proof_cost == firstChild->proof_cost && nextChild && nextCachedChild
                    && nextCachedChild->record.proof_disproof == nextChild->record.proof_disproof
                    && nextCachedChild->proof_cost == nextChild->proof_cost && pos.key() == rootKey);
        pos.do_move(checkingDrop);
        Record savedChild(pos.hand_of(BLACK), pos.hand_of(WHITE));
        savedChild.proof_disproof = ProofDisproof::no_checkmate();
        savedChild.set_disproof_pieces(HAND_ZERO);
        gpsRecords.store(pos.board_key(), savedChild);
        LoopToDominance gpsLoop;
        auto& savedPath = gpsPaths.allocate(pos.board_key(), pos.hand_of(BLACK), 1, gpsLoop);
        pos.undo_move(checkingDrop);
        const auto knownChild = probe_attack_child(pos, checkingDrop, gpsRecords, gpsPaths);
        BoundedArena sharedChildArena(8 * 1024 * 1024);
        ConcurrentPositionRecordTable sharedChildRecords(sharedChildArena, true);
        pos.do_move(checkingDrop);
        const bool storedSharedChild = sharedChildRecords.store(pos.board_key(), BLACK, savedChild);
        pos.undo_move(checkingDrop);
        const SharedPositionRecordView sharedChildView(sharedChildRecords, BLACK);
        const auto sharedChild = probe_attack_child(pos, checkingDrop, sharedChildView, gpsPaths);
        const PathEncoding attackRootPath(BLACK);
        const auto ordinaryAttackNode = prepare_attack_node(pos, gpsRecords, gpsPaths, attackRootPath);
        const auto sharedAttackNode = prepare_attack_node(pos, sharedChildView, gpsPaths, attackRootPath);
        bool sameAttackChildren = ordinaryAttackNode.status == sharedAttackNode.status
                               && ordinaryAttackNode.children.size() == sharedAttackNode.children.size();
        for (std::size_t i = 0; sameAttackChildren && i < ordinaryAttackNode.children.size(); ++i)
            sameAttackChildren = ordinaryAttackNode.children[i].move == sharedAttackNode.children[i].move
              && ordinaryAttackNode.children[i].state.record.proof_disproof
                   == sharedAttackNode.children[i].state.record.proof_disproof
              && ordinaryAttackNode.children[i].state.path == sharedAttackNode.children[i].state.path;
        std::optional<std::uint8_t> unusedLiberty;
        const auto knownCachedChild = probe_attack_child(pos, checkingDrop, gpsRecords, gpsPaths, &unusedLiberty);
        tester.test("GPS child probe preserves table result and path",
                    knownChild && knownChild->record.proof_disproof == ProofDisproof::no_checkmate()
                    && storedSharedChild && sharedChild
                    && sameAttackChildren
                    && sharedChild->record.proof_disproof == knownChild->record.proof_disproof
                    && sharedChild->path == knownChild->path
                    && knownChild->path == &savedPath && knownCachedChild && !unusedLiberty
                    && knownCachedChild->record.proof_disproof == knownChild->record.proof_disproof
                    && pos.key() == rootKey && pos.sfen() == rootSfen);
        {
            HistorySearchContext historyRecords(1, 2);
            const std::vector<ExactHistoryPosition> rootHistory{ExactHistoryPosition(pos)};
            const auto historyReady = historyRecords.start(pos, rootHistory, BLACK, 0, 1);
            const auto unknownHistory = probe_history_attack_child(pos, checkingDrop, 4, historyRecords);
            const PathEncoding historyPath(BLACK);
            auto initialExpansion = prepare_attack_node(pos, gpsRecords, gpsPaths, historyPath, false, nullptr,
                                                        nullptr, &historyRecords, 5);
            const auto initialMove = std::find_if(initialExpansion.children.begin(), initialExpansion.children.end(),
                                                  [&](const auto& child) { return child.move == checkingDrop; });
            const auto initialIndex = std::size_t(initialMove - initialExpansion.children.begin());
            const auto missingUpdate = update_history_attack_child(pos, initialExpansion, initialIndex, historyRecords);
            auto fallbackExpansion = initialExpansion;
            const auto fallbackUpdate = update_history_attack_child(pos, fallbackExpansion, initialIndex, historyRecords, &savedChild);
            const bool fallbackUsed = fallbackUpdate == ChildUpdateStatus::Continue
                && fallbackExpansion.record.solved.test(initialIndex)
                && fallbackExpansion.children[initialIndex].state.record.proof_disproof == ProofDisproof::no_checkmate();
            bool stored = false;
            const auto visit = historyRecords.visit_child(pos, checkingDrop, [&](HistoryStatus status) {
                if (status == HistoryStatus::Ready)
                    stored = historyRecords.store(pos, 4, checkingDrop, NO_PIECE, savedChild);
            });
            const auto knownHistory = probe_history_attack_child(pos, checkingDrop, 4, historyRecords);
            const auto genericProbe = historyRecords.probe_child(pos, checkingDrop, 4, NO_PIECE);
            const auto checkingProbe = historyRecords.probe_child<true>(pos, checkingDrop, 4, NO_PIECE);
            tester.test("GPS known checking child matches generic history probe",
                        pos.gives_check(checkingDrop) && genericProbe.status == HistoryStatus::Ready
                        && checkingProbe.status == genericProbe.status && checkingProbe.found == genericProbe.found
                        && checkingProbe.found && checkingProbe.fourfold == genericProbe.fourfold
                        && checkingProbe.working == genericProbe.working
                        && checkingProbe.record.proof_disproof == genericProbe.record.proof_disproof
                        && checkingProbe.record.stands == genericProbe.record.stands
                        && pos.sfen() == rootSfen && pos.key() == rootKey);
            Record staleAttack = savedChild; staleAttack.proof_disproof = ProofDisproof(3, 4);
            const auto updatedChild = update_history_attack_child(pos, initialExpansion, initialIndex, historyRecords, &staleAttack);
            const auto repeatedUpdate = update_history_attack_child(pos, initialExpansion, initialIndex, historyRecords);
            const auto otherHistoryDepth = probe_history_attack_child(pos, checkingDrop, 3, historyRecords);
            HistorySearchContext noPath(0, 0);
            const auto noPathReady = noPath.start(pos, rootHistory, BLACK, 0, 0);
            const auto limited = probe_history_attack_child(pos, checkingDrop, 4, noPath);
            const auto expanded = prepare_attack_node(pos, gpsRecords, gpsPaths, historyPath, false, nullptr, nullptr,
                                                      &historyRecords, 5);
            const auto limitedExpansion = prepare_attack_node(pos, gpsRecords, gpsPaths, historyPath, false, nullptr,
                                                               nullptr, &noPath, 5);
            const auto zeroDepth = prepare_attack_node(pos, gpsRecords, gpsPaths, historyPath, false, nullptr,
                                                       nullptr, &historyRecords, 0);
            const auto foundMove = std::find_if(expanded.children.begin(), expanded.children.end(),
                                               [&](const auto& child) { return child.move == checkingDrop; });
            tester.test("GPS attack child probes records under exact history",
                        historyReady == HistoryStatus::Ready && unknownHistory.status == HistoryStatus::Ready
                        && !unknownHistory.found && unknownHistory.child && firstChild
                        && unknownHistory.child->record.proof_disproof == firstChild->record.proof_disproof
                        && unknownHistory.child->proof_cost == firstChild->proof_cost
                        && initialExpansion.status == AttackNodeStatus::Ready
                        && initialMove != initialExpansion.children.end()
                        && missingUpdate == ChildUpdateStatus::Unsupported && fallbackUsed && updatedChild == ChildUpdateStatus::Continue
                        && repeatedUpdate == ChildUpdateStatus::Unsupported && initialExpansion.record.solved.test(initialIndex)
                        && initialMove->state.record.proof_disproof == ProofDisproof::no_checkmate()
                        && visit == HistoryStatus::Ready && stored && knownHistory.found && knownHistory.child
                        && knownHistory.child->record.proof_disproof == ProofDisproof::no_checkmate()
                        && !knownHistory.child->path && otherHistoryDepth.child && !otherHistoryDepth.found
                        && otherHistoryDepth.child->record.proof_disproof == firstChild->record.proof_disproof
                        && noPathReady == HistoryStatus::Ready && limited.status == HistoryStatus::PathLimit
                        && !limited.child && expanded.status == AttackNodeStatus::Ready
                        && foundMove != expanded.children.end()
                        && foundMove->state.record.proof_disproof == ProofDisproof::no_checkmate()
                        && limitedExpansion.status == AttackNodeStatus::Unsupported
                        && !save_history_attack_node(pos, noPath, limitedExpansion)
                        && zeroDepth.status == AttackNodeStatus::Final
                        && zeroDepth.record.proof_disproof == ProofDisproof::no_checkmate()
                        && zeroDepth.record.pieces_type == RecordBase::PiecesType::Disproof
                        && pos.sfen() == rootSfen && pos.key() == rootKey);
        }
        const PathEncoding rootPath(BLACK);
        {
            PathTable distancePaths(BLACK);
            NodeVisit visit(distancePaths, pos.board_key(), pos.hand_of(BLACK), 4);
            bool distanceValid = visit.status() == NodeVisitStatus::Ready && visit.path_record().distance == 4;
            distanceValid = distanceValid && visit.child_distance() == 5;
            visit.update_distance(8);
            distanceValid = distanceValid && visit.path_record().distance == 4;
            visit.update_distance(3);
            distanceValid = distanceValid && visit.path_record().distance == 2 && visit.child_distance() == 3;
            visit.update_distance(0);
            distanceValid = distanceValid && visit.path_record().distance == -1 && visit.child_distance() == 0;
            tester.test("GPS path distance moves upward from child distances", distanceValid);
        }
        auto fixedChecks = generate_check_moves(pos).moves;
        auto reversedChecks = fixedChecks;
        std::reverse(reversedChecks.begin(), reversedChecks.end());
        RecordTable reorderedRecords(BLACK);
        Record fixedRecord(pos.hand_of(BLACK), pos.hand_of(WHITE));
        fixedRecord.solved.set(0);
        fixedRecord.dag_moves.set(1);
        reorderedRecords.store(pos.board_key(), fixedRecord);
        const auto reorderedNode = prepare_attack_node(pos, reorderedRecords, gpsPaths, rootPath, false, &reversedChecks);
        const auto tableRecord = reorderedNode.record_for_table();
        const auto lastIndex = reversedChecks.size() - 1;
        tester.test("GPS attack node maps stored child flags to reordered moves",
                    fixedChecks.size() > 1 && reorderedNode.status == AttackNodeStatus::Ready
                    && reorderedNode.children[lastIndex].move == fixedChecks[0]
                    && reorderedNode.children[lastIndex].skipped && reorderedNode.record.solved.test(lastIndex)
                    && reorderedNode.record.dag_moves.test(lastIndex - 1)
                    && tableRecord && tableRecord->solved.test(0) && tableRecord->solved.count() == 1
                    && tableRecord->dag_moves.test(1) && tableRecord->dag_moves.count() == 1
                    && pos.key() == rootKey && pos.sfen() == rootSfen);
        {
            const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(pos)};
            HistorySearchContext context(2, 2), otherContext(2, 2);
            const auto ready = context.start(pos, history, BLACK, 0, 1);
            const auto otherReady = otherContext.start(pos, history, BLACK, 0, 1);
            auto node = prepare_attack_node(pos, gpsRecords, gpsPaths, rootPath, false, &reversedChecks,
                                            nullptr, &context, 5);
            bool saved = false, canonical = false, parentRestored = false;
            const auto rootToken = context.path_token();
            HistoryNodeStamp childStamp;
            if (node.status == AttackNodeStatus::Ready && !node.children.empty())
            {
                node.record.solved.set(0);
                saved = save_history_attack_node(pos, context, node);
                Record read;
                canonical = context.probe(pos, 5, Move::none(), PIECE_NB, read)
                         && read.solved.test(reversedChecks.size() - 1) && read.solved.count() == 1;
                const auto childVisit = context.visit_child(pos, checkingDrop, [&](HistoryStatus status) {
                    childStamp = {&context, context.path_token(), 4, checkingDrop, NO_PIECE};
                    parentRestored = status == HistoryStatus::Ready && context.path_token() != rootToken
                                  && !save_history_attack_node(pos, context, node);
                });
                parentRestored &= childVisit == HistoryStatus::Ready && context.path_token() == rootToken
                               && save_history_attack_node(pos, context, node);
                bool oldChildRejected = false;
                const auto revisit = context.visit_child(pos, checkingDrop, [&](HistoryStatus status) {
                    oldChildRejected = status == HistoryStatus::Ready && !childStamp.matches(pos, context);
                });
                parentRestored &= revisit == HistoryStatus::Ready && oldChildRejected && context.path_token() == rootToken;
            }
            const bool otherRejected = !save_history_attack_node(pos, otherContext, node);
            const auto restarted = context.start(pos, history, BLACK, 0, 1);
            const bool staleRejected = context.path_token() != rootToken && !save_history_attack_node(pos, context, node);
            tester.test("GPS history attack record saves fixed order for the same path only",
                        ready == HistoryStatus::Ready && otherReady == HistoryStatus::Ready && saved && canonical
                        && parentRestored && otherRejected && restarted == HistoryStatus::Ready && staleRejected
                        && pos.sfen() == rootSfen);
        }
        reversedChecks.pop_back();
        const auto invalidOrder = prepare_attack_node(pos, reorderedRecords, gpsPaths, rootPath, false, &reversedChecks);
        tester.test("GPS attack node rejects a changed move set", invalidOrder.status == AttackNodeStatus::Unsupported);
        pos_init("9/9/9/9/9/5k3/9/4GG3/8K b - 1");
        const auto swapSfen = pos.sfen();
        const auto swapKey = pos.key();
        auto swapNumbers = OslPieceNumbers::from_position(pos);
        const int initialGold4 = swapNumbers ? swapNumbers->number_at(SQ_48) : -1;
        const int initialGold5 = swapNumbers ? swapNumbers->number_at(SQ_58) : -1;
        auto firstOrder = generate_check_moves(pos).moves;
        const bool firstOrdered = swapNumbers && order_osl_generated_checks(pos, *swapNumbers, firstOrder);
        RecordTable swapRecords(BLACK);
        PathTable swapPaths(BLACK);
        auto firstNode = prepare_attack_node(pos, swapRecords, swapPaths, rootPath, false, &firstOrder);
        bool swapValid = firstOrdered && firstNode.status == AttackNodeStatus::Ready && !firstNode.children.empty();
        Move marked = Move::none();
        if (swapValid)
        {
            marked = firstNode.children[0].move;
            firstNode.record.solved.set(0);
            firstNode.record.dag_moves.set(0);
            const auto fixed = firstNode.record_for_table();
            swapValid = fixed && swapRecords.store(pos.board_key(), *fixed);
        }
        std::vector<Move> swapMoves;
        std::vector<OslPieceNumbers::Undo> swapUndos;
        for (const std::string token : {"4h5g", "4f3e", "5h4h", "3e3f", "5g5h", "3f4f"})
        {
            const Move move = USIEngine::to_move(pos, token);
            if (!swapValid || !move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move))
            {
                swapValid = false;
                break;
            }
            const auto undo = swapNumbers->apply(move);
            if (!undo)
            {
                swapValid = false;
                break;
            }
            pos.do_move(move);
            swapMoves.push_back(move);
            swapUndos.push_back(*undo);
        }
        auto secondOrder = generate_check_moves(pos).moves;
        const bool secondOrdered = swapValid && order_osl_generated_checks(pos, *swapNumbers, secondOrder);
        auto secondNode = prepare_attack_node(pos, swapRecords, swapPaths, rootPath, false, &secondOrder);
        const auto markedChild = std::find_if(secondNode.children.begin(), secondNode.children.end(),
                                              [marked](const auto& child) { return child.move == marked; });
        swapValid = secondOrdered && pos.key() == swapKey && firstOrder != secondOrder
                 && swapNumbers->number_at(SQ_48) == initialGold5 && swapNumbers->number_at(SQ_58) == initialGold4
                 && secondNode.status == AttackNodeStatus::Ready && markedChild != secondNode.children.end()
                 && markedChild != secondNode.children.begin() && markedChild->skipped
                 && secondNode.record.dag_moves.test(std::size_t(markedChild - secondNode.children.begin()));
        while (!swapMoves.empty())
        {
            pos.undo_move(swapMoves.back());
            swapNumbers->undo(swapUndos.back());
            swapMoves.pop_back();
            swapUndos.pop_back();
        }
        tester.test("GPS attack record follows swapped piece numbers on a transposition",
                    swapValid && pos.key() == swapKey && pos.sfen() == swapSfen
                    && swapNumbers->number_at(SQ_48) == initialGold4 && swapNumbers->number_at(SQ_58) == initialGold5);
        pos_init(rootSfen);
        const auto attackNode = prepare_attack_node(pos, gpsRecords, gpsPaths, rootPath);
        tester.test("GPS attack node collects known no-mate child",
                    attackNode.status == AttackNodeStatus::Ready && attackNode.record.solved != 0
                    && !attackNode.children.empty() && pos.key() == rootKey && pos.sfen() == rootSfen);
        const auto cachedAttackMoves = generate_check_moves(pos);
        const auto uncachedSortedAttack = prepare_attack_node(pos, gpsRecords, gpsPaths, rootPath, true);
        const auto cachedSortedAttack = prepare_attack_node(pos, gpsRecords, gpsPaths, rootPath, true, nullptr, &cachedAttackMoves);
        bool sameAttackMoves = uncachedSortedAttack.children.size() == cachedSortedAttack.children.size();
        for (std::size_t i = 0; sameAttackMoves && i < uncachedSortedAttack.children.size(); ++i)
            sameAttackMoves = uncachedSortedAttack.children[i].move == cachedSortedAttack.children[i].move
                           && uncachedSortedAttack.children[i].skipped == cachedSortedAttack.children[i].skipped;
        tester.test("GPS attack node reuses generated moves with OSL ordering",
                    sameAttackMoves && uncachedSortedAttack.status == cachedSortedAttack.status
                    && pos.key() == rootKey && pos.sfen() == rootSfen);
        auto updateAttack = prepare_attack_node(pos, RecordTable(BLACK), gpsPaths, rootPath);
        const auto attackIt = std::find_if(updateAttack.children.begin(), updateAttack.children.end(),
                                           [&](const auto& c) { return c.move == checkingDrop; });
        const auto attackIndex = std::size_t(std::distance(updateAttack.children.begin(), attackIt));
        Record returnedMate = attackIt->state.record;
        returnedMate.proof_disproof = ProofDisproof::no_escape();
        returnedMate.set_proof_pieces(HAND_ZERO);
        tester.test("GPS attack child update propagates mate",
                    update_attack_child(pos, updateAttack, attackIndex, returnedMate, &savedPath)
                        == ChildUpdateStatus::Final
                    && updateAttack.record.best_move == checkingDrop
                    && updateAttack.record.proof_disproof == ProofDisproof::no_escape());
        auto loopAttack = prepare_attack_node(pos, RecordTable(BLACK), gpsPaths, rootPath);
        Record returnedLoop = loopAttack.children[attackIndex].state.record;
        returnedLoop.proof_disproof = ProofDisproof::loop_detection();
        tester.test("GPS attack child update keeps loop local",
                    update_attack_child(pos, loopAttack, attackIndex, returnedLoop, &savedPath)
                        == ChildUpdateStatus::Continue
                    && loopAttack.children[attackIndex].state.record.proof_disproof.is_loop_detection()
                    && !loopAttack.record.solved.test(attackIndex));
        // 反証済みの王手と、手順依存で循環した王手を別々に記録する。
        bool attackRevisitValid = fixedChecks.size() >= 2;
        if (attackRevisitValid)
        {
            RecordTable revisitRecords(BLACK);
            PathTable revisitPaths(BLACK);
            auto first = prepare_attack_node(pos, revisitRecords, revisitPaths, rootPath);
            const auto last = fixedChecks.size() - 1;
            attackRevisitValid = first.status == AttackNodeStatus::Ready && first.children.size() == fixedChecks.size();
            if (attackRevisitValid)
            {
                Record disproved = first.children[0].state.record;
                disproved.proof_disproof = ProofDisproof::no_checkmate();
                disproved.set_disproof_pieces(HAND_ZERO);
                Record loop = first.children[last].state.record;
                loop.proof_disproof = ProofDisproof::loop_detection();
                attackRevisitValid = update_attack_child(pos, first, 0, disproved, nullptr) == ChildUpdateStatus::Continue
                                  && update_attack_child(pos, first, last, loop, nullptr) == ChildUpdateStatus::Continue;
                const auto stored = first.record_for_table();
                attackRevisitValid = attackRevisitValid && stored && revisitRecords.store(pos.board_key(), *stored);
                PathEncoding childPath = rootPath;
                childPath.push(fixedChecks[last]);
                pos.do_move(fixedChecks[last]);
                {
                    NodeVisit visit(revisitPaths, pos.board_key(), pos.hand_of(BLACK), 1);
                    Record child(pos.hand_of(BLACK), pos.hand_of(WHITE));
                    attackRevisitValid = attackRevisitValid && visit.status() == NodeVisitStatus::Ready
                                      && visit.remember_loop(childPath, child);
                }
                pos.undo_move(fixedChecks[last]);
                PathEncoding otherPath(BLACK);
                otherPath.push(make_move_drop(ROOK, SQ_57, BLACK));
                otherPath.push(make_move(SQ_55, SQ_54, W_KING));
                auto reverseOrder = fixedChecks;
                std::reverse(reverseOrder.begin(), reverseOrder.end());
                const auto samePath = prepare_attack_node(pos, revisitRecords, revisitPaths, rootPath);
                const auto other = prepare_attack_node(pos, revisitRecords, revisitPaths, otherPath, false, &reverseOrder);
                const auto marked = std::find_if(other.children.begin(), other.children.end(),
                  [&](const auto& c) { return c.move == fixedChecks[0]; });
                const auto retried = std::find_if(other.children.begin(), other.children.end(),
                  [&](const auto& c) { return c.move == fixedChecks[last]; });
                attackRevisitValid = attackRevisitValid && samePath.status == AttackNodeStatus::Ready
                                  && samePath.children[last].state.record.proof_disproof.is_loop_detection()
                                  && other.status == AttackNodeStatus::Ready
                                  && other.record.proof_disproof == ProofDisproof::unknown()
                                  && other.record.solved.count() == 1
                                  && marked != other.children.end() && marked->skipped
                                  && retried != other.children.end() && !retried->skipped
                                  && !retried->state.record.proof_disproof.is_loop_detection();
            }
        }
        tester.test("GPS attack loop preserves disproved moves across different paths and order",
                    attackRevisitValid && pos.key() == rootKey && pos.sfen() == rootSfen);
        AttackNode pawnFoulNode;
        add_hand(pawnFoulNode.record.stands[BLACK], PAWN);
        const Move pawnFoulMove = make_move_drop(PAWN, SQ_52, BLACK);
        pawnFoulNode.children.push_back({pawnFoulMove, {}, false});
        Record pawnFoulChild;
        pawnFoulChild.proof_disproof = ProofDisproof::no_escape();
        pawnFoulChild.set_proof_pieces(HAND_ZERO);
        tester.test("GPS attack child update separates pawn-drop foul",
                    update_attack_child(pos, pawnFoulNode, 0, pawnFoulChild, nullptr)
                        == ChildUpdateStatus::Continue
                    && pawnFoulNode.children[0].state.pawn_foul
                    && pawnFoulNode.children[0].state.record.proof_disproof == ProofDisproof::pawn_checkmate()
                    && pawnFoulNode.record.solved == 1 && pawnFoulNode.record.pieces_candidate == HAND_ZERO);
        const auto attackIteration = select_attack_iteration(pos, attackNode, rootPath,
                                                             ProofDisproof(1000, 1000), 1, 0, 10000, true);
        tester.test("GPS attack iteration selects child and threshold",
                    attackIteration.status == AttackIterationStatus::Descend
                    && attackIteration.selected && attackIteration.child_threshold
                    && !attackNode.record.solved.test(*attackIteration.selected)
                    && attackIteration.minimum > 0 && attackIteration.disproof_sum > 0
                    && attackIteration.max_child_distance == 1);
        AttackNode frontierNode;
        AttackChild frontierChild;
        frontierChild.record.proof_disproof = ProofDisproof(1, 2);
        frontierNode.children.push_back({checkingDrop, frontierChild, false});
        frontierChild.record.proof_disproof = ProofDisproof(5, 2);
        frontierNode.children.push_back({checkingDrop, frontierChild, false});
        frontierChild.record.proof_disproof = ProofDisproof(99, 2);
        frontierNode.children.push_back({checkingDrop, frontierChild, true});
        frontierNode.children.push_back({checkingDrop, frontierChild, false, true});
        frontierChild.record.node_count = 1;
        frontierNode.children.push_back({checkingDrop, frontierChild, false});
        frontierChild.record.node_count = 0;
        frontierChild.record.proof_disproof = ProofDisproof::checkmate();
        frontierNode.children.push_back({checkingDrop, frontierChild, false});
        const auto frontierAverage = attack_frontier_proof_average(frontierNode);
        frontierNode.children.clear();
        tester.test("GPS attack frontier average excludes resolved and unavailable children",
                    frontierAverage == 3 && attack_frontier_proof_average(frontierNode) == 1);
        // 回収後に子の手順記録がなくなっても、距離は未取得の子として集計する。
        AttackNode collectedLoopNode;
        AttackChild collectedLoopChild;
        collectedLoopChild.record.proof_disproof = ProofDisproof::loop_detection();
        collectedLoopNode.children.push_back({checkingDrop, collectedLoopChild, false});
        const auto collectedLoop = select_attack_iteration(pos, collectedLoopNode, rootPath,
                                                            ProofDisproof(1000, 1000), 1, 0, 10000, false, 4);
        tester.test("GPS attack iteration handles a collected loop path distance",
                    collectedLoop.status == AttackIterationStatus::Threshold
                    && collectedLoop.max_child_distance == 5);
        const auto limitedIteration = select_attack_iteration(pos, attackNode, rootPath,
                                                              ProofDisproof(1000, 1000), 1, 0, 1, true);
        tester.test("GPS attack iteration respects node limit", limitedIteration.status == AttackIterationStatus::NodeLimit);
        AttackNode manyAttack;
        AttackChild remainingAttack;
        remainingAttack.record.proof_disproof = ProofDisproof(2, 3);
        for (std::size_t i = 0; i < 65; ++i)
        {
            manyAttack.children.push_back({checkingDrop, remainingAttack, false});
            if (i < 64)
                manyAttack.record.solved.set(i);
        }
        manyAttack.record.dag_moves.set(64);
        const auto largeAttack = select_attack_iteration(pos, manyAttack, rootPath,
                                                         ProofDisproof(1000, 1000), 1, 0, 10000, false);
        tester.test("GPS attack iteration distinguishes child 64",
                    largeAttack.status == AttackIterationStatus::Descend
                    && largeAttack.selected && *largeAttack.selected == 64 && largeAttack.dag_moves.test(64));
        AttackNode groupedNode;
        AttackChild groupedA, groupedB;
        groupedA.record.proof_disproof = ProofDisproof(3, 9);
        groupedB.record.proof_disproof = ProofDisproof(4, 6);
        groupedA.path = groupedB.path = &savedPath;
        groupedNode.children.push_back({checkingDrop, groupedA, false});
        groupedNode.children.push_back({make_move_drop(ROOK, SQ_58, BLACK), groupedB, false});
        const auto groupedIteration = select_attack_iteration(pos, groupedNode, rootPath,
                                                              ProofDisproof(1000, 1000), 1, 0, 10000, false);
        tester.test("GPS attack iteration aggregates long checks",
                    groupedIteration.status == AttackIterationStatus::Descend
                    && groupedIteration.selected && *groupedIteration.selected == 0
                    && groupedIteration.minimum == 3 && groupedIteration.second == 4
                    && groupedIteration.disproof_sum == 10);
        groupedNode.record.dag_moves = 1;
        const auto dagIteration = select_attack_iteration(pos, groupedNode, rootPath,
                                                          ProofDisproof(1000, 1000), 1, 0, 10000, false);
        tester.test("GPS attack iteration aggregates DAG child separately",
                    dagIteration.status == AttackIterationStatus::Descend && dagIteration.disproof_sum == 15);
        const auto thresholdIteration = select_attack_iteration(pos, groupedNode, rootPath,
                                                                ProofDisproof(2, 1000), 1, 0, 10000, false);
        tester.test("GPS attack iteration respects proof threshold", thresholdIteration.status == AttackIterationStatus::Threshold);
        pos.do_move(checkingDrop);
        Record savedMate(pos.hand_of(BLACK), pos.hand_of(WHITE));
        savedMate.proof_disproof = ProofDisproof::no_escape();
        savedMate.set_proof_pieces(HAND_ZERO);
        gpsRecords.store(pos.board_key(), savedMate);
        pos.undo_move(checkingDrop);
        const auto mateNode = prepare_attack_node(pos, gpsRecords, gpsPaths, rootPath);
        tester.test("GPS attack node adopts known mate and restores position",
                    mateNode.status == AttackNodeStatus::Final
                    && mateNode.record.proof_disproof == ProofDisproof::no_escape()
                    && mateNode.record.best_move == checkingDrop
                    && pos.key() == rootKey && pos.sfen() == rootSfen);
        gpsRecords.clear();
        {
            VisitLock visiting(savedPath);
            const auto loopNode = prepare_attack_node(pos, gpsRecords, gpsPaths, rootPath);
            const auto loopChild = std::find_if(loopNode.children.begin(), loopNode.children.end(),
                                                [&](const auto& child) { return child.move == checkingDrop; });
            auto beforeLoop = loopNode;
            beforeLoop.initial_frontier_average.reset();
            const auto rawChild = probe_attack_child(pos, checkingDrop, gpsRecords, gpsPaths);
            const auto index = std::size_t(loopChild - loopNode.children.begin());
            if (rawChild && index < beforeLoop.children.size())
                beforeLoop.children[index].state.record.proof_disproof = rawChild->record.proof_disproof;
            tester.test("GPS attack node marks path-dependent loop locally",
                        loopNode.status == AttackNodeStatus::Ready && loopChild != loopNode.children.end()
                        && loopChild->state.record.proof_disproof.is_loop_detection()
                        && rawChild && !rawChild->record.proof_disproof.is_final()
                        && loopChild->state.before_loop == rawChild->record.proof_disproof
                        && attack_frontier_proof_average(loopNode) == attack_frontier_proof_average(beforeLoop)
                        && !loopNode.record.proof_disproof.is_final()
                        && pos.key() == rootKey && pos.sfen() == rootSfen);
        }
        pos_init("4k4/9/9/9/9/9/9/9/4K4 b - 1");
        RecordTable leafRecords(BLACK);
        PathTable leafPaths(BLACK);
        const auto leafNode = prepare_attack_node(pos, leafRecords, leafPaths, rootPath);
        tester.test("GPS attack node recognizes no-check leaf",
                    leafNode.status == AttackNodeStatus::Final
                    && leafNode.record.proof_disproof == ProofDisproof::no_checkmate());
        pos_init("4k4/9/9/9/4r4/9/9/9/4K4 b G 1");
        RecordTable defenseRecords(WHITE);
        PathTable defensePaths(WHITE);
        const Move interpose = make_move_drop(GOLD, SQ_58, BLACK);
        const auto defenseSfen = pos.sfen();
        const auto defenseKey = pos.key();
        auto fixedEscapes = generate_escape_moves(pos).moves;
        auto reversedEscapes = fixedEscapes;
        std::reverse(reversedEscapes.begin(), reversedEscapes.end());
        RecordTable reorderedDefenseRecords(WHITE);
        PathTable reorderedDefensePaths(WHITE);
        Record fixedDefenseRecord(pos.hand_of(BLACK), pos.hand_of(WHITE));
        fixedDefenseRecord.solved.set(0);
        fixedDefenseRecord.dag_moves.set(1);
        reorderedDefenseRecords.store(pos.board_key(), fixedDefenseRecord);
        const auto reorderedDefense = prepare_defense_node(pos, reorderedDefenseRecords, reorderedDefensePaths,
                                                            rootPath, false, &reversedEscapes);
        const auto storedDefense = reorderedDefense.record_for_table();
        const auto lastEscapeIndex = reversedEscapes.size() - 1;
        tester.test("GPS defense node maps stored flags to reordered moves",
                    fixedEscapes.size() > 1 && reorderedDefense.status == DefenseNodeStatus::Ready
                    && reorderedDefense.children[lastEscapeIndex].move == fixedEscapes[0]
                    && reorderedDefense.children[lastEscapeIndex].skipped
                    && reorderedDefense.record.dag_moves.test(lastEscapeIndex - 1)
                    && storedDefense && storedDefense->solved.test(0) && storedDefense->solved.count() == 1
                    && storedDefense->dag_moves.test(1) && storedDefense->dag_moves.count() == 1
                    && pos.key() == defenseKey && pos.sfen() == defenseSfen);
#if defined(GPS_DFPN_TRACE_COMPARE)
        {
            RecordTable pendingRecords(WHITE);
            bool ready = fixedEscapes.size() > 1;
            if (ready)
            {
                pos.do_move(fixedEscapes[1]);
                Record refutation(pos.hand_of(BLACK), pos.hand_of(WHITE));
                refutation.proof_disproof = ProofDisproof::no_checkmate();
                refutation.set_disproof_pieces(HAND_ZERO);
                ready = pendingRecords.store(pos.board_key(), refutation);
                pos.undo_move(fixedEscapes[1]);
            }
            const auto immediate = prepare_defense_node(pos, pendingRecords, defensePaths, rootPath);
            auto pending = prepare_defense_node(pos, pendingRecords, defensePaths, rootPath, false, nullptr,
                                                false, nullptr, nullptr, 0, Move::none(), PIECE_NB, false, true);
            const bool before = pending.status == DefenseNodeStatus::Ready && pending.deferred_refutation
                             && *pending.deferred_refutation == 1 && pending.children.size() == 2
                             && pending.children[0].state.record.proof_disproof == ProofDisproof::unknown()
                             && !pending.record.proof_disproof.is_final();
            const bool finalized = finalize_deferred_defense(pos, pending);
            tester.test("GPS deferred defense refutation preserves preceding children",
                        ready && immediate.status == DefenseNodeStatus::Final && before && finalized
                        && pending.status == DefenseNodeStatus::Final && !pending.deferred_refutation
                        && pending.record.proof_disproof == immediate.record.proof_disproof
                        && pending.record.best_move == immediate.record.best_move
                        && pos.key() == defenseKey && pos.sfen() == defenseSfen);
        }
#endif
        {
            const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(pos)};
            HistorySearchContext context(2, 2), otherContext(2, 2);
            const auto ready = context.start(pos, history, WHITE, 0, 1);
            const auto otherReady = otherContext.start(pos, history, WHITE, 0, 1);
            auto node = prepare_defense_node(pos, defenseRecords, defensePaths, rootPath, false, &reversedEscapes,
                                             false, nullptr, &context, 5);
            bool saved = false, canonical = false, parentRestored = false;
            const auto rootToken = context.path_token();
            if (node.status == DefenseNodeStatus::Ready && !node.children.empty())
            {
                node.record.solved.set(0);
                saved = save_history_defense_node(pos, context, node);
                Record read;
                canonical = context.probe(pos, 5, Move::none(), PIECE_NB, read)
                         && read.solved.test(reversedEscapes.size() - 1) && read.solved.count() == 1;
                const auto childVisit = context.visit_child(pos, interpose, [&](HistoryStatus status) {
                    parentRestored = status == HistoryStatus::Ready && context.path_token() != rootToken
                                  && !save_history_defense_node(pos, context, node);
                });
                parentRestored &= childVisit == HistoryStatus::Ready && context.path_token() == rootToken
                               && save_history_defense_node(pos, context, node);
            }
            const bool otherRejected = !save_history_defense_node(pos, otherContext, node);
            const auto restarted = context.start(pos, history, WHITE, 0, 1);
            const bool staleRejected = context.path_token() != rootToken && !save_history_defense_node(pos, context, node);
            tester.test("GPS history defense record saves fixed order for the same path only",
                        ready == HistoryStatus::Ready && otherReady == HistoryStatus::Ready && saved && canonical
                        && parentRestored && otherRejected && restarted == HistoryStatus::Ready && staleRejected
                        && pos.sfen() == defenseSfen);
        }
        const auto unknownDefense = probe_defense_child(pos, interpose, defenseRecords, defensePaths);
        {
            const auto generated = generate_escape_moves(pos);
            const auto original = generated.moves;
            auto reversed = original;
            std::reverse(reversed.begin(), reversed.end());
            RecordTable emptyRecords(WHITE);
            PathTable emptyPaths(WHITE);
            const PathEncoding path(pos.side_to_move());
            const auto ordered = prepare_defense_node(pos, emptyRecords, emptyPaths, path, false, &reversed,
                                                      false, &generated);
            const auto nativeOrder = prepare_defense_node(pos, emptyRecords, emptyPaths, path, true, nullptr,
                                                          false, &generated);
            const auto regenerated = prepare_defense_node(pos, emptyRecords, emptyPaths, path, true);
            bool same = ordered.status == DefenseNodeStatus::Ready && ordered.children.size() == reversed.size()
                     && nativeOrder.status == regenerated.status
                     && nativeOrder.children.size() == regenerated.children.size();
            for (std::size_t i = 0; same && i < reversed.size(); ++i)
                same = ordered.children[i].move == reversed[i];
            for (std::size_t i = 0; same && i < nativeOrder.children.size(); ++i)
                same = nativeOrder.children[i].move == regenerated.children[i].move;
            tester.test("GPS defense node preserves generated and reordered moves",
                        same && generated.moves == original && pos.key() == defenseKey && pos.sfen() == defenseSfen);
        }
        tester.test("GPS defense child probe preserves unknown and restores position",
                    unknownDefense.record.proof_disproof == ProofDisproof::unknown()
                    && !unknownDefense.path && pos.key() == defenseKey && pos.sfen() == defenseSfen);
        pos.do_move(interpose);
        Record savedDefense(pos.hand_of(BLACK), pos.hand_of(WHITE));
        savedDefense.proof_disproof = ProofDisproof::checkmate();
        savedDefense.set_proof_pieces(HAND_ZERO);
        defenseRecords.store(pos.board_key(), savedDefense);
        auto& defensePath = defensePaths.allocate(pos.board_key(), pos.hand_of(BLACK), 1, gpsLoop);
        pos.undo_move(interpose);
        const auto knownDefense = probe_defense_child(pos, interpose, defenseRecords, defensePaths);
        BoundedArena sharedDefenseArena(8 * 1024 * 1024);
        ConcurrentPositionRecordTable sharedDefenseRecords(sharedDefenseArena, true);
        pos.do_move(interpose);
        const bool storedSharedDefense = sharedDefenseRecords.store(pos.board_key(), WHITE, savedDefense);
        pos.undo_move(interpose);
        const SharedPositionRecordView sharedDefenseView(sharedDefenseRecords, WHITE);
        const auto sharedDefense = probe_defense_child(pos, interpose, sharedDefenseView, defensePaths);
        const auto ordinaryDefenseNode = prepare_defense_node(pos, defenseRecords, defensePaths, rootPath);
        const auto sharedDefenseNode = prepare_defense_node(pos, sharedDefenseView, defensePaths, rootPath);
        bool sameDefenseChildren = ordinaryDefenseNode.status == sharedDefenseNode.status
                                && ordinaryDefenseNode.children.size() == sharedDefenseNode.children.size();
        for (std::size_t i = 0; sameDefenseChildren && i < ordinaryDefenseNode.children.size(); ++i)
            sameDefenseChildren = ordinaryDefenseNode.children[i].move == sharedDefenseNode.children[i].move
              && ordinaryDefenseNode.children[i].state.record.proof_disproof
                   == sharedDefenseNode.children[i].state.record.proof_disproof
              && ordinaryDefenseNode.children[i].state.path == sharedDefenseNode.children[i].state.path;
        tester.test("GPS defense child probe preserves mate and path",
                    knownDefense.record.proof_disproof == ProofDisproof::checkmate()
                    && storedSharedDefense && sharedDefense.record.proof_disproof == knownDefense.record.proof_disproof
                    && sameDefenseChildren
                    && sharedDefense.path == knownDefense.path
                    && knownDefense.path == &defensePath && pos.key() == defenseKey && pos.sfen() == defenseSfen);
        {
            HistorySearchContext historyRecords(1, 2);
            const std::vector<ExactHistoryPosition> rootHistory{ExactHistoryPosition(pos)};
            const auto ready = historyRecords.start(pos, rootHistory, WHITE, 0, 1);
            const auto unknownHistory = probe_history_defense_child(pos, interpose, 4, historyRecords);
            auto initialExpansion = prepare_defense_node(pos, defenseRecords, defensePaths, rootPath, false,
                                                         nullptr, false, nullptr, &historyRecords, 5);
            const auto initialMove = std::find_if(initialExpansion.children.begin(), initialExpansion.children.end(),
                                                  [&](const auto& child) { return child.move == interpose; });
            const auto initialIndex = std::size_t(initialMove - initialExpansion.children.begin());
            const auto missingUpdate = update_history_defense_child(pos, initialExpansion, initialIndex, historyRecords);
            auto fallbackExpansion = initialExpansion;
            const auto fallbackUpdate = update_history_defense_child(pos, fallbackExpansion, initialIndex, historyRecords, &savedDefense);
            const bool fallbackUsed = fallbackUpdate == ChildUpdateStatus::Continue
                && fallbackExpansion.record.solved.test(initialIndex)
                && fallbackExpansion.children[initialIndex].state.record.proof_disproof == ProofDisproof::checkmate();
            bool stored = false;
            const auto visit = historyRecords.visit_child(pos, interpose, [&](HistoryStatus status) {
                if (status == HistoryStatus::Ready)
                    stored = historyRecords.store(pos, 4, interpose, NO_PIECE, savedDefense);
            });
            const auto knownHistory = probe_history_defense_child(pos, interpose, 4, historyRecords);
            Record staleDefense = savedDefense; staleDefense.proof_disproof = ProofDisproof(3, 4);
            const auto updatedChild = update_history_defense_child(pos, initialExpansion, initialIndex, historyRecords, &staleDefense);
            const auto repeatedUpdate = update_history_defense_child(pos, initialExpansion, initialIndex, historyRecords);
            const auto otherDepth = probe_history_defense_child(pos, interpose, 3, historyRecords);
            HistorySearchContext noPath(0, 0);
            const auto noPathReady = noPath.start(pos, rootHistory, WHITE, 0, 0);
            const auto limited = probe_history_defense_child(pos, interpose, 4, noPath);
            const auto expanded = prepare_defense_node(pos, defenseRecords, defensePaths, rootPath, false, nullptr,
                                                       false, nullptr, &historyRecords, 5);
            const auto limitedExpansion = prepare_defense_node(pos, defenseRecords, defensePaths, rootPath, false,
                                                                nullptr, false, nullptr, &noPath, 5);
            const auto zeroDepth = prepare_defense_node(pos, defenseRecords, defensePaths, rootPath, false,
                                                        nullptr, false, nullptr, &historyRecords, 0);
            const auto partialExpansion = prepare_defense_node(pos, defenseRecords, defensePaths, rootPath, false,
                                                                &fixedEscapes, true, nullptr, &historyRecords, 5);
            const auto foundMove = std::find_if(expanded.children.begin(), expanded.children.end(),
                                               [&](const auto& child) { return child.move == interpose; });
            tester.test("GPS defense child probes records under exact history",
                        ready == HistoryStatus::Ready && unknownHistory.status == HistoryStatus::Ready
                        && !unknownHistory.found && unknownHistory.child
                        && unknownHistory.child->record.proof_disproof == ProofDisproof::unknown()
                        && initialExpansion.status == DefenseNodeStatus::Ready
                        && initialMove != initialExpansion.children.end()
                        && missingUpdate == ChildUpdateStatus::Unsupported && fallbackUsed && updatedChild == ChildUpdateStatus::Continue
                        && repeatedUpdate == ChildUpdateStatus::Unsupported && initialExpansion.record.solved.test(initialIndex)
                        && initialMove->state.record.proof_disproof == ProofDisproof::checkmate()
                        && visit == HistoryStatus::Ready && stored && knownHistory.found && knownHistory.child
                        && knownHistory.child->record.proof_disproof == ProofDisproof::checkmate()
                        && !knownHistory.child->path && otherDepth.child && !otherDepth.found
                        && otherDepth.child->record.proof_disproof == ProofDisproof::unknown()
                        && noPathReady == HistoryStatus::Ready && limited.status == HistoryStatus::PathLimit
                        && !limited.child && expanded.status == DefenseNodeStatus::Ready
                        && foundMove != expanded.children.end()
                        && foundMove->state.record.proof_disproof == ProofDisproof::checkmate()
                        && limitedExpansion.status == DefenseNodeStatus::Unsupported
                        && !save_history_defense_node(pos, noPath, limitedExpansion)
                        && zeroDepth.status == DefenseNodeStatus::Final
                        && zeroDepth.record.proof_disproof == ProofDisproof::no_checkmate()
                        && zeroDepth.record.pieces_type == RecordBase::PiecesType::Disproof
                        && partialExpansion.status == DefenseNodeStatus::Ready
                        && pos.sfen() == defenseSfen && pos.key() == defenseKey);
        }
        Record defenseRoot(pos.hand_of(BLACK), pos.hand_of(WHITE));
        defenseRoot.need_full_width = 2;
        defenseRecords.store(pos.board_key(), defenseRoot);
        const auto defenseNode = prepare_defense_node(pos, defenseRecords, defensePaths, rootPath);
        tester.test("GPS defense node collects known mate child",
                    defenseNode.status == DefenseNodeStatus::Ready && defenseNode.record.solved != 0
                    && defenseNode.record.need_full_width == 2 && pos.key() == defenseKey && pos.sfen() == defenseSfen);
        const auto cachedDefenseMoves = generate_escape_moves(pos);
        const auto uncachedSortedDefense = prepare_defense_node(pos, defenseRecords, defensePaths, rootPath, true);
        const auto cachedSortedDefense = prepare_defense_node(pos, defenseRecords, defensePaths, rootPath, true,
                                                               nullptr, false, &cachedDefenseMoves);
        bool sameDefenseMoves = uncachedSortedDefense.children.size() == cachedSortedDefense.children.size();
        for (std::size_t i = 0; sameDefenseMoves && i < uncachedSortedDefense.children.size(); ++i)
            sameDefenseMoves = uncachedSortedDefense.children[i].move == cachedSortedDefense.children[i].move
                            && uncachedSortedDefense.children[i].skipped == cachedSortedDefense.children[i].skipped;
        tester.test("GPS defense node reuses generated moves with OSL ordering",
                    sameDefenseMoves && uncachedSortedDefense.status == cachedSortedDefense.status
                    && pos.key() == defenseKey && pos.sfen() == defenseSfen);
        auto updateDefense = prepare_defense_node(pos, RecordTable(WHITE), defensePaths, rootPath);
        const auto defenseIt = std::find_if(updateDefense.children.begin(), updateDefense.children.end(),
                                            [&](const auto& c) { return c.move == interpose; });
        const auto defenseIndex = std::size_t(std::distance(updateDefense.children.begin(), defenseIt));
        Record returnedEscape = defenseIt->state.record;
        returnedEscape.proof_disproof = ProofDisproof::no_checkmate();
        returnedEscape.set_disproof_pieces(HAND_ZERO);
        tester.test("GPS defense child update propagates no-mate",
                    update_defense_child(pos, updateDefense, defenseIndex, returnedEscape, &defensePath)
                        == ChildUpdateStatus::Final
                    && updateDefense.record.best_move == interpose
                    && updateDefense.record.proof_disproof == ProofDisproof::no_checkmate());
        auto loopDefenseUpdate = prepare_defense_node(pos, RecordTable(WHITE), defensePaths, rootPath);
        loopDefenseUpdate.record.proof_disproof = ProofDisproof(17, 1);
        Record returnedDefenseLoop = loopDefenseUpdate.children[defenseIndex].state.record;
        returnedDefenseLoop.proof_disproof = ProofDisproof::loop_detection();
        tester.test("GPS defense child update propagates loop separately",
                    update_defense_child(pos, loopDefenseUpdate, defenseIndex, returnedDefenseLoop, &defensePath)
                        == ChildUpdateStatus::Loop
                    && loopDefenseUpdate.status == DefenseNodeStatus::Loop
                    && loopDefenseUpdate.record.proof_disproof == ProofDisproof(17, 1));
        // 部分展開の一手を解決してから別の手が循環した場合、記録を全幅順に戻す。
        // 異なる手順で再訪しても、解決済みの手だけを省き、循環した手は調べ直す。
        bool loopRevisitValid = fixedEscapes.size() >= 2;
        if (loopRevisitValid)
        {
            RecordTable revisitRecords(WHITE);
            PathTable revisitPaths(WHITE);
            const std::vector<Move> selectedEscapes{fixedEscapes.back(), fixedEscapes.front()};
            auto partial = prepare_defense_node(pos, revisitRecords, revisitPaths, rootPath, false,
                                                &selectedEscapes, true);
            loopRevisitValid = partial.status == DefenseNodeStatus::Ready && partial.children.size() == 2;
            if (loopRevisitValid)
            {
                Record solved = partial.children[0].state.record;
                solved.proof_disproof = ProofDisproof::checkmate();
                solved.set_proof_pieces(HAND_ZERO);
                Record loop = partial.children[1].state.record;
                loop.proof_disproof = ProofDisproof::loop_detection();
                loopRevisitValid = update_defense_child(pos, partial, 0, solved, nullptr) == ChildUpdateStatus::Continue
                                && update_defense_child(pos, partial, 1, loop, nullptr) == ChildUpdateStatus::Loop;
                auto stored = partial.record_for_table();
                loopRevisitValid = loopRevisitValid && stored && revisitRecords.store(pos.board_key(), *stored);
                {
                    NodeVisit visit(revisitPaths, pos.board_key(), pos.hand_of(BLACK), 0);
                    loopRevisitValid = loopRevisitValid && visit.status() == NodeVisitStatus::Ready
                                    && visit.remember_loop(rootPath, partial.record);
                }
                PathEncoding otherPath(BLACK);
                otherPath.push(make_move(SQ_59, SQ_49, B_KING));
                otherPath.push(make_move(SQ_55, SQ_54, W_ROOK));
                const auto* pathRecord = revisitPaths.probe(pos.board_key(), pos.hand_of(BLACK));
                const auto loaded = revisitRecords.probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
                const auto revisit = prepare_defense_node(pos, revisitRecords, revisitPaths, otherPath, false,
                                                           &reversedEscapes);
                const auto solvedChild = std::find_if(revisit.children.begin(), revisit.children.end(),
                  [&](const auto& c) { return c.move == selectedEscapes[0]; });
                const auto loopChild = std::find_if(revisit.children.begin(), revisit.children.end(),
                  [&](const auto& c) { return c.move == selectedEscapes[1]; });
                loopRevisitValid = loopRevisitValid && pathRecord && pathRecord->is_loop(rootPath, false)
                                && !pathRecord->is_loop(otherPath, false)
                                && loaded.proof_disproof == ProofDisproof::unknown() && loaded.solved.count() == 1
                                && revisit.status == DefenseNodeStatus::Ready
                                && solvedChild != revisit.children.end() && solvedChild->skipped
                                && loopChild != revisit.children.end() && !loopChild->skipped;
            }
        }
        tester.test("GPS defense loop preserves solved moves across different paths and order",
                    loopRevisitValid && pos.key() == defenseKey && pos.sfen() == defenseSfen);
        const auto defenseIteration = select_defense_iteration(pos, defenseNode, rootPath, 0,
                                                               ProofDisproof(1000, 1000), 1, 0, 10000, true);
        tester.test("GPS defense iteration selects child and threshold",
                    defenseIteration.status == DefenseIterationStatus::Descend
                    && defenseIteration.selected && defenseIteration.child_threshold
                    && !defenseNode.record.solved.test(*defenseIteration.selected)
                    && defenseIteration.max_child_distance == 1);
        const auto defenseLimited = select_defense_iteration(pos, defenseNode, rootPath, 0,
                                                              ProofDisproof(1000, 1000), 1, 0, 1, true);
        tester.test("GPS defense iteration respects node limit", defenseLimited.status == DefenseIterationStatus::NodeLimit);
        DefenseNode manyDefense;
        DefenseChild remainingDefense;
        remainingDefense.record.proof_disproof = ProofDisproof(5, 3);
        for (std::size_t i = 0; i < 65; ++i)
        {
            manyDefense.children.push_back({interpose, remainingDefense, false});
            if (i < 64)
                manyDefense.record.solved.set(i);
        }
        const auto largeDefense = select_defense_iteration(pos, manyDefense, rootPath, 0,
                                                           ProofDisproof(1000, 1000), 1, 0, 10000, false);
        tester.test("GPS defense iteration distinguishes child 64",
                    largeDefense.status == DefenseIterationStatus::Descend
                    && largeDefense.selected && *largeDefense.selected == 64);
        DefenseNode groupedDefense;
        DefenseChild blockA, blockB;
        blockA.record.proof_disproof = ProofDisproof(7, 3);
        blockB.record.proof_disproof = ProofDisproof(4, 4);
        blockA.path = blockB.path = &defensePath;
        groupedDefense.children.push_back({make_move_drop(GOLD, SQ_57, BLACK), blockA, false});
        groupedDefense.children.push_back({make_move_drop(GOLD, SQ_56, BLACK), blockB, false});
        const auto groupedDefenseIteration = select_defense_iteration(pos, groupedDefense, rootPath, 0,
                                                                        ProofDisproof(1000, 1000), 1, 0, 10000, false);
        tester.test("GPS defense iteration aggregates sacrifice blocks",
                    groupedDefenseIteration.status == DefenseIterationStatus::Descend
                    && groupedDefenseIteration.selected && *groupedDefenseIteration.selected == 0
                    && groupedDefenseIteration.minimum == 3 && groupedDefenseIteration.second == 4
                    && groupedDefenseIteration.proof_sum == 7);
        {
            PathTable distancePaths(WHITE);
            NodeVisit visit(distancePaths, pos.board_key(), pos.hand_of(BLACK), 4);
            PathRecord lower, higher;
            lower.distance = 2;
            higher.distance = 3;
            DefenseNode upward;
            DefenseChild first, second;
            first.record.proof_disproof = second.record.proof_disproof = ProofDisproof(200, 2);
            first.path = &lower;
            second.path = &higher;
            upward.children.push_back({make_move_drop(GOLD, SQ_57, BLACK), first, false});
            upward.children.push_back({make_move_drop(GOLD, SQ_56, BLACK), second, false});
            const auto before = select_defense_iteration(pos, upward, rootPath, visit.path_record().distance,
                                                          ProofDisproof(150, 1000), 1, 0, 10000, false);
            visit.update_distance(before.max_child_distance);
            const auto after = select_defense_iteration(pos, upward, rootPath, visit.path_record().distance,
                                                         ProofDisproof(150, 1000), 1, 0, 10000, false);
            tester.test("GPS child distance update restores an upward defense candidate",
                        before.status == DefenseIterationStatus::NoCandidate && before.max_child_distance == 3
                        && visit.path_record().distance == 2
                        && after.selected && *after.selected == 1
                        && after.status == DefenseIterationStatus::Threshold);
        }
        {
            VisitLock visiting(defensePath);
            const auto loopingIteration = select_defense_iteration(pos, groupedDefense, rootPath, 0,
                                                                     ProofDisproof(1000, 1000), 1, 0, 10000, false);
            tester.test("GPS defense iteration detects path loop", loopingIteration.status == DefenseIterationStatus::Loop);
        }
        DefenseNode potentialFalseBranch;
        DefenseChild kingEscape;
        kingEscape.record.proof_disproof = ProofDisproof(2, 2);
        kingEscape.record.node_count = 1;
        kingEscape.record.best_move = make_move(SQ_55, SQ_58, W_ROOK);
        potentialFalseBranch.children.push_back({make_move(SQ_59, SQ_49, B_KING), kingEscape, false});
        const auto pendingFalseBranch = select_defense_iteration(pos, potentialFalseBranch, rootPath, 0,
                                                                ProofDisproof(1000, 1000), 1, 0, 10000, false);
        tester.test("GPS defense iteration detects false branch and restores position",
                    pendingFalseBranch.status == DefenseIterationStatus::Descend
                    && pendingFalseBranch.false_branch && pos.key() == defenseKey && pos.sfen() == defenseSfen);
        {
            auto solved = potentialFalseBranch;
            solved.record.solved.set(0);
            const auto result = select_defense_iteration(pos, solved, rootPath, 0,
                                                          ProofDisproof(1000, 1000), 1, 0, 10000, false);
            tester.test("GPS solved partial defense preserves false-branch marker",
                        result.status == DefenseIterationStatus::NoCandidate && result.false_branch
                        && pos.key() == defenseKey && pos.sfen() == defenseSfen);
        }
        {
            const std::vector<ExactHistoryPosition> history{ExactHistoryPosition(pos)};
            HistorySearchContext context(1, 2);
            const auto ready = context.start(pos, history, WHITE, 0, 1);
            auto node = potentialFalseBranch;
            node.record.stands = {pos.hand_of(BLACK), pos.hand_of(WHITE)};
            node.history = {&context, context.path_token(), 5, Move::none(), PIECE_NB};
            const auto result = select_defense_iteration(pos, node, rootPath, 0,
                                                         ProofDisproof(1000, 1000), 1, 0, 10000, false);
            auto pair = node;
            pair.children.push_back(pair.children.front());
            pair.children[0].state.record.proof_disproof = ProofDisproof(1, 1);
            pair.children[1].state.record.proof_disproof = ProofDisproof(1, 1);
            ChildMask blocked;
            blocked.set(0);
            const auto alternate = select_defense_iteration(pos, pair, rootPath, 0,
                                                            ProofDisproof(1000, 1000), 1, 0, 10000, false, &blocked);
            blocked.set(1);
            const auto allBlocked = select_defense_iteration(pos, pair, rootPath, 0,
                                                             ProofDisproof(1000, 1000), 1, 0, 10000, false, &blocked);
            node.record.false_branch = true;
            const auto badBranch = select_defense_iteration(pos, node, rootPath, 0,
                                                            ProofDisproof(1000, 1000), 1, 0, 10000, false);
            const bool noBranchSave = !save_history_defense_node(pos, context, node);
            node.record.false_branch = false;
            const bool cleanSave = save_history_defense_node(pos, context, node);
            auto tainted = node.record;
            tainted.false_branch = true;
            const bool taintedStored = context.store(pos, 5, Move::none(), PIECE_NB, tainted);
            const auto rejectedRecord = prepare_defense_node(pos, defenseRecords, defensePaths, rootPath, false,
                                                              nullptr, false, nullptr, &context, 5);
            const auto restarted = context.start(pos, history, WHITE, 0, 1);
            const auto stale = select_defense_iteration(pos, node, rootPath, 0,
                                                        ProofDisproof(1000, 1000), 1, 0, 10000, false);
            tester.test("GPS history defense iteration does not merge false branches",
                        ready == HistoryStatus::Ready && result.status == DefenseIterationStatus::Descend
                        && alternate.status == DefenseIterationStatus::Descend && alternate.selected == 1
                        && alternate.minimum == 1 && alternate.proof_sum == 2
                        && allBlocked.status == DefenseIterationStatus::Blocked
                        && !result.false_branch && badBranch.status == DefenseIterationStatus::Unsupported
                        && noBranchSave && cleanSave && taintedStored && rejectedRecord.status == DefenseNodeStatus::Unsupported
                        && restarted == HistoryStatus::Ready && stale.status == DefenseIterationStatus::Unsupported
                        && pos.sfen() == defenseSfen);
        }
        potentialFalseBranch.children.push_back({make_move(SQ_59, SQ_69, B_KING), kingEscape, false});
        const auto differentDestinations = select_defense_iteration(pos, potentialFalseBranch, rootPath, 0,
                                                                     ProofDisproof(1000, 1000), 1, 0, 10000, false);
        tester.test("GPS false branch rejects distinct destinations",
                    differentDestinations.status == DefenseIterationStatus::Descend
                    && !differentDestinations.false_branch && differentDestinations.proof_sum == 4
                    && pos.key() == defenseKey && pos.sfen() == defenseSfen);
        potentialFalseBranch.children[0].state.record.best_move = Move::none();
        const auto invalidContinuation = detect_false_branch(pos, potentialFalseBranch, {0});
        tester.test("GPS false branch rejects missing continuation and restores position",
                    !invalidContinuation && pos.key() == defenseKey && pos.sfen() == defenseSfen);
        potentialFalseBranch.record.false_branch = true;
        const auto knownFalseBranch = select_defense_iteration(pos, potentialFalseBranch, rootPath, 0,
                                                               ProofDisproof(1000, 1000), 1, 0, 10000, false);
        tester.test("GPS defense iteration handles known false branch",
                    knownFalseBranch.status == DefenseIterationStatus::Descend && knownFalseBranch.proof_sum == 2);
        pos.do_move(interpose);
        Record escapeDefense(pos.hand_of(BLACK), pos.hand_of(WHITE));
        escapeDefense.proof_disproof = ProofDisproof::no_checkmate();
        escapeDefense.set_disproof_pieces(HAND_ZERO);
        defenseRecords.store(pos.board_key(), escapeDefense);
        pos.undo_move(interpose);
        const auto escapeChild = probe_defense_child(pos, interpose, defenseRecords, defensePaths);
        tester.test("GPS defense child skips path after no-mate result",
                    escapeChild.record.proof_disproof == ProofDisproof::no_checkmate() && !escapeChild.path
                    && pos.key() == defenseKey && pos.sfen() == defenseSfen);
        const auto escapeNode = prepare_defense_node(pos, defenseRecords, defensePaths, rootPath);
        tester.test("GPS defense node adopts known escape",
                    escapeNode.status == DefenseNodeStatus::Final
                    && escapeNode.record.proof_disproof == ProofDisproof::no_checkmate()
                    && escapeNode.record.best_move == interpose
                    && pos.key() == defenseKey && pos.sfen() == defenseSfen);
        defenseRecords.clear();
        {
            VisitLock visiting(defensePath);
            const auto loopDefense = prepare_defense_node(pos, defenseRecords, defensePaths, rootPath);
#if defined(GPS_DFPN_TRACE_COMPARE)
            const auto deferredLoop = prepare_defense_node(pos, defenseRecords, defensePaths, rootPath, false,
                                                          nullptr, false, nullptr, nullptr, 0, Move::none(),
                                                          PIECE_NB, false, true);
#endif
            tester.test("GPS defense node reports path-dependent loop",
                        loopDefense.status == DefenseNodeStatus::Loop
                        && loopDefense.record.proof_disproof == ProofDisproof::unknown()
#if defined(GPS_DFPN_TRACE_COMPARE)
                        && deferredLoop.status == DefenseNodeStatus::Ready && deferredLoop.deferred_loop
                        && *deferredLoop.deferred_loop < deferredLoop.children.size()
                        && deferredLoop.children[*deferredLoop.deferred_loop].move == interpose
#endif
                        && pos.key() == defenseKey && pos.sfen() == defenseSfen);
        }
        pos_init("4k4/4P4/3LGL3/9/9/9/9/9/4K4 w - 1");
        RecordTable mateRecords(BLACK);
        PathTable matePaths(BLACK);
        const auto noEscapeNode = prepare_defense_node(pos, mateRecords, matePaths, PathEncoding(WHITE));
        tester.test("GPS defense node recognizes no escape",
                    noEscapeNode.status == DefenseNodeStatus::Final
                    && noEscapeNode.record.proof_disproof == ProofDisproof::no_escape());
        pos_init("4k4/9/9/9/9/9/9/9/4K4 b - 1");
        Record noShortMate(pos.hand_of(BLACK), pos.hand_of(WHITE));
        noShortMate.proof_disproof = ProofDisproof::checkmate(); // 手順が欠けた証明を模擬。
        RecordTable noShortTable(BLACK);
        ProofTreeTraversal noShortTree;
        const auto noShortSfen = pos.sfen();
        const auto noShortKey = pos.key();
        const auto noShortLine = noShortTree.run(pos, noShortTable, noShortMate, 3, 5000);
        tester.test("GPS short proof recovery does not invent mate",
                    noShortLine.status == ProofLineStatus::MissingProof && noShortLine.moves.empty()
                    && pos.key() == noShortKey && pos.sfen() == noShortSfen);
        // 記録された王手の先に証明されていない応手があれば詰みとしない。
        pos_init("9/4k4/9/5R3/9/9/9/9/4K4 b - 1");
        const auto unprovenSfen = pos.sfen();
        const auto unprovenKey = pos.key();
        const auto unprovenChecks = generate_check_moves(pos);
        bool unprovenRejected = !unprovenChecks.moves.empty();
        if (unprovenRejected)
        {
            Record unproven(pos.hand_of(BLACK), pos.hand_of(WHITE));
            unproven.proof_disproof = ProofDisproof::checkmate();
            unproven.best_move = unprovenChecks.moves.front();
            pos.do_move(unproven.best_move);
            const bool hasEscape = pos.checkers() && MoveList<LEGAL_ALL>(pos).size() > 0;
            pos.undo_move(unproven.best_move);
            RecordTable unprovenTable(BLACK);
            ProofTreeTraversal unprovenTree;
            const auto unprovenResult = unprovenTree.run(pos, unprovenTable, unproven, 5, 100000);
            unprovenRejected = hasEscape && unprovenResult.status == ProofLineStatus::MissingProof;
        }
        tester.test("GPS proof tree rejects an unproven defense",
                    unprovenRejected && pos.key() == unprovenKey && pos.sfen() == unprovenSfen);
        // 元局面とは飛車の位置が異なる場合、同じ方向からの合法王手に調整する。
        const Move oracleRook = make_move(SQ_55, SQ_52, B_ROOK);
        const Move oraclePromote = make_move_promote(SQ_55, SQ_52, B_ROOK);
        pos_init("4k4/4p4/9/9/9/9/4R4/9/4K4 b - 1");
        const auto adjustSfen = pos.sfen();
        const auto adjustKey = pos.key();
        const Move adjustedRook = adjust_oracle_check(pos, oracleRook);
        const Move adjustedPromote = adjust_oracle_check(pos, oraclePromote);
        tester.test("GPS oracle adjusts rook along the original ray",
                    adjustedRook == make_move(SQ_57, SQ_52, B_ROOK)
                    && adjustedPromote == make_move_promote(SQ_57, SQ_52, B_ROOK)
                    && pos.key() == adjustKey && pos.sfen() == adjustSfen);
        pos_init("4k4/9/2p6/9/B8/9/9/9/4K4 b - 1");
        tester.test("GPS oracle adjusts bishop along the original ray",
                    adjust_oracle_check(pos, make_move(SQ_84, SQ_73, B_BISHOP))
                      == make_move(SQ_95, SQ_73, B_BISHOP));
        pos_init("4k4/9/4p4/9/9/9/4L4/9/4K4 b - 1");
        tester.test("GPS oracle adjusts lance along the original ray",
                    adjust_oracle_check(pos, make_move(SQ_55, SQ_53, B_LANCE))
                      == make_move(SQ_57, SQ_53, B_LANCE));
        {
            // muso008: 証明元の香が5d、対象側では同じ筋の5cにある。
            auto lancePos = std::make_unique<Position>();
            const bool ready = !lancePos->set("1p3k1nn/R4sg1p/4L1B2/6l1L/6p1R/6g2/4+p2N1/9/9 b BNP2g3sl13p 1").has_value();
            const auto before = lancePos->sfen();
            const Move oracle = make_move_promote(SQ_54, SQ_52, B_LANCE);
            const Move adjusted = adjust_oracle_check(*lancePos, oracle);
            tester.test("GPS oracle adjusts a promoting lance from another square",
                        ready && adjusted == make_move_promote(SQ_53, SQ_52, B_LANCE)
                        && lancePos->pseudo_legal(adjusted, true) && lancePos->legal(adjusted)
                        && lancePos->gives_check(adjusted) && lancePos->sfen() == before);
        }
        pos_init("4k4/4p4/9/9/9/9/K3R3r/9/9 b - 1");
        tester.test("GPS oracle rejects an illegal pinned rook substitution",
                    !adjust_oracle_check(pos, oracleRook).is_ok());
        pos_init("4k4/4p4/9/9/9/9/4+R4/9/4K4 b - 1");
        tester.test("GPS oracle can substitute an already promoted rook",
                    adjust_oracle_check(pos, oraclePromote) == make_move(SQ_57, SQ_52, B_DRAGON));
        pos_init("4k4/9/9/9/4p4/4R4/9/9/4K4 b - 1");
        const Move oppositeRay = make_move(SQ_54, SQ_55, B_ROOK);
        tester.test("GPS oracle rejects a rook from the opposite ray",
                    !adjust_oracle_check(pos, oppositeRay).is_ok());
        {
            // muso013: 元の飛車は3aから成るが、対象局面の龍は3bから2aへ動く。
            auto alternatePos = std::make_unique<Position>();
            const bool ready = !alternatePos->set("7l1/2Pp1S+R2/1+B7/3s1p2P/2p3Nk1/5PP2/9/7N1/5+B3 b R4g2s2n3l11p 1").has_value();
            const auto before = alternatePos->sfen();
            const Move source = make_move_promote(SQ_31, SQ_21, B_ROOK);
            const Move expected = make_move(SQ_32, SQ_21, B_DRAGON);
            const Move adjusted = adjust_oracle_check(*alternatePos, source, true);
            tester.test("GPS oracle comparison can use the unique alternate rook ray",
                        ready && !adjust_oracle_check(*alternatePos, source).is_ok()
                        && adjusted == expected && alternatePos->pseudo_legal(adjusted, true)
                        && alternatePos->legal(adjusted) && alternatePos->gives_check(adjusted)
                        && alternatePos->sfen() == before);
        }
        {
            // muso047: 別方向の龍が２枚ある場合、本家は駒番号順の最後を使う。
            auto alternatePos = std::make_unique<Position>();
            const bool ready = !alternatePos->set("3l5/9/3l2S2/9/+p8/1+p3+R3/1NN2+R3/2G1p4/3+p2k2 b BGL2Pb2g3s2nl12p 17").has_value();
            const auto numbers = OslPieceNumbers::from_position(*alternatePos);
            const Move source = make_move(SQ_45, SQ_36, B_DRAGON);
            const Move expected = make_move(SQ_47, SQ_36, B_DRAGON);
            const Move adjusted = numbers ? adjust_oracle_check(*alternatePos, source, true, &*numbers) : Move::none();
            tester.test("GPS oracle comparison selects the last numbered alternate rook",
                        ready && numbers && !adjust_oracle_check(*alternatePos, source, true).is_ok()
                        && adjusted == expected && alternatePos->pseudo_legal(adjusted, true)
                        && alternatePos->legal(adjusted) && alternatePos->gives_check(adjusted));
        }
        pos_init("4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1");
        const Move oracleDrop = make_move_drop(GOLD, SQ_52, BLACK);
        tester.test("GPS oracle preserves a legal drop", adjust_oracle_check(pos, oracleDrop) == oracleDrop);
        pos_init("4k4/9/3LGL3/9/9/9/9/9/4K4 b - 1");
        tester.test("GPS oracle rejects a missing drop and wrong color",
                    !adjust_oracle_check(pos, oracleDrop).is_ok()
                    && !adjust_oracle_check(pos, make_move(SQ_55, SQ_52, W_ROOK)).is_ok());
        auto oracleSource = std::make_unique<Position>();
        oracleSource->set("3lkl3/3ppp3/3G5/9/4R4/9/9/9/4K4 b - 1");
        const auto sourceSfen = oracleSource->sfen();
        const auto sourceKey = oracleSource->key();
        const Move sourceCheck = make_move(SQ_55, SQ_52, B_ROOK);
        Record sourceProof(oracleSource->hand_of(BLACK), oracleSource->hand_of(WHITE));
        bool sourceValid = oracleSource->pseudo_legal(sourceCheck, true) && oracleSource->legal(sourceCheck)
                        && oracleSource->gives_check(sourceCheck);
        if (sourceValid)
        {
            const Piece captured = oracleSource->piece_on(sourceCheck.to_sq());
            oracleSource->do_move(sourceCheck);
            Record leaf(oracleSource->hand_of(BLACK), oracleSource->hand_of(WHITE));
            sourceValid = set_defense_leaf(*oracleSource, generate_escape_moves(*oracleSource), leaf);
            oracleSource->undo_move(sourceCheck);
            if (sourceValid)
                set_checkmate_attack(sourceProof, BLACK, leaf, sourceCheck, captured);
        }
        RecordTable guidedTable(BLACK);
        if (sourceValid)
            sourceValid = guidedTable.store(oracleSource->board_key(), sourceProof);
        pos_init("3lkl3/3ppp3/3G5/9/9/9/4R4/9/4K4 b - 1");
        const auto guidedSfen = pos.sfen();
        const auto guidedKey = pos.key();
        OracleProofVerifier guidedVerifier;
        const auto guided = guidedVerifier.verify_guided(pos, *oracleSource, guidedTable, 100, 1);
        const auto guidedNodeLimit = guidedVerifier.verify_guided(pos, *oracleSource, guidedTable, 1, 1);
        const auto guidedDepthLimit = guidedVerifier.verify_guided(pos, *oracleSource, guidedTable, 100, 0);
        std::atomic<bool> guidedStop{true};
        const auto guidedStopped = guidedVerifier.verify_guided(pos, *oracleSource, guidedTable, 100, 1, &guidedStop);
        const auto guidedAlias = guidedVerifier.verify_guided(pos, pos, guidedTable, 100, 1);
        tester.test("GPS guided oracle verifies adjusted rook mate and restores both positions",
                    sourceValid && guided.status == OracleVerifyStatus::Proven
                    && guided.record.proof_disproof.is_checkmate_success()
                    && guided.line.size() == 1 && guided.line[0] == make_move(SQ_57, SQ_52, B_ROOK)
                    && guidedNodeLimit.status == OracleVerifyStatus::NodeLimit
                    && guidedDepthLimit.status == OracleVerifyStatus::DepthLimit
                    && guidedStopped.status == OracleVerifyStatus::Stopped
                    && guidedAlias.status == OracleVerifyStatus::Unsupported
                    && pos.key() == guidedKey && pos.sfen() == guidedSfen
                    && oracleSource->key() == sourceKey && oracleSource->sfen() == sourceSfen);
        pos_init("3lkl3/3ppp3/3G5/9/9/9/9/9/4K4 b - 1");
        const auto unguidedSfen = pos.sfen();
        const auto unguidedKey = pos.key();
        const auto unguided = guidedVerifier.verify_guided(pos, *oracleSource, guidedTable, 100, 1);
        tester.test("GPS guided oracle returns incomplete when no adjusted check exists",
                    unguided.status == OracleVerifyStatus::Incomplete
                    && !unguided.record.proof_disproof.is_final()
                    && pos.key() == unguidedKey && pos.sfen() == unguidedSfen
                    && oracleSource->key() == sourceKey && oracleSource->sfen() == sourceSfen);
        pos_init("3lkl3/3ppp3/9/9/9/9/4R4/9/4K4 b - 1");
        const auto extraEscapeSfen = pos.sfen();
        const auto extraEscapeKey = pos.key();
        const auto extraEscape = guidedVerifier.verify_guided(pos, *oracleSource, guidedTable, 100, 3);
        tester.test("GPS guided oracle rejects an unmatched target defense",
                    extraEscape.status == OracleVerifyStatus::Incomplete
                    && !extraEscape.record.proof_disproof.is_final()
                    && pos.key() == extraEscapeKey && pos.sfen() == extraEscapeSfen
                    && oracleSource->key() == sourceKey && oracleSource->sfen() == sourceSfen);
        {
            // 本家の合駒シミュレーションで生じた、証明元にない対象局面の応手。
            auto missingSource = std::make_unique<Position>();
            auto missingTarget = std::make_unique<Position>();
            missingSource->set("l2s1k3/2p1l4/sl1pn4/2N1p2B1/L1+B6/9/1pP6/9/9 b R2NPr4g2s12p 13");
            missingTarget->set("l2s1k3/2p1l4/sl1ps4/2N1p2B1/L1+B6/9/1pP6/9/9 b R2NPr4gsn12p 13");
            const auto beforeSource = missingSource->sfen();
            const auto beforeTarget = missingTarget->sfen();
            const Move suggested = USIEngine::to_move(*missingSource, "R*4b");
            Record suggestedProof(missingSource->hand_of(BLACK), missingSource->hand_of(WHITE));
            suggestedProof.proof_disproof = ProofDisproof::checkmate();
            suggestedProof.set_proof_pieces(HAND_ZERO);
            suggestedProof.best_move = suggested;
            RecordTable missingSourceTable(BLACK);
            const bool stored = suggested.is_ok() && missingSourceTable.store(missingSource->board_key(), suggestedProof);
            OracleVerifierConfig unmatchedConfig;
            unmatchedConfig.one_ply_fallback = true;
            unmatchedConfig.three_ply_fallback = true;
            unmatchedConfig.verify_unmatched_defense = true;
            const auto unmatched = guidedVerifier.verify_guided(*missingTarget, *missingSource, missingSourceTable,
                                                                 100000, 9, nullptr, unmatchedConfig);
            auto rejectUnmatchedConfig = unmatchedConfig;
            rejectUnmatchedConfig.verify_unmatched_defense = false;
            const auto rejectUnmatched = guidedVerifier.verify_guided(*missingTarget, *missingSource,
                                                                       missingSourceTable, 100000, 9, nullptr,
                                                                       rejectUnmatchedConfig);
            auto d2Config = rejectUnmatchedConfig;
            d2Config.osl_defense_one_ply = true;
            const auto d2Unmatched = guidedVerifier.verify_guided(*missingTarget, *missingSource,
                                                                   missingSourceTable, 100000, 9, nullptr,
                                                                   d2Config);
            const auto limitedUnmatched = guidedVerifier.verify_guided(*missingTarget, *missingSource,
                                                                        missingSourceTable, 1, 9, nullptr,
                                                                        unmatchedConfig);
            std::atomic<bool> stopUnmatched{true};
            const auto stoppedUnmatched = guidedVerifier.verify_guided(*missingTarget, *missingSource,
                                                                        missingSourceTable, 100000, 9,
                                                                        &stopUnmatched, unmatchedConfig);
            PathTable unmatchedAncestors(BLACK);
            bool markedUnmatched = false;
            const Move targetCheck = USIEngine::to_move(*missingTarget, "R*4b");
            if (suggested.is_ok() && targetCheck.is_ok() && missingSource->pseudo_legal(suggested, true)
                && missingSource->legal(suggested) && missingTarget->pseudo_legal(targetCheck, true)
                && missingTarget->legal(targetCheck))
            {
                missingSource->do_move(suggested);
                missingTarget->do_move(targetCheck);
                const auto sourceEscapes = generate_escape_moves(*missingSource);
                const auto targetEscapes = generate_escape_moves(*missingTarget);
                for (const Move targetEscape : targetEscapes.moves)
                {
                    bool match = false;
                    for (const Move sourceEscape : sourceEscapes.moves)
                        if (sourceEscape.to_sq() == targetEscape.to_sq()
                            && sourceEscape.is_drop() == targetEscape.is_drop()
                            && sourceEscape.moved_after_piece() == targetEscape.moved_after_piece()
                            && (sourceEscape.is_drop()
                                  ? sourceEscape.move_dropped_piece() == targetEscape.move_dropped_piece()
                                  : sourceEscape.from_sq() == targetEscape.from_sq()
                                      && sourceEscape.is_promote() == targetEscape.is_promote()))
                            match = true;
                    if (match)
                        continue;
                    missingTarget->do_move(targetEscape);
                    LoopToDominance loop;
                    unmatchedAncestors.allocate(missingTarget->board_key(), missingTarget->hand_of(BLACK), 2, loop)
                      .visiting = true;
                    missingTarget->undo_move(targetEscape);
                    markedUnmatched = true;
                    break;
                }
                missingTarget->undo_move(targetCheck);
                missingSource->undo_move(suggested);
            }
            auto repeatUnmatchedConfig = unmatchedConfig;
            repeatUnmatchedConfig.ancestor_paths = &unmatchedAncestors;
            const auto repeatUnmatched = guidedVerifier.verify_guided(*missingTarget, *missingSource,
                                                                      missingSourceTable, 100000, 9, nullptr,
                                                                      repeatUnmatchedConfig);
            auto repeatD2Config = d2Config;
            repeatD2Config.ancestor_paths = &unmatchedAncestors;
            const auto repeatD2 = guidedVerifier.verify_guided(*missingTarget, *missingSource, missingSourceTable,
                                                               100000, 9, nullptr, repeatD2Config);
            const auto limitedD2 = guidedVerifier.verify_guided(*missingTarget, *missingSource, missingSourceTable,
                                                                1, 9, nullptr, d2Config);
            bool validD2 = d2Unmatched.status == OracleVerifyStatus::Proven && d2Unmatched.line_complete
                        && !d2Unmatched.line.empty();
            std::size_t d2Applied = 0;
            for (const Move move : d2Unmatched.line)
            {
                if (!move.is_ok() || !missingTarget->pseudo_legal(move, true) || !missingTarget->legal(move)
                    || (missingTarget->side_to_move() == BLACK && !missingTarget->gives_check(move)))
                {
                    validD2 = false;
                    break;
                }
                missingTarget->do_move(move);
                ++d2Applied;
            }
            if (validD2)
            {
                const auto escapes = generate_escape_moves(*missingTarget);
                validD2 = escapes.in_check && escapes.moves.empty();
            }
            while (d2Applied)
                missingTarget->undo_move(d2Unmatched.line[--d2Applied]);
            bool validLine = unmatched.status == OracleVerifyStatus::Proven && unmatched.line_complete
                          && !unmatched.line.empty();
            std::size_t applied = 0;
            for (const Move move : unmatched.line)
            {
                if (!move.is_ok() || !missingTarget->pseudo_legal(move, true) || !missingTarget->legal(move)
                    || (missingTarget->side_to_move() == BLACK && !missingTarget->gives_check(move)))
                {
                    validLine = false;
                    break;
                }
                missingTarget->do_move(move);
                ++applied;
            }
            if (validLine)
            {
                const auto escapes = generate_escape_moves(*missingTarget);
                validLine = escapes.in_check && escapes.moves.empty();
            }
            while (applied)
                missingTarget->undo_move(unmatched.line[--applied]);
            tester.test("GPS guided oracle independently verifies an unmatched defense",
                        stored && validLine && markedUnmatched
                        && validD2 && repeatD2.status == OracleVerifyStatus::Incomplete
                        && limitedD2.status == OracleVerifyStatus::NodeLimit
                        && repeatUnmatched.status == OracleVerifyStatus::Incomplete
                        && rejectUnmatched.status == OracleVerifyStatus::Incomplete
                        && limitedUnmatched.status == OracleVerifyStatus::NodeLimit
                        && stoppedUnmatched.status == OracleVerifyStatus::Stopped
                        && missingSource->sfen() == beforeSource
                        && missingTarget->sfen() == beforeTarget);
        }
        {
            // muso004: 桂合いの証明を金合いに転用する際、本家は応手を
            // 対応づける前に１手詰めを確認する。証明元にはない打ち手もある。
            auto source = std::make_unique<Position>();
            auto target = std::make_unique<Position>();
            source->set("l1ks5/2p1l4/sl1pn4/2N1pB3/L1+B6/9/1pP6/9/9 b 2R2NP4g2s12p 13");
            target->set("l1ks5/2p1l4/sl1pg4/2N1pB3/L1+B6/9/1pP6/9/9 b 2R2NP3g2sn12p 13");
            const auto sourceBefore = source->sfen();
            const auto targetBefore = target->sfen();
            const auto sourceProof = find_three_ply_mate(*source, 100000);
            RecordTable hints(BLACK);
            const bool ready = sourceProof.status == ShortMateStatus::Found
                            && USIEngine::move(sourceProof.record.best_move) == "7e9c"
                            && hints.store(source->board_key(), sourceProof.record);
            OracleVerifierConfig config;
            config.osl_defense_one_ply = true;
            OracleProofVerifier verifier;
            const auto withD2 = verifier.verify_guided(*target, *source, hints, 100000, 3, nullptr, config);
            config.osl_defense_one_ply = false;
            const auto withoutD2 = verifier.verify_guided(*target, *source, hints, 100000, 3, nullptr, config);
            tester.test("GPS oracle D2 verifies muso004 interposition responses",
                        ready && withD2.status == OracleVerifyStatus::Proven
                        && withoutD2.status == OracleVerifyStatus::Incomplete
                        && source->sfen() == sourceBefore && target->sfen() == targetBefore);
        }
#if defined(GPS_DFPN_TRACE_COMPARE)
        {
            // 合駒を取った後、対象は銀、証明元は金を取る。
            // 合成キー経路が対象の捕獲駒で計算したキーを問い合わせることを確認する。
            struct QueryRecords {
                RecordTable& table;
                mutable std::vector<PredecessorKey> queries;
                Record probe(const Position& p) const { return table.probe(p); }
                Record probe(const HASH_KEY& board, Hand black, Hand white) const {
                    return table.probe(board, black, white);
                }
                Record find_proof_oracle(const HASH_KEY& board, Hand black, Hand white, Move move) const {
                    queries.push_back({board, {black, white}, BLACK});
                    return table.find_proof_oracle(board, black, white, move);
                }
            };
            auto source = std::make_unique<Position>();
            auto target = std::make_unique<Position>();
            source->set("l2skpR2/2p1lg3/sl1pg1+B2/2N1p4/L1+B6/9/1pP6/9/9 b R2NP2g2sn11p 17");
            target->set("l2skpR2/2p1ls3/sl1pg1+B2/2N1p4/L1+B6/9/1pP6/9/9 b R2NP3gsn11p 17");
            const auto sourceBefore = source->sfen();
            const auto targetBefore = target->sfen();
            const Move check = USIEngine::to_move(*target, "3c4b");
            bool ready = check.is_ok() && source->pseudo_legal(check, true) && source->legal(check)
                      && target->pseudo_legal(check, true) && target->legal(check) && target->gives_check(check);
            std::optional<PredecessorKey> expected;
            PredecessorKey physical{};
            if (ready)
            {
                const std::array<Hand, COLOR_NB> hands{source->hand_of(BLACK), source->hand_of(WHITE)};
                const auto afterCheck = successor_key(source->board_key(), hands, BLACK, check,
                                                      target->piece_on(check.to_sq()));
                source->do_move(check);
                target->do_move(check);
                const Move escape = USIEngine::to_move(*target, "5a4b");
                ready = afterCheck && escape.is_ok() && source->pseudo_legal(escape, true) && source->legal(escape)
                     && target->pseudo_legal(escape, true) && target->legal(escape);
                if (ready)
                {
                    expected = successor_key(afterCheck->board, afterCheck->stands, afterCheck->turn,
                                             escape, target->piece_on(escape.to_sq()));
                    source->do_move(escape);
                    physical = {source->board_key(), {source->hand_of(BLACK), source->hand_of(WHITE)}, BLACK};
                    source->undo_move(escape);
                }
                source->undo_move(check);
                target->undo_move(check);
            }
            RecordTable hints(BLACK);
            Record root(source->hand_of(BLACK), source->hand_of(WHITE));
            root.proof_disproof = ProofDisproof::checkmate();
            root.set_proof_pieces(HAND_ZERO);
            root.best_move = check;
            ready &= hints.store(source->board_key(), root);
            QueryRecords records{hints};
            BasicOracleProofVerifier<QueryRecords> verifier;
            OracleVerifierConfig config;
            config.osl_synthetic_oracle = true;
            config.osl_traceable_drops = true;
            config.osl_continue_after_unresolved = true;
            verifier.verify_guided(*target, *source, records, 10000, 5, nullptr, config);
            const bool foundSynthetic = expected && std::any_of(records.queries.begin(), records.queries.end(),
                [&](const PredecessorKey& key) { return key.board == expected->board && key.stands == expected->stands; });
            const bool distinct = expected && (expected->board != physical.board || expected->stands != physical.stands);
            const auto limited = verifier.verify_guided(*target, *source, records, 1, 5, nullptr, config);
            const auto shallow = verifier.verify_guided(*target, *source, records, 10000, 0, nullptr, config);
            std::atomic<bool> stopped{true};
            const auto stoppedResult = verifier.verify_guided(*target, *source, records, 10000, 5, &stopped, config);
            records.queries.clear();
            config.osl_synthetic_oracle = false;
            verifier.verify_guided(*target, *source, records, 10000, 5, nullptr, config);
            const bool foundPhysical = std::any_of(records.queries.begin(), records.queries.end(),
                [&](const PredecessorKey& key) { return key.board == physical.board && key.stands == physical.stands; });
            tester.test("GPS synthetic oracle rejects phantom capture source lookup",
                        ready && distinct && !foundSynthetic && foundPhysical
                        && limited.status == OracleVerifyStatus::NodeLimit
                        && shallow.status == OracleVerifyStatus::DepthLimit
                        && stoppedResult.status == OracleVerifyStatus::Stopped
                        && source->sfen() == sourceBefore && target->sfen() == targetBefore);
        }
        {
            auto defense = std::make_unique<Position>();
            defense->set("l2s5/2p1ksR2/sl1pl4/2N1pN3/L1+B6/9/1pP6/9/9 w RNPb4gsn12p 16");
            const auto before = defense->sfen();
            const auto escapes = generate_escape_moves(*defense);
            const auto numbers = OslPieceNumbers::from_position(*defense);
            const auto ordered = numbers ? osl_escape_dfpn_order(*defense, *numbers, escapes.moves) : std::nullopt;
            const std::vector<Move> expected{USIEngine::to_move(*defense, "5b5a"),
                                             USIEngine::to_move(*defense, "5b4a"),
                                             USIEngine::to_move(*defense, "5b4c")};
            tester.test("GPS oracle escape ordering matches muso004 king responses",
                        escapes.in_check && ordered && *ordered == expected && defense->sfen() == before);
        }
#endif
        {
            // muso008: 桂合いの証明を金合いに転用すると、金による飛車取りが新たに生じる。
            auto source = std::make_unique<Position>();
            auto target = std::make_unique<Position>();
            source->set("1p2lG1nn/R5gkp/6n2/5+Bl1L/6p1R/6g2/4+p2N1/9/5L3 b Bg4s14p 5");
            target->set("1p2lG1nn/R5gkp/6g2/5+Bl1L/6p1R/6g2/4+p2N1/9/5L3 b B4sn14p 5");
            const auto sourceBefore = source->sfen();
            const auto targetBefore = target->sfen();
            RecordTable hints(BLACK);
            const Move first = USIEngine::to_move(*source, "1d1b+");
            bool setup = first.is_ok() && source->pseudo_legal(first, true) && source->legal(first);
            if (setup)
            {
                Record hint(source->hand_of(BLACK), source->hand_of(WHITE));
                hint.proof_disproof = ProofDisproof::checkmate();
                hint.set_proof_pieces(HAND_ZERO);
                hint.best_move = first;
                setup &= hints.store(source->board_key(), hint);
                source->do_move(first);
                const Move escape = USIEngine::to_move(*source, "2b2c");
                setup &= escape.is_ok() && source->pseudo_legal(escape, true) && source->legal(escape);
                if (setup)
                {
                    source->do_move(escape);
                    const Move second = USIEngine::to_move(*source, "9b3b+");
                    Record hint2(source->hand_of(BLACK), source->hand_of(WHITE));
                    hint2.proof_disproof = ProofDisproof::checkmate();
                    hint2.set_proof_pieces(HAND_ZERO);
                    hint2.best_move = second;
                    setup &= second.is_ok() && hints.store(source->board_key(), hint2);
                    source->undo_move(escape);
                }
                source->undo_move(first);
            }
            OracleVerifierConfig config;
            config.one_ply_fallback = true;
            config.three_ply_fallback = true;
            config.verify_unmatched_defense = true;
            const auto proof = guidedVerifier.verify_guided(*target, *source, hints, 100000, 9, nullptr, config);
            config.verify_unmatched_defense = false;
            const auto without = guidedVerifier.verify_guided(*target, *source, hints, 100000, 9, nullptr, config);
            tester.test("GPS oracle verifies the extra gold defense in muso008",
                        setup && proof.status == OracleVerifyStatus::Proven
                        && without.status == OracleVerifyStatus::Incomplete
                        && source->sfen() == sourceBefore && target->sfen() == targetBefore);
        }
        {
            // muso008: 祖父局面の応手は証明済みでも、子の短手数証明は表にない。
            auto ancestor = std::make_unique<Position>();
            ancestor->set("1p2lk1nn/R2+B4p/5g3/5Ll1L/6p1R/6g2/4+p2N1/9/9 b B2g4sn14p 5");
            const Move previous = USIEngine::to_move(*ancestor, "6b6c");
            bool setup = previous.is_ok() && ancestor->pseudo_legal(previous, true) && ancestor->legal(previous);
            if (setup)
                ancestor->do_move(previous);
            const auto ancestorBefore = ancestor->sfen();
            const Move defense = USIEngine::to_move(*ancestor, "5a5b");
            const Move shared = USIEngine::to_move(*ancestor, "4a3a");
            auto current = std::make_unique<Position>();
            current->set("1p3k1nn/R3+B3p/5g3/5Ll1L/6p1R/6g2/4+p2N1/9/9 w BL2g4sn14p 8");
            const auto currentBefore = current->sfen();
            const Move recapture = make_move(SQ_63, SQ_52, B_HORSE);
            setup &= shared.is_ok() && current->pseudo_legal(shared, true) && current->legal(shared);
            RecordTable empty(BLACK);
            OracleVerifierConfig config;
            config.osl_attack_three_ply_precheck = true;
            const auto proof = verify_grandparent_oracle(*current, *ancestor, previous, defense, recapture,
                                                        shared, empty, 100000, 9, nullptr, config);
            BoundedArena sharedGrandparentArena(8 * 1024 * 1024);
            ConcurrentPositionRecordTable sharedGrandparentTable(sharedGrandparentArena, true);
            SharedPositionRecordView sharedGrandparentView(sharedGrandparentTable, BLACK);
            const auto sharedProof = verify_grandparent_oracle(*current, *ancestor, previous, defense, recapture,
                                                               shared, sharedGrandparentView, 100000, 9, nullptr, config);
            const auto limited = verify_grandparent_oracle(*current, *ancestor, previous, defense, recapture,
                                                          shared, empty, 1, 9, nullptr, config);
            std::atomic<bool> stopped{true};
            const auto stoppedProof = verify_grandparent_oracle(*current, *ancestor, previous, defense, recapture,
                                                               shared, empty, 100000, 9, &stopped, config);
            PathTable ancestors(BLACK);
            if (setup)
            {
                current->do_move(shared);
                LoopToDominance loop;
                ancestors.allocate(current->board_key(), current->hand_of(BLACK), 0, loop).visiting = true;
                current->undo_move(shared);
            }
            auto repeatConfig = config;
            repeatConfig.ancestor_paths = &ancestors;
            const auto repeated = verify_grandparent_oracle(*current, *ancestor, previous, defense, recapture,
                                                           shared, empty, 100000, 9, nullptr, repeatConfig);
            config.osl_attack_three_ply_precheck = false;
            const auto without = verify_grandparent_oracle(*current, *ancestor, previous, defense, recapture,
                                                          shared, empty, 100000, 9, nullptr, config);
            tester.test("GPS grandparent oracle prechecks target without a source record",
                        setup && proof.status == OracleVerifyStatus::Proven && proof.direct_short_proof
                        && sharedProof.status == proof.status && sharedProof.nodes == proof.nodes
                        && sharedProof.line == proof.line
                        && limited.status == OracleVerifyStatus::NodeLimit
                        && stoppedProof.status == OracleVerifyStatus::Stopped
                        && repeated.status == OracleVerifyStatus::Incomplete
                        && without.status == OracleVerifyStatus::Incomplete
                        && ancestor->sfen() == ancestorBefore && current->sfen() == currentBefore);
        }
        {
            // 合駒が歩から飛車に変わると、対象には証明元にない 2b4b がある。
            auto source = std::make_unique<Position>();
            auto target = std::make_unique<Position>();
            source->set("l2s2k2/2p4p1/sl1pl1G1+B/2N1p4/L8/9/1pP6/9/9 b 2NP2rb3g2sn11p 19");
            target->set("l2s2k2/2p4r1/sl1pl1G1+B/2N1p4/L8/9/1pP6/9/9 b 2NPrb3g2sn12p 19");
            const auto sourceBefore = source->sfen();
            const auto targetBefore = target->sfen();
            RecordTable hints(BLACK);
            const Move first = USIEngine::to_move(*source, "N*4c");
            bool setup = first.is_ok() && source->pseudo_legal(first, true) && source->legal(first);
            if (setup)
            {
                Record hint(source->hand_of(BLACK), source->hand_of(WHITE));
                hint.proof_disproof = ProofDisproof::checkmate();
                hint.set_proof_pieces(HAND_ZERO);
                hint.best_move = first;
                setup &= hints.store(source->board_key(), hint);
                source->do_move(first);
                const Move escape = USIEngine::to_move(*source, "3a4a");
                setup &= escape.is_ok() && source->pseudo_legal(escape, true) && source->legal(escape);
                if (setup)
                {
                    source->do_move(escape);
                    const Move second = USIEngine::to_move(*source, "P*4b");
                    Record nextHint(source->hand_of(BLACK), source->hand_of(WHITE));
                    nextHint.proof_disproof = ProofDisproof::checkmate();
                    nextHint.set_proof_pieces(HAND_ZERO);
                    nextHint.best_move = second;
                    setup &= second.is_ok() && hints.store(source->board_key(), nextHint);
                    source->undo_move(escape);
                }
                source->undo_move(first);
            }
            // 一つの応手が未確定でも、設定時は残りの応手を訪問する。
            RecordTable sparseHints(BLACK);
            Record rootHint(source->hand_of(BLACK), source->hand_of(WHITE));
            rootHint.proof_disproof = ProofDisproof::checkmate();
            rootHint.set_proof_pieces(HAND_ZERO);
            rootHint.best_move = first;
            const bool sparseStored = setup && sparseHints.store(source->board_key(), rootHint);
            const auto early = guidedVerifier.verify(*source, sparseHints, 1000, 9);
            PathTable continuedPaths(BLACK);
            OracleVerifierConfig continuedConfig;
            continuedConfig.ancestor_paths = &continuedPaths;
            continuedConfig.visit_paths = &continuedPaths;
            continuedConfig.osl_continue_after_unresolved = true;
            const auto continued = guidedVerifier.verify(*source, sparseHints, 1000, 9, nullptr, continuedConfig);
            const auto limitedContinue = guidedVerifier.verify(*source, sparseHints, early.nodes, 9, nullptr,
                                                                 continuedConfig);
            const auto* rootPath = continuedPaths.probe(source->board_key(), source->hand_of(BLACK));
            tester.test("GPS oracle continues after unresolved without claiming mate",
                        sparseStored && early.status == OracleVerifyStatus::Incomplete
                        && continued.status == OracleVerifyStatus::Incomplete
                        && !continued.record.proof_disproof.is_final() && continued.nodes > early.nodes
                        && limitedContinue.status == OracleVerifyStatus::NodeLimit
                        && rootPath && !rootPath->visiting && source->sfen() == sourceBefore);
            OracleVerifierConfig config;
            config.osl_defense_one_ply = true;
            config.osl_attack_three_ply_precheck = true;
            const auto prechecked = guidedVerifier.verify_guided(*target, *source, hints, 100000, 9, nullptr, config);
            const auto limited = guidedVerifier.verify_guided(*target, *source, hints, 1, 9, nullptr, config);
            std::atomic<bool> stopped{true};
            const auto stoppedResult = guidedVerifier.verify_guided(*target, *source, hints, 100000, 9, &stopped, config);
            PathTable ancestors(BLACK);
            std::vector<Move> ancestorMoves;
            bool marked = true;
            for (const char* text : {"N*4c", "3a4a", "P*4b", "2b4b"})
            {
                const Move move = USIEngine::to_move(*target, text);
                if (!move.is_ok() || !target->pseudo_legal(move, true) || !target->legal(move))
                {
                    marked = false;
                    break;
                }
                target->do_move(move);
                ancestorMoves.push_back(move);
            }
            if (marked)
            {
                LoopToDominance loop;
                ancestors.allocate(target->board_key(), target->hand_of(BLACK), 4, loop).visiting = true;
            }
            while (!ancestorMoves.empty())
            {
                target->undo_move(ancestorMoves.back());
                ancestorMoves.pop_back();
            }
            auto repeatConfig = config;
            repeatConfig.ancestor_paths = &ancestors;
            const auto repeated = guidedVerifier.verify_guided(*target, *source, hints, 100000, 9, nullptr, repeatConfig);
            auto withoutPrecheck = config;
            withoutPrecheck.osl_attack_three_ply_precheck = false;
            const auto rejected = guidedVerifier.verify_guided(*target, *source, hints, 100000, 9, nullptr,
                                                                 withoutPrecheck);
            bool valid = setup && prechecked.status == OracleVerifyStatus::Proven
                      && prechecked.line_complete && !prechecked.line.empty();
            std::size_t count = 0;
            for (Move move : prechecked.line)
            {
                if (!move.is_ok() || !target->pseudo_legal(move, true) || !target->legal(move)
                    || (target->side_to_move() == BLACK && !target->gives_check(move)))
                {
                    valid = false;
                    break;
                }
                target->do_move(move);
                ++count;
            }
            valid &= target->side_to_move() == WHITE && target->checkers()
                  && MoveList<LEGAL_ALL>(*target).size() == 0;
            while (count) target->undo_move(prechecked.line[--count]);
            tester.test("GPS oracle prechecks unmatched defense without source move",
                        valid && rejected.status == OracleVerifyStatus::Incomplete
                        && marked && repeated.status == OracleVerifyStatus::Incomplete
                        && limited.status == OracleVerifyStatus::NodeLimit
                        && stoppedResult.status == OracleVerifyStatus::Stopped
                        && source->sfen() == sourceBefore && target->sfen() == targetBefore);
        }
        pos_init("4k4/9/9/9/4r4/9/5g3/3P1P3/3LKL3 b GS 1");
        const auto blockingSfen = pos.sfen();
        const auto blockingKey = pos.key();
        const Move goldBlock = make_move_drop(GOLD, SQ_58, BLACK);
        const Move silverBlock = make_move_drop(SILVER, SQ_58, BLACK);
        bool blocksLegal = pos.checkers() && pos.pseudo_legal(goldBlock, true) && pos.legal(goldBlock)
                        && pos.pseudo_legal(silverBlock, true) && pos.legal(silverBlock);
        RecordTable blockingTable(WHITE);
        RecordTable blockingPriorityTable(WHITE);
        BoundedArena sharedBlockingArena(8 * 1024 * 1024);
        ConcurrentPositionRecordTable sharedBlockingTable(sharedBlockingArena, true);
        SharedPositionRecordView sharedBlockingView(sharedBlockingTable, WHITE);
        if (blocksLegal)
        {
            pos.do_move(goldBlock);
            const auto sourceMate = find_one_ply_mate(pos, 10000);
            blocksLegal &= sourceMate.status == ShortMateStatus::Found;
            if (sourceMate.status == ShortMateStatus::Found)
            {
                blocksLegal &= blockingTable.store(pos.board_key(), sourceMate.record);
                blocksLegal &= sharedBlockingView.store(pos.board_key(), sourceMate.record);
                Record matching = sourceMate.record;
                matching.last_move = silverBlock;
                Record other = matching;
                sub_hand(other.stands[BLACK], SILVER);
                add_hand(other.stands[WHITE], SILVER);
                other.last_move = goldBlock;
                other.best_move = Move::none();
                blocksLegal &= blockingPriorityTable.store(pos.board_key(), matching)
                            && blockingPriorityTable.store(pos.board_key(), other);
            }
            pos.undo_move(goldBlock);
        }
        const auto blockProof = verify_blocking_oracle(pos, goldBlock, silverBlock, blockingTable, 1000, 3);
        const auto sharedBlockProof = verify_blocking_oracle(pos, goldBlock, silverBlock, sharedBlockingView, 1000, 3);
        const auto blockPriorityProof = verify_blocking_oracle(pos, goldBlock, silverBlock,
                                                               blockingPriorityTable, 1000, 3);
        const auto blockNodes = verify_blocking_oracle(pos, goldBlock, silverBlock, blockingTable, 0, 3,
                                                        nullptr, {true});
        const auto blockDepth = verify_blocking_oracle(pos, goldBlock, silverBlock, blockingTable, 1000, 0,
                                                        nullptr, {true});
        const auto blockSame = verify_blocking_oracle(pos, goldBlock, goldBlock, blockingTable, 1000, 3);
        std::atomic<bool> blockStop{true};
        const auto blockStopped = verify_blocking_oracle(pos, goldBlock, silverBlock, blockingTable, 1000, 3,
                                                          &blockStop, {true});
        std::unique_ptr<Position> blockingSourceCache;
        const auto cachedBlock = verify_blocking_oracle(pos, goldBlock, silverBlock, blockingTable, 1000, 3,
                                                        nullptr, {}, &blockingSourceCache);
        const Position* cachedAddress = blockingSourceCache.get();
        const auto cachedSourceSfen = blockingSourceCache ? blockingSourceCache->sfen() : std::string();
        const auto cachedAgain = verify_blocking_oracle(pos, goldBlock, silverBlock, blockingTable, 1000, 3,
                                                        nullptr, {}, &blockingSourceCache);
        const auto cachedStopped = verify_blocking_oracle(pos, goldBlock, silverBlock, blockingTable, 1000, 3,
                                                          &blockStop, {}, &blockingSourceCache);
        tester.test("GPS blocking oracle reuses and restores the source position",
                    sharedBlockProof.status == blockProof.status && sharedBlockProof.nodes == blockProof.nodes
                    && sharedBlockProof.line == blockProof.line
                    && cachedAddress && cachedAddress == blockingSourceCache.get()
                    && blockingSourceCache->sfen() == cachedSourceSfen
                    && cachedBlock.status == blockProof.status && cachedAgain.status == blockProof.status
                    && cachedBlock.line == blockProof.line && cachedAgain.line == blockProof.line
                    && cachedBlock.nodes == blockProof.nodes && cachedAgain.nodes == blockProof.nodes
                    && cachedStopped.status == OracleVerifyStatus::Stopped
                    && pos.key() == blockingKey && pos.sfen() == blockingSfen);
        {
            // 同じ証明元に対し、異なる二種類の合駒を続けて検証する。
            auto parent = std::make_unique<Position>();
            parent->set("4k4/9/9/9/4r4/9/5g3/3P1P3/3LKL3 b GSP 1");
            const auto before = parent->sfen();
            const Move source = make_move_drop(GOLD, SQ_58, BLACK);
            const Move silver = make_move_drop(SILVER, SQ_58, BLACK);
            const Move pawn = make_move_drop(PAWN, SQ_58, BLACK);
            const bool legal = parent->checkers() && parent->pseudo_legal(source, true) && parent->legal(source)
                            && parent->pseudo_legal(silver, true) && parent->legal(silver)
                            && parent->pseudo_legal(pawn, true) && parent->legal(pawn);
            RecordTable empty(WHITE);
            OracleVerifierConfig config;
            config.osl_attack_three_ply_precheck = true;
            std::unique_ptr<Position> cache;
            const auto uncachedSilver = verify_blocking_oracle(*parent, source, silver, empty, 10000, 3, nullptr, config);
            const auto uncachedPawn = verify_blocking_oracle(*parent, source, pawn, empty, 10000, 3, nullptr, config);
            const auto cachedSilver = verify_blocking_oracle(*parent, source, silver, empty, 10000, 3, nullptr, config, &cache);
            const Position* address = cache.get();
            const auto saved = cache ? cache->sfen() : std::string();
            const auto cachedPawn = verify_blocking_oracle(*parent, source, pawn, empty, 10000, 3, nullptr, config, &cache);
            tester.test("GPS blocking source cache handles different interpositions",
                        legal && address && address == cache.get() && cache->sfen() == saved && parent->sfen() == before
                        && cachedSilver.status == uncachedSilver.status && cachedSilver.line == uncachedSilver.line
                        && cachedSilver.nodes == uncachedSilver.nodes && cachedPawn.status == uncachedPawn.status
                        && cachedPawn.line == uncachedPawn.line && cachedPawn.nodes == uncachedPawn.nodes);
        }
        RecordTable missingBlockingTable(WHITE);
        const auto blockMissing = verify_blocking_oracle(pos, goldBlock, silverBlock, missingBlockingTable, 1000, 3);
        OracleVerifierConfig precheckConfig;
        precheckConfig.osl_attack_three_ply_precheck = true;
        const auto precheckedBlock = verify_blocking_oracle(pos, goldBlock, silverBlock, missingBlockingTable,
                                                             10000, 3, nullptr, precheckConfig);
        RecordTable exploredBlockingTable(WHITE);
        bool exploredStored = blocksLegal;
        if (blocksLegal)
        {
            pos.do_move(silverBlock);
            Record explored(pos.hand_of(BLACK), pos.hand_of(WHITE));
            explored.node_count = 1;
            exploredStored = exploredBlockingTable.store(pos.board_key(), explored);
            pos.undo_move(silverBlock);
        }
        const auto precheckedExplored = verify_blocking_oracle(pos, goldBlock, silverBlock, exploredBlockingTable,
                                                               10000, 3, nullptr, precheckConfig);
        const auto precheckedLimited = verify_blocking_oracle(pos, goldBlock, silverBlock, missingBlockingTable,
                                                               1, 3, nullptr, precheckConfig);
        const auto precheckedStopped = verify_blocking_oracle(pos, goldBlock, silverBlock, missingBlockingTable,
                                                               10000, 3, &blockStop, precheckConfig);
        bool precheckedLine = blocksLegal && precheckedBlock.status == OracleVerifyStatus::Proven
                           && precheckedBlock.line_complete && !precheckedBlock.line.empty();
        if (precheckedLine)
        {
            pos.do_move(silverBlock);
            std::size_t applied = 0;
            for (Move move : precheckedBlock.line)
            {
                if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move))
                {
                    precheckedLine = false;
                    break;
                }
                pos.do_move(move);
                ++applied;
            }
            precheckedLine &= pos.checkers() && MoveList<LEGAL_ALL>(pos).size() == 0;
            while (applied) pos.undo_move(precheckedBlock.line[--applied]);
            pos.undo_move(silverBlock);
        }
        tester.test("GPS blocking oracle prechecks target with no source proof",
                    precheckedLine && precheckedBlock.direct_short_proof && !blockProof.direct_short_proof
                    && blockMissing.status == OracleVerifyStatus::Incomplete
                    && exploredStored && precheckedExplored.status == OracleVerifyStatus::Incomplete
                    && precheckedLimited.status == OracleVerifyStatus::NodeLimit
                    && precheckedStopped.status == OracleVerifyStatus::Stopped
                    && pos.key() == blockingKey && pos.sfen() == blockingSfen);
        const auto blockOtherSquare = verify_blocking_oracle(pos, goldBlock,
                                                              make_move_drop(SILVER, SQ_57, BLACK),
                                                              blockingTable, 1000, 3);
        bool blockLineValid = blockProof.status == OracleVerifyStatus::Proven && blockProof.line.size() == 1;
        if (blocksLegal && blockLineValid)
        {
            pos.do_move(silverBlock);
            const Move reply = blockProof.line[0];
            blockLineValid = reply.is_ok() && pos.pseudo_legal(reply, true) && pos.legal(reply)
                          && pos.gives_check(reply);
            if (blockLineValid)
            {
                pos.do_move(reply);
                blockLineValid = pos.checkers() && MoveList<LEGAL_ALL>(pos).size() == 0;
                pos.undo_move(reply);
            }
            pos.undo_move(silverBlock);
        }
        tester.test("GPS blocking oracle verifies another interposition",
                    blocksLegal && blockProof.status == OracleVerifyStatus::Proven
                    && blockProof.record.proof_disproof.is_checkmate_success()
                    && blockProof.record.pieces_type == RecordBase::PiecesType::Proof
                    && blockLineValid && blockProof.line.size() == 1
                    && blockMissing.status == OracleVerifyStatus::Incomplete
                    && blockOtherSquare.status == OracleVerifyStatus::Incomplete
                    && blockNodes.status == OracleVerifyStatus::NodeLimit
                    && blockDepth.status == OracleVerifyStatus::DepthLimit
                    && blockSame.status == OracleVerifyStatus::Incomplete
                    && blockStopped.status == OracleVerifyStatus::Stopped
                    && pos.key() == blockingKey && pos.sfen() == blockingSfen);
        tester.test("GPS blocking oracle uses target move to select proof",
                    blocksLegal && blockPriorityProof.status == OracleVerifyStatus::Proven
                    && blockPriorityProof.line == blockProof.line
                    && pos.key() == blockingKey && pos.sfen() == blockingSfen);
        auto gp = std::make_unique<Position>();
        gp->set("4k4/9/9/9/4r4/9/5g3/3P1P3/3LKL3 b GS 1");
        const auto gpSfen = gp->sfen();
        const auto gpKey = gp->key();
        const Move gpPreviousCheck = make_move(SQ_54, SQ_55, W_ROOK);
        const Move gpDefense = make_move_drop(GOLD, SQ_57, BLACK);
        const Move gpRecapture = make_move(SQ_55, SQ_57, W_ROOK);
        const Move gpSharedEscape = make_move_drop(SILVER, SQ_58, BLACK);
        RecordTable gpTable(WHITE);
        RecordTable gpPriorityTable(WHITE);
        bool gpSourceValid = gp->checkers() && gp->pseudo_legal(gpSharedEscape, true) && gp->legal(gpSharedEscape)
                          && gp->pseudo_legal(gpDefense, true) && gp->legal(gpDefense);
        if (gpSourceValid)
        {
            gp->do_move(gpSharedEscape);
            const Move oracleRookCheck = make_move(SQ_55, SQ_58, W_ROOK);
            Record source(gp->hand_of(BLACK), gp->hand_of(WHITE));
            gpSourceValid &= gp->pseudo_legal(oracleRookCheck, true) && gp->legal(oracleRookCheck)
                          && gp->gives_check(oracleRookCheck);
            if (gpSourceValid)
            {
                const Piece captured = gp->piece_on(oracleRookCheck.to_sq());
                gp->do_move(oracleRookCheck);
                Record leaf(gp->hand_of(BLACK), gp->hand_of(WHITE));
                gpSourceValid &= set_defense_leaf(*gp, generate_escape_moves(*gp), leaf);
                gp->undo_move(oracleRookCheck);
                if (gpSourceValid)
                {
                    set_checkmate_attack(source, WHITE, leaf, oracleRookCheck, captured);
                    gpSourceValid &= gpTable.store(gp->board_key(), source);
                    source.last_move = gpSharedEscape;
                    Record other = source;
                    sub_hand(other.stands[BLACK], GOLD);
                    add_hand(other.stands[WHITE], GOLD);
                    other.last_move = Move::none();
                    other.best_move = Move::none();
                    gpSourceValid &= gpPriorityTable.store(gp->board_key(), source)
                                  && gpPriorityTable.store(gp->board_key(), other);
                }
            }
            gp->undo_move(gpSharedEscape);
        }
        auto gpCurrent = std::make_unique<Position>();
        gpCurrent->copy_from(*gp);
        if (gpSourceValid)
        {
            gpCurrent->do_move(gpDefense);
            gpSourceValid &= gpCurrent->pseudo_legal(gpRecapture, true) && gpCurrent->legal(gpRecapture)
                          && gpCurrent->gives_check(gpRecapture);
            if (gpSourceValid)
                gpCurrent->do_move(gpRecapture);
        }
        const auto gpCurrentSfen = gpCurrent->sfen();
        const auto gpCurrentKey = gpCurrent->key();
        const auto gpProof = verify_grandparent_oracle(*gpCurrent, *gp, gpPreviousCheck, gpDefense,
                                                       gpRecapture, gpSharedEscape, gpTable, 1000, 3);
        const auto gpPriorityProof = verify_grandparent_oracle(*gpCurrent, *gp, gpPreviousCheck, gpDefense,
                                                               gpRecapture, gpSharedEscape, gpPriorityTable, 1000, 3);
        const auto gpNodes = verify_grandparent_oracle(*gpCurrent, *gp, gpPreviousCheck, gpDefense,
                                                       gpRecapture, gpSharedEscape, gpTable, 0, 3);
        const auto gpWrong = verify_grandparent_oracle(*gpCurrent, *gp, make_move(SQ_53, SQ_54, W_ROOK),
                                                       gpDefense, gpRecapture, gpSharedEscape, gpTable, 1000, 3);
        std::atomic<bool> gpStop{true};
        const auto gpStopped = verify_grandparent_oracle(*gpCurrent, *gp, gpPreviousCheck, gpDefense,
                                                         gpRecapture, gpSharedEscape, gpTable, 1000, 3, &gpStop);
        const auto gpDepth = verify_grandparent_oracle(*gpCurrent, *gp, gpPreviousCheck, gpDefense,
                                                       gpRecapture, gpSharedEscape, gpTable, 1000, 0);
        RecordTable gpEmpty(WHITE);
        const auto gpMissing = verify_grandparent_oracle(*gpCurrent, *gp, gpPreviousCheck, gpDefense,
                                                         gpRecapture, gpSharedEscape, gpEmpty, 1000, 3);
        const auto gpUnavailable = verify_grandparent_oracle(*gpCurrent, *gp, gpPreviousCheck, gpDefense,
                                                             gpRecapture, make_move_drop(GOLD, SQ_58, BLACK),
                                                             gpTable, 1000, 3);
        auto gpDifferent = std::make_unique<Position>();
        gpDifferent->set("4k4/9/P8/9/9/9/4rg3/3P1P3/3LKL3 b Sg 3");
        const auto gpDifferentSfen = gpDifferent->sfen();
        const auto gpDifferentKey = gpDifferent->key();
        const auto gpMismatch = verify_grandparent_oracle(*gpDifferent, *gp, gpPreviousCheck, gpDefense,
                                                          gpRecapture, gpSharedEscape, gpTable, 1000, 3);
        const Move badDestination(u32(127) + (u32(SQ_55) << 7) + (u32(W_ROOK) << 16));
        const Move badOrigin(u32(SQ_57) + (u32(127) << 7) + (u32(W_ROOK) << 16));
        const Move badDrop(u32(SQ_58) + (u32(KING) << 7) + MOVE_DROP + (u32(B_KING) << 16));
        const auto gpBadCheck = verify_grandparent_oracle(*gpCurrent, *gp, badDestination, gpDefense,
                                                          gpRecapture, gpSharedEscape, gpTable, 1000, 3);
        const auto gpBadDefense = verify_grandparent_oracle(*gpCurrent, *gp, gpPreviousCheck, badOrigin,
                                                            gpRecapture, gpSharedEscape, gpTable, 1000, 3);
        const auto gpBadDrop = verify_grandparent_oracle(*gpCurrent, *gp, gpPreviousCheck, gpDefense,
                                                         gpRecapture, badDrop, gpTable, 1000, 3);
        PathTable gpAncestors(WHITE);
        OracleVerifyResult gpAncestorResult;
        {
            gpCurrent->do_move(gpSharedEscape);
            NodeVisit visiting(gpAncestors, gpCurrent->board_key(), gpCurrent->hand_of(BLACK), 0);
            gpCurrent->undo_move(gpSharedEscape);
            gpAncestorResult = verify_grandparent_oracle(*gpCurrent, *gp, gpPreviousCheck, gpDefense,
                                                        gpRecapture, gpSharedEscape, gpTable, 1000, 3,
                                                        nullptr, {true, &gpAncestors});
        }
        bool gpLineValid = gpProof.status == OracleVerifyStatus::Proven && gpProof.line.size() == 1;
        if (gpLineValid)
        {
            gpCurrent->do_move(gpSharedEscape);
            const Move move = gpProof.line[0];
            gpLineValid = move.is_ok() && gpCurrent->pseudo_legal(move, true) && gpCurrent->legal(move)
                       && gpCurrent->gives_check(move);
            if (gpLineValid)
            {
                gpCurrent->do_move(move);
                gpLineValid = gpCurrent->checkers() && MoveList<LEGAL_ALL>(*gpCurrent).size() == 0;
                gpCurrent->undo_move(move);
            }
            gpCurrent->undo_move(gpSharedEscape);
        }
        tester.test("GPS grandparent oracle verifies the shared defense",
                    gpSourceValid && gpProof.status == OracleVerifyStatus::Proven
                    && gpProof.record.proof_disproof.is_checkmate_success()
                    && gpLineValid && gpProof.line.size() == 1
                    && gpProof.line[0] == make_move(SQ_57, SQ_58, W_ROOK)
                    && gpNodes.status == OracleVerifyStatus::NodeLimit
                    && gpDepth.status == OracleVerifyStatus::DepthLimit
                    && gpMissing.status == OracleVerifyStatus::Incomplete
                    && gpUnavailable.status == OracleVerifyStatus::Incomplete
                    && gpMismatch.status == OracleVerifyStatus::Incomplete
                    && gpBadCheck.status == OracleVerifyStatus::Incomplete
                    && gpBadDefense.status == OracleVerifyStatus::Incomplete
                    && gpBadDrop.status == OracleVerifyStatus::Incomplete
                    && gpAncestorResult.status == OracleVerifyStatus::Incomplete
                    && gpDifferent->key() == gpDifferentKey && gpDifferent->sfen() == gpDifferentSfen
                    && gpWrong.status == OracleVerifyStatus::Incomplete
                    && gpStopped.status == OracleVerifyStatus::Stopped
                    && gp->key() == gpKey && gp->sfen() == gpSfen
                    && gpCurrent->key() == gpCurrentKey && gpCurrent->sfen() == gpCurrentSfen);
        tester.test("GPS grandparent oracle uses source move to select proof",
                    gpSourceValid && gpPriorityProof.status == OracleVerifyStatus::Proven
                    && gpPriorityProof.line == gpProof.line
                    && gp->key() == gpKey && gp->sfen() == gpSfen
                    && gpCurrent->key() == gpCurrentKey && gpCurrent->sfen() == gpCurrentSfen);
        pos_init("4k4/9/9/9/9/9/9/9/4K4 b - 1");
        const auto noCheckNode = prepare_defense_node(pos, defenseRecords, defensePaths, rootPath);
        tester.test("GPS defense node distinguishes no check", noCheckNode.status == DefenseNodeStatus::NotInCheck);
        ExperimentalSolver experimental;
        const auto noMateSfen = pos.sfen();
        const auto noMateKey = pos.key();
        const auto experimentalNoMate = experimental.search(pos, 10000, 20);
        tester.test("GPS experimental solver recognizes no checking moves",
                    experimentalNoMate.status == ExperimentalStatus::Complete
                    && experimentalNoMate.record.proof_disproof == ProofDisproof::no_checkmate()
                    && pos.key() == noMateKey && pos.sfen() == noMateSfen);
        ShortSearchConfig partialConfig;
        partialConfig.osl_partial_defense = true;
        pos_init("4k4/9/9/9/9/9/9/9/4K4 b RBGSNLP 1");
        const auto partialSfen = pos.sfen();
        const auto partialKey = pos.key();
        const auto partialMate = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, partialConfig);
        const auto partialMateIterated = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, partialConfig,
                                                              nullptr, nullptr, nullptr, {32});
        const auto partialLimited = experimental.search(pos, 1, 50, 0, nullptr, {}, {}, {}, partialConfig);
        const auto partialRepeated = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, partialConfig);
        tester.test("GPS reused child buffers preserve search after node limit",
                    partialLimited.status == ExperimentalStatus::NodeLimit
                    && partialRepeated.status == partialMate.status
                    && partialRepeated.nodes == partialMate.nodes
                    && partialRepeated.record.proof_disproof == partialMate.record.proof_disproof
                    && partialRepeated.record.best_move == partialMate.record.best_move
                    && pos.key() == partialKey && pos.sfen() == partialSfen);
        tester.test("GPS partial defense widens before proving mate",
                    partialMate.status == ExperimentalStatus::Complete
                    && partialMate.record.proof_disproof.is_checkmate_success()
                    && partialMate.partial_defense_nodes > 0 && partialMate.partial_defense_widened > 0
                    && partialMateIterated.status == ExperimentalStatus::Complete
                    && partialMateIterated.record.proof_disproof.is_checkmate_success()
                    && partialMateIterated.root_iterations > 1 && partialMateIterated.partial_defense_widened > 0
                    && pos.key() == partialKey && pos.sfen() == partialSfen);
        const auto partialMateTree = experimental.search(pos, 5000, 50, 10000, nullptr, {}, {}, {}, partialConfig);
        std::size_t sharedSearchBytes = 32 * 1024 * 1024;
#if defined(GPS_DFPN_TRACE_COMPARE)
        // 長い比較問題では、通常テストの共有表32 MiBが先に尽きる。
        // 比較ビルドだけで容量を拡張でき、実用エンジンのHash設定には影響しない。
        if (const char* arenaMiB = std::getenv("GPS_DFPN_COMPARE_ARENA_MIB"))
        {
            const auto value = std::strtoull(arenaMiB, nullptr, 10);
            if (value >= 32 && value <= 4096)
                sharedSearchBytes = std::size_t(value) * 1024 * 1024;
        }
#endif
        BoundedArena sharedSearchArena(sharedSearchBytes);
        ConcurrentPositionRecordTable sharedSearchTable(sharedSearchArena);
        BasicExperimentalSolver<SharedPositionRecordView> sharedSearch(&sharedSearchTable);
        const auto sharedPartialMate = sharedSearch.search(pos, 5000, 50, 10000, nullptr, {}, {}, {}, partialConfig);
        const auto partialTreeResult = make_engine_result(pos, partialMateTree);
        tester.test("GPS partial defense proof tree checks all escapes",
                    partialMateTree.status == ExperimentalStatus::Complete
                    && partialMateTree.record.proof_disproof.is_checkmate_success()
                    && partialMateTree.nodes == partialMate.nodes && partialMateTree.proof_tree_nodes > 0
                    && sharedPartialMate.status == partialMateTree.status
                    && sharedPartialMate.nodes == partialMateTree.nodes
                    && sharedPartialMate.record.proof_disproof == partialMateTree.record.proof_disproof
                    && sharedPartialMate.line.status == partialMateTree.line.status
                    && sharedPartialMate.line.moves == partialMateTree.line.moves
                    && sharedPartialMate.proof_tree_nodes == partialMateTree.proof_tree_nodes
                    && partialMateTree.line.status == ProofLineStatus::Complete
                    && partialTreeResult.status == EngineResultStatus::Mate
                    && pos.key() == partialKey && pos.sfen() == partialSfen);
#if defined(USE_MATE_DFPN)
        ExperimentalEngineSolver stagedInterface(ExperimentalEngineMode::Staged);
        stagedInterface.alloc(8);
        stagedInterface.set_max_game_ply(pos.game_ply() + 49);
        const auto stagedMove = stagedInterface.mate_dfpn(pos, 5000);
        const auto stagedPv = stagedInterface.get_pv();
        tester.test("GPS staged engine adapter uses partial defense search",
                    stagedMove.is_ok() && !stagedPv.empty() && stagedPv.front() == stagedMove
                    && stagedInterface.get_nodes_searched() == partialMate.nodes
                    && stagedPv == partialMate.line.moves && pos.key() == partialKey && pos.sfen() == partialSfen);
#endif // defined(USE_MATE_DFPN)
        pos_init("pk7/9/G8/2LKP4/9/9/9/9/9 b Bn 1");
        const auto partialEmptySfen = pos.sfen();
        const auto partialEmptyKey = pos.key();
        const auto partialEmpty = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, partialConfig);
        tester.test("GPS partial defense widens empty cheap escape lists",
                    partialEmpty.status == ExperimentalStatus::Complete
                    && partialEmpty.record.proof_disproof.is_checkmate_success()
                    && partialEmpty.partial_defense_empty > 0
                    && pos.key() == partialEmptyKey && pos.sfen() == partialEmptySfen);
        // 既存の詰将棋エンジン用局面集にある、複数の合駒を含む問題。
        pos_init("4k4/9/PPPPPPPPP/9/9/9/9/9/9 b B4L2rb4g4s4n9p 1");
        const auto multiBlockSfen = pos.sfen();
        const auto multiBlockKey = pos.key();
        const auto multiBlock = experimental.search(pos, 10000, 50, 100000, nullptr, {}, {}, {}, partialConfig);
        const auto multiBlockResult = make_engine_result(pos, multiBlock);
        tester.test("GPS partial defense proves a multi-block mate from the mate engine corpus",
                    multiBlock.status == ExperimentalStatus::Complete
                    && multiBlock.record.proof_disproof.is_checkmate_success()
                    && multiBlock.partial_defense_widened > 0 && multiBlock.partial_defense_empty > 0
                    && multiBlock.line.status == ProofLineStatus::Complete && multiBlock.line.moves.size() >= 9
                    && multiBlockResult.status == EngineResultStatus::Mate
                    && pos.key() == multiBlockKey && pos.sfen() == multiBlockSfen);
        pos_init("9/9/7R1/9/6R2/5k3/7L1/9/7LK b P 1");
        const auto dagSearchSfen = pos.sfen();
        const auto dagSearchKey = pos.key();
        auto dagConfig = partialConfig;
        dagConfig.osl_dag_tracing = true;
        const auto dagSearch = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, dagConfig);
        sharedSearchTable.clear();
        const auto sharedDagSearch = sharedSearch.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, dagConfig);
        const auto dagSearchResult = make_engine_result(pos, dagSearch);
        std::atomic<bool> dagStop{true};
        const auto dagStopped = experimental.search(pos, 5000, 50, 0, &dagStop, {}, {}, {}, dagConfig);
        const auto dagRepeated = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, dagConfig);
        tester.test("GPS partial defense traces a DAG while proving mate",
                    dagSearch.status == ExperimentalStatus::Complete
                    && dagSearch.record.proof_disproof.is_checkmate_success()
                    && dagSearch.dag_trace_attempts > 0 && dagSearch.dag_trace_found > 0
                    && sharedDagSearch.status == dagSearch.status && sharedDagSearch.nodes == dagSearch.nodes
                    && sharedDagSearch.record.proof_disproof == dagSearch.record.proof_disproof
                    && sharedDagSearch.dag_trace_found == dagSearch.dag_trace_found
                    && sharedDagSearch.line.status == dagSearch.line.status && sharedDagSearch.line.moves == dagSearch.line.moves
                    && dagSearch.line.status == ProofLineStatus::Complete
                    && dagSearchResult.status == EngineResultStatus::Mate
                    && dagStopped.status == ExperimentalStatus::Stopped
                    && dagRepeated.status == dagSearch.status && dagRepeated.nodes == dagSearch.nodes
                    && dagRepeated.dag_trace_found == dagSearch.dag_trace_found
                    && pos.key() == dagSearchKey && pos.sfen() == dagSearchSfen);
#if defined(USE_MATE_DFPN)
        ExperimentalEngineSolver dagInterface(ExperimentalEngineMode::Dag);
        dagInterface.alloc(8);
        dagInterface.set_max_game_ply(pos.game_ply() + 49);
        const auto dagMove = dagInterface.mate_dfpn(pos, 5000);
        tester.test("GPS DAG engine adapter uses the tested configuration",
                    dagMove.is_ok() && !dagSearch.line.moves.empty() && dagMove == dagSearch.line.moves.front()
                    && dagInterface.get_pv() == dagSearch.line.moves && dagInterface.get_nodes_searched() == dagSearch.nodes
                    && pos.key() == dagSearchKey && pos.sfen() == dagSearchSfen);
#endif // defined(USE_MATE_DFPN)
        pos_init("9/9/1k1b1g3/gl7/2b6/n1K6/2G6/1S7/r8 w p 1");
        const auto finalDagSfen = pos.sfen();
        const auto finalDagKey = pos.key();
        const auto finalDagSearch = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, dagConfig);
        tester.test("GPS partial defense traces a selected child before returning",
                    finalDagSearch.status == ExperimentalStatus::Complete
                    && finalDagSearch.record.proof_disproof.is_checkmate_success()
                    && finalDagSearch.dag_final_attempts > 0 && finalDagSearch.dag_final_found > 0
                    && finalDagSearch.dag_self_attempts > 0 && finalDagSearch.dag_self_found > 0
                    && make_engine_result(pos, finalDagSearch).status == EngineResultStatus::Mate
                    && pos.key() == finalDagKey && pos.sfen() == finalDagSfen);
        pos_init("9/9/9/6K2/5R3/7k1/4S4/5g3/4S3N b P 1");
        const auto partialNoMateSfen = pos.sfen();
        const auto partialNoMateKey = pos.key();
        const auto partialNoMate = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, partialConfig);
        sharedSearchTable.clear();
        const auto sharedPartialNoMate = sharedSearch.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, partialConfig);
        tester.test("GPS partial defense preserves a non-mate with empty cheap escapes",
                    partialNoMate.status == ExperimentalStatus::Complete
                    && partialNoMate.record.proof_disproof.is_checkmate_fail()
                    && sharedPartialNoMate.status == partialNoMate.status && sharedPartialNoMate.nodes == partialNoMate.nodes
                    && sharedPartialNoMate.record.proof_disproof == partialNoMate.record.proof_disproof
                    && !partialNoMate.record.proof_disproof.is_loop_detection()
                    && partialNoMate.partial_defense_nodes > 0 && partialNoMate.partial_defense_empty > 0
                    && pos.key() == partialNoMateKey && pos.sfen() == partialNoMateSfen);
        {
            // muso004の3,338回目。本家のA3_GOLDはP*8dで詰みを証明する。
            pos_init("l2s5/2p1l+R3/sk1p5/2NBp4/Ll+B3+r2/9/1pP6/9/9 b GN2P3g2s2n11p 13");
            const auto sfen = pos.sfen();
            const auto key = pos.key();
            ShortSearchConfig goldConfig;
            goldConfig.osl_attack_three_ply_gold = true;
            goldConfig.osl_history_order = true;
            const auto goldProof = experimental.search(pos, 100000, 50, 0, nullptr, {}, {}, {}, goldConfig);
            tester.test("GPS A3 gold search proves muso004 position",
                        goldProof.status == ExperimentalStatus::Complete
                        && goldProof.record.proof_disproof.is_checkmate_success()
                        && goldProof.record.best_move == make_move_drop(PAWN, SQ_84, BLACK)
                        && pos.key() == key && pos.sfen() == sfen);
        }
        {
            // muso004の合駒シミュレーション中に現れる局面。本家の固定深さ
            // 探索も N*6e で詰みと返す。既存の通常探索用1手詰めは変更しない。
            pos_init("l2s5/2p1l4/slk2N3/2Npp+R3/L1+B1B1+r2/9/1pP6/9/9 b NP4g2sn12p 7");
            const auto sfen = pos.sfen();
            const auto key = pos.key();
            const Move expected = make_move_drop(KNIGHT, SQ_65, BLACK);
            const auto proof = find_three_ply_mate(pos, 100000);
            tester.test("GPS three-ply search matches muso004 oracle precheck",
                        proof.status == ShortMateStatus::Found && proof.record.best_move == expected
                        && proof.record.proof_disproof.is_checkmate_success()
                        && pos.key() == key && pos.sfen() == sfen);
        }
#if defined(GPS_DFPN_TRACE_COMPARE)
        {
            // muso007: 6b6a+ 5a6a は祖先と同じ盤面で、攻方の持駒が減る。
            // 本家の固定深さ検査は祖先経路を見ず、経路込みではこの証明を使えない。
            auto a3pos = std::make_unique<Position>();
            bool ready = !a3pos->set("n3k4/3Rp4/9/1BR6/pn2N4/5P3/3P5/9/9 b Gb3g4sn4l14p 1").has_value();
            const auto before = a3pos->sfen();
            const Move check = USIEngine::to_move(*a3pos, "6b6a+");
            ready &= check.is_ok() && a3pos->pseudo_legal(check, true) && a3pos->legal(check);
            PathTable ancestors(BLACK);
            if (ready)
            {
                a3pos->do_move(check);
                const Move escape = USIEngine::to_move(*a3pos, "5a6a");
                ready &= escape.is_ok() && a3pos->pseudo_legal(escape, true) && a3pos->legal(escape);
                if (ready)
                {
                    a3pos->do_move(escape);
                    Hand prior = a3pos->hand_of(BLACK);
                    add_hand(prior, ROOK);
                    LoopToDominance loop;
                    ancestors.allocate(a3pos->board_key(), prior, 0, loop).visiting = true;
                    a3pos->undo_move(escape);
                }
                a3pos->undo_move(check);
            }
            const auto numbers = OslPieceNumbers::from_position(*a3pos);
            const auto unrestricted = find_three_ply_mate(*a3pos, 100000, nullptr, {}, nullptr,
                                                           numbers ? &*numbers : nullptr, nullptr, true, true);
            const auto guarded = find_three_ply_mate(*a3pos, 100000, nullptr, {}, &ancestors,
                                                     numbers ? &*numbers : nullptr, nullptr, true, true);
            tester.test("GPS OSL A3 muso007 distinguishes ancestor dominance",
                        ready && unrestricted.status == ShortMateStatus::Found
                        && USIEngine::move(unrestricted.record.best_move) == "6b6a+"
                        && guarded.status == ShortMateStatus::NotFound && a3pos->sfen() == before);
        }
#endif
        {
            // muso004: 本家のD2はこの6d5cを候補にせず、未確定を返す。
            // 全王手を調べる1手探索と、OSL候補条件つきの試験探索を分けて確認する。
            pos_init("l2s5/2pkl+R3/sl7/3+Bp4/L3B1+r2/9/1pP6/9/9 b 3N2P4g2sn12p 9");
            const auto before = pos.sfen();
            const auto full = find_one_ply_mate(pos, 10000);
            const auto filtered = find_one_ply_mate(pos, 10000, nullptr, {}, nullptr, nullptr, nullptr, nullptr, true);
            tester.test("GPS OSL immediate filter matches muso004 D2 candidate",
                        full.status == ShortMateStatus::Found && USIEngine::move(full.record.best_move) == "6d5c"
                        && filtered.status == ShortMateStatus::NotFound && pos.sfen() == before);
        }
        {
            // muso004の合駒再利用: 本家は金を必要駒に含めるが、全合法応手を
            // 調べる３手探索では、攻方に金がない局面も同じ初手で詰む。
            pos_init("l1ks5/2p6/sl1pl4/2N1p4/L1+B6/9/1pP6/9/9 b RS2NPrb4gsn12p 13");
            const auto before = pos.sfen();
            const auto proof = find_three_ply_mate(pos, 100000);
            tester.test("GPS three-ply proof verifies muso004 without gold",
                        proof.status == ShortMateStatus::Found && proof.proof_plies <= 3
                        && USIEngine::move(proof.record.best_move) == "7e9c"
                        && proof.record.proof_pieces() == HAND_ZERO && pos.sfen() == before);
            pos_init("l1ks5/2p6/sl1pl4/2N1p4/L1+B6/9/1pP6/9/9 b 2rb4g2s3n13p 13");
            const auto noHandSfen = pos.sfen();
            const auto noHandProof = find_three_ply_mate(pos, 100000);
            tester.test("GPS three-ply proof verifies muso004 without attack hand",
                        noHandProof.status == ShortMateStatus::Found && noHandProof.proof_plies <= 3
                        && USIEngine::move(noHandProof.record.best_move) == "7e9c"
                        && noHandProof.record.proof_pieces() == HAND_ZERO && pos.sfen() == noHandSfen);
            pos_init("l1ks5/2p6/sl1pl4/2N1p4/L1+B6/9/1pP6/9/9 b RG2NPrb3g2sn12p 13");
            const auto ordered = find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, nullptr, nullptr, true);
            tester.test("GPS OSL three-ply order uses gold in muso004 proof",
                        ordered.status == ShortMateStatus::Found && USIEngine::move(ordered.record.best_move) == "7e9c"
                        && hand_count(ordered.record.proof_pieces(), GOLD) == 1);
        }
        {
            // なのは問題集muso004。通常表と共有表の結果・探索統計を照合する。
            // ノード上限に達する場合、この比較だけでは探索順の一致は保証できない。
#if defined(GPS_DFPN_TRACE_COMPARE)
            const char* compareSfen = std::getenv("GPS_DFPN_COMPARE_SFEN");
            pos_init(compareSfen ? compareSfen : "l2sk4/2p1l4/sl1p5/4p+R3/L1+B3+r2/9/1pP6/9/9 b B3NP4g2sn12p 1");
#else
            pos_init("l2sk4/2p1l4/sl1p5/4p+R3/L1+B3+r2/9/1pP6/9/9 b B3NP4g2sn12p 1");
#endif
            const auto before = pos.sfen();
            const auto key = pos.key();
            auto config = staged_three_ply_config();
#if defined(GPS_DFPN_TRACE_COMPARE)
            if (std::getenv("GPS_DFPN_OSL_ORDER")) {
                config.osl_history_order = true;
                config.defense_three_ply = false;
                config.defense_quick_only = false;
                config.osl_fixed_depth_estimate = true;
                config.osl_no_store_attack_leaf = true;
                config.osl_no_store_defense_leaf = true;
                // 本家の固定深さ探索との差を調べる検証用の切り替え。
                config.oracle_osl_attack_three_ply_precheck = std::getenv("GPS_DFPN_OSL_A3");
                // 本家のオラクル根では短手数探索の直接結果を局面表に保存しない。
                config.oracle_osl_skip_store_short_proof = std::getenv("GPS_DFPN_OSL_ORACLE_SKIP_SHORT_STORE");
                config.oracle_osl_continue_after_unresolved = std::getenv("GPS_DFPN_OSL_TRACEABLE");
                config.oracle_osl_traceable_drops = config.oracle_osl_continue_after_unresolved;
                config.oracle_record_paths = std::getenv("GPS_DFPN_OSL_PATHS");
                config.oracle_store_intermediate = std::getenv("GPS_DFPN_OSL_ORACLE_STORE");
                config.oracle_osl_defense_one_ply = std::getenv("GPS_DFPN_OSL_ORACLE_D2");
                config.oracle_osl_immediate_order = std::getenv("GPS_DFPN_OSL_ORACLE_IMMEDIATE_ORDER");
                config.oracle_reuse_unbounded_defense = std::getenv("GPS_DFPN_OSL_ORACLE_REUSE");
                config.oracle_reuse_unbounded_attack = std::getenv("GPS_DFPN_OSL_ORACLE_REUSE_ATTACK");
                config.oracle_reuse_solved = std::getenv("GPS_DFPN_OSL_ORACLE_REUSE_SOLVED");
                config.oracle_proof_budget = std::getenv("GPS_DFPN_OSL_ORACLE_PROOF_BUDGET");
                config.osl_defer_terminal = std::getenv("GPS_DFPN_OSL_DEFER_TERMINAL");
                config.oracle_synthetic_keys = std::getenv("GPS_DFPN_OSL_ORACLE_SYNTHETIC");
                config.oracle_osl_escape_order = std::getenv("GPS_DFPN_OSL_ORACLE_ESCAPE");
                config.osl_dag_tracing = std::getenv("GPS_DFPN_OSL_DAG");
                config.osl_immediate_filter = std::getenv("GPS_DFPN_OSL_IMMEDIATE");
                config.osl_attack_three_ply_gold = std::getenv("GPS_DFPN_OSL_A3_GOLD");
                config.osl_attack_three_ply_immediate_order = std::getenv("GPS_DFPN_OSL_A3_ORDER");
                // 移植側の内部ノードはOSLと数え方が異なるため、比較用に余裕を持たせる。
                // 本家の上限そのものの再現ではなく、個別に変更して影響を調べられる。
                const char* oracleLimit = std::getenv("GPS_DFPN_COMPARE_ORACLE_NODES");
                const auto oracleNodes = oracleLimit ? std::strtoull(oracleLimit, nullptr, 10) : 1048576ULL;
                config.blocking_oracle_node_limit = oracleNodes;
                config.grandparent_oracle_node_limit = oracleNodes;
            }
            const bool traceLog = std::getenv("GPS_DFPN_TRACE_LOG");
            const bool longTrace = std::getenv("GPS_DFPN_LONG_TRACE");
            const char* traceLimit = std::getenv("GPS_DFPN_TRACE_LIMIT");
            experimental.set_trace_log(traceLog ? (traceLimit ? std::strtoull(traceLimit, nullptr, 10)
                                                          : longTrace ? 100000 : 200) : 0);
            sharedSearch.set_trace_log(traceLog && !longTrace ? 200 : 0);
            if (traceLog) std::cerr << "TRACE_TABLE ordinary\n";
            const char* nodeLimit = std::getenv("GPS_DFPN_COMPARE_NODES");
            const std::uint64_t searchLimit = nodeLimit ? std::strtoull(nodeLimit, nullptr, 10)
                                                       : longTrace ? 5000000 : 100000;
            const char* maxDepth = std::getenv("GPS_DFPN_COMPARE_DEPTH");
            const int compareDepth = maxDepth ? std::atoi(maxDepth) : compareSfen ? 128 : 50;
#else
            constexpr std::uint64_t searchLimit = 100000;
            constexpr int compareDepth = 50;
#endif
            const auto ordinary = experimental.search(pos, searchLimit, compareDepth, 0, nullptr, {}, {}, {}, config);
#if defined(GPS_DFPN_TRACE_COMPARE)
            const auto ordinaryTrace = experimental.trace_hash();
            const auto ordinaryCalls = experimental.trace_calls();
            const auto ordinaryOracleStores = experimental.oracle_intermediate_proofs_stored();
            if (std::getenv("GPS_DFPN_OSL_NODE_STATS"))
                std::cerr << "GPS_OSL_NODE_STATS " << osl_node_counters.attack << ' ' << osl_node_counters.defense
                          << ' ' << osl_node_counters.attack_a3 << ' ' << osl_node_counters.defense_d2
                          << ' ' << osl_node_counters.oracle_attack << ' ' << osl_node_counters.oracle_defense
                          << ' ' << osl_node_counters.oracle_a3 << ' ' << osl_node_counters.oracle_d2 << '\n';
#endif
            sharedSearchTable.clear();
#if defined(GPS_DFPN_TRACE_COMPARE)
            if (traceLog) std::cerr << "TRACE_TABLE shared\n";
#endif
            const auto shared = sharedSearch.search(pos, searchLimit, compareDepth, 0, nullptr, {}, {}, {}, config);
#if defined(GPS_DFPN_TRACE_COMPARE)
            experimental.set_trace_log(false);
            sharedSearch.set_trace_log(false);
            if (std::getenv("GPS_DFPN_LONG_TRACE"))
                sync_cout << (compareSfen ? "info string gps supplied position table comparison status "
                                          : "info string gps muso004 table comparison status ") << int(ordinary.status)
                          << " nodes " << ordinary.nodes << " calls " << ordinaryCalls
                          << " shared_status " << int(shared.status) << " shared_nodes " << shared.nodes
                          << " shared_calls " << sharedSearch.trace_calls() << sync_endl;
#endif
            tester.test(
#if defined(GPS_DFPN_TRACE_COMPARE)
                        compareSfen ? "GPS shared position table preserves supplied search" :
#endif
                        "GPS shared position table preserves muso004 search",
                        ordinary.status == shared.status && ordinary.nodes == shared.nodes
                        && ordinary.record.proof_disproof == shared.record.proof_disproof
                        && ordinary.record.best_move == shared.record.best_move
                        && ordinary.line.status == shared.line.status && ordinary.line.moves == shared.line.moves
                        && ordinary.partial_defense_nodes == shared.partial_defense_nodes
                        && ordinary.defense_three_ply_calls == shared.defense_three_ply_calls
#if defined(GPS_DFPN_TRACE_COMPARE)
                        && ordinaryCalls == sharedSearch.trace_calls() && ordinaryTrace == sharedSearch.trace_hash()
#endif
                        && pos.key() == key && pos.sfen() == before);
#if defined(GPS_DFPN_TRACE_COMPARE)
            if (config.oracle_store_intermediate && longTrace && !compareSfen)
                tester.test("GPS oracle stores verified internal proofs in both tables",
                            ordinaryOracleStores > 0 && sharedSearch.oracle_intermediate_proofs_stored() > 0);
#endif
        }
        // 部分展開、循環時の保存と両表の回収が同時に起きる局面。
        pos_init("9/9/k8/9/K8/2b6/9/b8/9 w p 1");
        const auto loopGcSfen = pos.sfen();
        const auto loopGcKey = pos.key();
        TableLimits loopGcLimits;
        loopGcLimits.position_record_bytes = loopGcLimits.path_record_bytes = loopGcLimits.path_twin_bytes = 65536;
        const auto loopGc = experimental.search(pos, 5000, 50, 0, nullptr, {128, 64}, {128, 64, 10},
                                                 loopGcLimits, partialConfig);
        const auto loopGcResult = make_engine_result(pos, loopGc);
        tester.test("GPS partial defense loop survives collection of both tables",
                    loopGc.status == ExperimentalStatus::Complete
                    && loopGc.record.proof_disproof.is_loop_detection()
                    && loopGcResult.status == EngineResultStatus::Unknown
                    && loopGc.defense_loop_saves > 0 && loopGc.partial_defense_nodes > 0
                    && loopGc.path_records_collected > 0 && loopGc.records_collected > 0
                    && pos.key() == loopGcKey && pos.sfen() == loopGcSfen);
        pos_init("ln5kl/2r6/p1ps2+N1p/4p1pg1/3l3p1/P1P1PPP1P/1P1P1G3/2GS2+n2/+b2K1s2L b RGS2Pbn2p 101");
        const auto partialOracleSfen = pos.sfen();
        const auto partialOracleKey = pos.key();
        ShortSearchConfig partialOracleConfig;
        partialOracleConfig.osl_partial_defense = true;
        partialOracleConfig.defense_children = true;
        partialOracleConfig.cache_defense_children = true;
        partialOracleConfig.defense_quick_only = true;
        partialOracleConfig.blocking_oracle_node_limit = 64;
        partialOracleConfig.grandparent_oracle_node_limit = 64;
        const auto partialOracle = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, partialOracleConfig);
        const auto partialOracleResult = make_engine_result(pos, partialOracle);
        tester.test("GPS partial defense combines both oracle verifiers",
                    partialOracle.status == ExperimentalStatus::Complete
                    && partialOracle.record.proof_disproof.is_checkmate_success()
                    && partialOracle.partial_defense_nodes > 0 && partialOracle.partial_defense_widened > 0
                    && partialOracle.blocking_oracle_proven > 0 && partialOracle.grandparent_oracle_proven > 0
                    && partialOracleResult.status == EngineResultStatus::Mate
                    && pos.key() == partialOracleKey && pos.sfen() == partialOracleSfen);
        // 合流検出と二手前の証明再利用が同じ探索中に起きる局面。
        pos_init("9/7L1/8S/7N1/5L2k/K7g/8R/6B2/9 b P 1");
        const auto dagOracleSfen = pos.sfen();
        const auto dagOracleKey = pos.key();
        EngineSearchConfig dagOracleConfig;
        dagOracleConfig.nodes_limit = 5000;
        dagOracleConfig.depth_limit = 50;
        dagOracleConfig.short_search = staged_dag_oracle_config();
        constexpr std::size_t dagOracleMb = 1024 * 1024;
        dagOracleConfig.table_limits.position_record_bytes = 4 * dagOracleMb;
        dagOracleConfig.table_limits.path_record_bytes = 3 * dagOracleMb;
        dagOracleConfig.table_limits.path_twin_bytes = dagOracleMb;
        dagOracleConfig.path_collection = {3 * dagOracleMb / 512, 64};
        dagOracleConfig.record_collection = {4 * dagOracleMb / 512, 64, 10};
        {
            auto combinedPos = std::make_unique<Position>();
            const bool positionSet = !combinedPos->set("9/9/9/6K2/5R3/7k1/4S4/5g3/4S3N b P 1").has_value();
            const auto before = combinedPos->sfen();
            const auto key = combinedPos->key();
            auto combinedConfig = dagOracleConfig;
            combinedConfig.short_search = staged_dag_oracle_three_ply_config();
            ExperimentalSolver combinedSolver;
            const auto combined = run_engine_search(*combinedPos, combinedSolver, combinedConfig);
            tester.test("GPS three-ply search combines with grandparent oracle safely",
                        positionSet && combined.search.nodes <= combinedConfig.nodes_limit
                        && combined.search.defense_three_ply_proven > 0 && combined.search.grandparent_oracle_proven > 0
                        && combined.search.record.proof_disproof.is_loop_detection()
                        && combined.result.status == EngineResultStatus::Unknown
                        && combinedPos->key() == key && combinedPos->sfen() == before);
        }
        {
            auto original = std::make_unique<Position>();
            auto copied = std::make_unique<Position>();
            auto fullCopy = std::make_unique<Position>();
            const bool set = !original->set_hirate().has_value();
            const auto initialSfen = original->sfen();
            const char* tokens[] = {"3i4h", "7a6b", "1i1h", "4a5b", "7i6h", "3a4b", "6g6f", "2c2d",
                                    "6f6e", "2d2e", "2h3h", "1a1b", "9i9h", "8b7b", "6h7i", "6c6d",
                                    "4g4f", "6b6c", "5g5f", "3c3d"};
            std::vector<Move> moves;
            bool legal = true;
            for (const char* text : tokens)
            {
                const auto move = USIEngine::to_move(*original, text);
                if (!move.is_ok() || !original->pseudo_legal(move, true) || !original->legal(move))
                {
                    legal = false;
                    break;
                }
                moves.push_back(move);
                original->do_move(move);
            }
            // copy_fromの履歴保持数はビルド時のMAX_REPETITION_PLYで決まる。
            // その上限を越える合法手を追加し、切り詰めを検証する。
            const int copyWindow = std::max(16, MAX_REPETITION_PLY);
            const bool testTruncation = copyWindow < 64;
            while (legal && testTruncation && original->rep_window() <= copyWindow && moves.size() < 128)
            {
                Move next = Move::none();
                for (Move move : MoveList<LEGAL_ALL>(*original)) { next = move; break; }
                if (!next.is_ok()) { legal = false; break; }
                moves.push_back(next);
                original->do_move(next);
            }
            const auto historyLimit = static_cast<std::size_t>(original->rep_window());
            copied->copy_from(*original);
            const bool truncated = copied->rep_window() < original->rep_window();
            fullCopy->set_hirate();
            const auto beforeFailure = fullCopy->sfen();
            const auto keyBeforeFailure = fullCopy->key();
            const auto maxFuture = Position::MAX_HIST - 1 - static_cast<usize>(original->rep_window());
            const auto testFuture = std::min<std::size_t>(MAX_PLY, maxFuture);
            const bool historyLimitRejected = !fullCopy->copy_mate_history_from(*original, historyLimit - 1, testFuture);
            const bool capacityRejected = !fullCopy->copy_mate_history_from(*original, historyLimit, Position::MAX_HIST);
            const bool selfRejected = !original->copy_mate_history_from(*original, historyLimit, testFuture);
            const bool failedUnchanged = fullCopy->sfen() == beforeFailure && fullCopy->key() == keyBeforeFailure;
            const bool fullCopied = fullCopy->copy_mate_history_from(*original, historyLimit, testFuture);
            const bool boundaryAccepted = fullCopy->copy_mate_history_from(*original, historyLimit, maxFuture);
            const bool overBoundaryRejected = !fullCopy->copy_mate_history_from(*original, historyLimit, maxFuture + 1);
            bool fullKeysMatch = fullCopied && fullCopy->rep_window() == original->rep_window();
            for (int distance = 0; distance <= original->rep_window(); ++distance)
            {
                HASH_KEY a, b;
                fullKeysMatch &= original->mate_history_key(distance, a) && fullCopy->mate_history_key(distance, b) && a == b;
            }
            Move next = Move::none();
            for (Move move : MoveList<LEGAL_ALL>(*fullCopy)) { next = move; break; }
            bool restoredAfterMove = false;
            if (fullCopied && next.is_ok())
            {
                fullCopy->do_move(next);
                fullCopy->undo_move(next);
                restoredAfterMove = fullCopy->sfen() == original->sfen()
                                 && fullCopy->rep_window() == original->rep_window();
            }
            std::vector<ExactHistoryPosition> replayed;
            const auto originalStatus = replay_exact_history(initialSfen, moves, *original, historyLimit, replayed);
            const bool originalComplete = replayed.size() == moves.size() + 1;
            const auto fullCopyStatus = replay_exact_history(initialSfen, moves, *fullCopy, historyLimit, replayed);
            const bool fullCopyComplete = replayed.size() == moves.size() + 1;
            const auto status = replay_exact_history(initialSfen, moves, *copied, historyLimit, replayed);
            tester.test("GPS replay checks Position copy history",
                        set && legal && truncated == testTruncation
                        && originalStatus == ReplayHistoryStatus::Complete && originalComplete
                        && historyLimitRejected && capacityRejected && selfRejected && failedUnchanged
                        && boundaryAccepted && overBoundaryRejected
                        && fullCopied && fullKeysMatch && fullCopy->sfen() == original->sfen()
                        && restoredAfterMove
                        && fullCopyStatus == ReplayHistoryStatus::Complete && fullCopyComplete
                        && (testTruncation ? status == ReplayHistoryStatus::Mismatch && replayed.empty()
                                           : status == ReplayHistoryStatus::Complete && replayed.size() == moves.size() + 1));
        }
        {
            auto historyPos = std::make_unique<Position>();
            const bool set = !historyPos->set("l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K+b4/PP2PSG2/6S2/5Nr2 b B5Pr2gsnl3p 115").has_value();
            const bool flipped = !historyPos->flip().has_value();
            const auto initialSfen = historyPos->sfen();
            std::vector<ExactHistoryPosition> trace;
            trace.emplace_back(*historyPos);
            const char* moves[] = {"4d3c", "5d3b", "3c4d", "3b5d", "4d3c", "5d3b",
                                   "3c4d", "3b5d", "4d3c", "5d3b", "3c4d"};
            bool legal = true;
            for (const char* text : moves)
            {
                const auto move = USIEngine::to_move(*historyPos, text);
                if (!move.is_ok() || !historyPos->pseudo_legal(move, true) || !historyPos->legal(move))
                {
                    legal = false;
                    break;
                }
                historyPos->do_move(move);
                trace.emplace_back(*historyPos);
            }
            auto shifted = std::make_unique<Position>();
            bool shiftedSet = !shifted->set(initialSfen).has_value();
            if (shiftedSet)
            {
                const auto first = USIEngine::to_move(*shifted, moves[0]);
                shiftedSet = first.is_ok() && shifted->legal(first);
                if (shiftedSet)
                {
                    shifted->do_move(first);
                    const auto afterFirst = shifted->sfen();
                    shiftedSet = !shifted->set(afterFirst).has_value();
                }
            }
            std::vector<ExactHistoryPosition> shiftedTrace;
            bool shiftedLegal = shiftedSet;
            if (shiftedSet) shiftedTrace.emplace_back(*shifted);
            for (int i = 1; shiftedLegal && i <= 11; ++i)
            {
                const auto next = USIEngine::to_move(*shifted, moves[i % 4]);
                if (!next.is_ok() || !shifted->legal(next)) { shiftedLegal = false; break; }
                shifted->do_move(next);
                shiftedTrace.emplace_back(*shifted);
            }
            HistorySearchContext defenseContext(0, 0);
            bool defenseFourfold = false;
            if (shiftedLegal && defenseContext.start(*shifted, shiftedTrace, BLACK, 16, 1) == HistoryStatus::Ready)
            {
                const auto defenseMove = USIEngine::to_move(*shifted, moves[0]);
                if (defenseMove.is_ok() && shifted->checkers() && shifted->legal(defenseMove))
                {
                    const auto before = shifted->sfen();
                    const auto result = probe_history_defense_child(*shifted, defenseMove, 4, defenseContext);
                    DefenseNode pending;
                    pending.history = {&defenseContext, defenseContext.path_token(), 5, Move::none(), PIECE_NB};
                    pending.children.push_back({defenseMove, {}, false});
                    const auto cycleUpdate = update_history_defense_child(*shifted, pending, 0, defenseContext);
                    RecordTable records(BLACK);
                    PathTable paths(BLACK);
                    const PathEncoding path(shifted->side_to_move());
                    const auto expanded = prepare_defense_node(*shifted, records, paths, path, false, nullptr,
                                                               false, nullptr, &defenseContext, 5);
                    const auto blockedMove = std::find_if(expanded.children.begin(), expanded.children.end(),
                                                          [&](const auto& child) { return child.move == defenseMove; });
                    const auto unguarded = select_defense_iteration(*shifted, expanded, path, 0,
                                                                    ProofDisproof(1000, 1000), 1, 0, 10000, false);
                    ChildMask blocked;
                    for (std::size_t i = 0; i < expanded.children.size(); ++i)
                        if (expanded.children[i].history_blocked) blocked.set(i);
                    const auto guarded = select_defense_iteration(*shifted, expanded, path, 0,
                                                                  ProofDisproof(1000, 1000), 1, 0, 10000, false, &blocked);
                    defenseFourfold = result.status == HistoryStatus::Fourfold
                                   && result.fourfold == FourfoldCheck::BlackOnly && !result.child && !result.found
                                   && cycleUpdate == ChildUpdateStatus::Unsupported
                                   && pending.record.proof_disproof == ProofDisproof::unknown()
                                   && expanded.status == DefenseNodeStatus::Ready && blockedMove != expanded.children.end()
                                   && blockedMove->history_blocked && !blockedMove->state.record.proof_disproof.is_final()
                                   && unguarded.status == DefenseIterationStatus::Unsupported
                                   && guarded.status != DefenseIterationStatus::Unsupported
                                   && shifted->sfen() == before && defenseContext.path_size() == shiftedTrace.size();
                }
            }
            ExactRepetitionHistory exactPath;
            const auto ready = exactPath.start(*historyPos, trace, 16, 5);
            // 同じキーでも盤面が異なる履歴を人工的に作り、キーだけで一致させない。
            auto collisionTrace = trace;
            collisionTrace.front().board[0] = collisionTrace.front().board[0] == NO_PIECE ? B_PAWN : NO_PIECE;
            ExactRepetitionHistory collisionPath;
            const auto collisionReady = collisionPath.start(*historyPos, collisionTrace, 16, 5);
            const auto move = USIEngine::to_move(*historyPos, "3b5d");
            HistorySearchContext attackContext(0, 0);
            const auto attackReady = attackContext.start(*historyPos, trace, BLACK, 16, 5);
            bool attackFourfold = false;
            if (move.is_ok() && historyPos->legal(move) && historyPos->gives_check(move))
            {
                const auto before = historyPos->sfen();
                const auto result = probe_history_attack_child(*historyPos, move, 4, attackContext);
                AttackNode pending;
                pending.history = {&attackContext, attackContext.path_token(), 5, Move::none(), PIECE_NB};
                pending.children.push_back({move, {}, false});
                const auto cycleUpdate = update_history_attack_child(*historyPos, pending, 0, attackContext);
                RecordTable records(BLACK);
                PathTable paths(BLACK);
                const PathEncoding path(historyPos->side_to_move());
                const auto expanded = prepare_attack_node(*historyPos, records, paths, path, false, nullptr,
                                                          nullptr, &attackContext, 5);
                const auto blockedMove = std::find_if(expanded.children.begin(), expanded.children.end(),
                                                      [&](const auto& child) { return child.move == move; });
                const auto unguarded = select_attack_iteration(*historyPos, expanded, path,
                                                               ProofDisproof(1000, 1000), 1, 0, 10000, false);
                ChildMask blocked;
                for (std::size_t i = 0; i < expanded.children.size(); ++i)
                    if (expanded.children[i].history_blocked) blocked.set(i);
                const auto guarded = select_attack_iteration(*historyPos, expanded, path,
                                                             ProofDisproof(1000, 1000), 1, 0, 10000, false, 0, &blocked);
                HistoryGpsSearch search;
                const auto searched = search.run(*historyPos, trace, 1, 10000, 10000, 16);
                attackFourfold = result.status == HistoryStatus::Fourfold && result.fourfold == FourfoldCheck::BlackOnly
                               && cycleUpdate == ChildUpdateStatus::Unsupported
                               && pending.record.proof_disproof == ProofDisproof::unknown()
                               && expanded.status == AttackNodeStatus::Ready && blockedMove != expanded.children.end()
                               && blockedMove->history_blocked && !blockedMove->state.record.proof_disproof.is_final()
                               && unguarded.status == AttackIterationStatus::Unsupported
                               && guarded.status != AttackIterationStatus::Unsupported
                               && searched.status() != HistoryGpsStatus::Invalid
                               && searched.outcome() != HistoryGpsOutcome::NoMateWithinDepth
                               && !result.child && !result.found && historyPos->sfen() == before
                               && attackContext.path_size() == trace.size();
            }
            if (move.is_ok()) historyPos->do_move(move);
            const auto status = move.is_ok() ? exactPath.enter(*historyPos) : HistoryStatus::InvalidHistory;
            const auto collisionStatus = move.is_ok() ? collisionPath.enter(*historyPos) : HistoryStatus::InvalidHistory;
            const bool collisionLeft = collisionStatus == HistoryStatus::Ready && collisionPath.leave();
            tester.test("GPS exact history identifies black's continuous checking",
                        set && flipped && legal && ready == HistoryStatus::Ready && move.is_ok()
                        && status == HistoryStatus::Fourfold
                        && collisionReady == HistoryStatus::Ready && collisionStatus == HistoryStatus::Ready && collisionLeft
                        && attackReady == HistoryStatus::Ready && attackFourfold && defenseFourfold
                        && exactPath.last_fourfold_check() == FourfoldCheck::BlackOnly
                        && historyPos->is_repetition(0) == REPETITION_WIN);
        }
        {
            auto historyPos = std::make_unique<Position>();
            const bool set = !historyPos->set("l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K5/PP2PSG2/2+b3S2/5Nr2 w B5Pr2gsnl3p 114").has_value();
            std::vector<ExactHistoryPosition> trace;
            trace.emplace_back(*historyPos);
            const char* moves[] = {"2b1a", "3g2g", "1a2b", "2g3g", "7h5f", "6f7g",
                                   "5f7h", "7g6f", "7h5f", "6f7g", "5f7h", "7g6f"};
            bool legal = true;
            for (const char* text : moves)
            {
                const auto move = USIEngine::to_move(*historyPos, text);
                if (!move.is_ok() || !historyPos->pseudo_legal(move, true) || !historyPos->legal(move))
                {
                    legal = false;
                    break;
                }
                historyPos->do_move(move);
                trace.emplace_back(*historyPos);
            }
            ExactRepetitionHistory exactPath;
            const auto status = exactPath.start(*historyPos, trace, 16, 5);
            HistorySearchContext terminalContext(1, 32);
            const auto terminalStatus = terminalContext.start(*historyPos, trace, BLACK, 16, 5);
            // 簡易千日手判定は直近の反復だけを見て連続王手とする。
            // 正確な履歴判定は最初の周回も見て通常の千日手とする。
#if ENABLE_QUICK_DRAW
            const auto expectedRepetition = REPETITION_LOSE;
#else
            const auto expectedRepetition = REPETITION_DRAW;
#endif
            tester.test("GPS exact history examines every repetition interval for checks",
                        set && legal && status == HistoryStatus::Fourfold
                        && exactPath.last_fourfold_check() == FourfoldCheck::Neither
                        && terminalStatus == HistoryStatus::Fourfold
                        && terminalContext.last_fourfold_check() == FourfoldCheck::Neither
                        && terminalContext.path_size() == 0 && terminalContext.record_count() == 0
                        && historyPos->is_repetition(0) == expectedRepetition);
        }
        {
            auto historyPos = std::make_unique<Position>();
            const bool set = !historyPos->set("l4pknl/3g3g1/6Rpp/p1BpG1P2/1pp5P/Ps3Sp2/1g5K1/9/+s7L w 3Prbs3nl4p 180").has_value();
            const char* history[] = {"3a4b", "3c4c", "4b3a", "4c3c", "3a4b", "3c4c",
                                     "4b3a", "4c3c", "3a4b", "3c4c", "4b3a"};
            bool legal = true;
            for (const char* text : history)
            {
                const auto move = USIEngine::to_move(*historyPos, text);
                if (!move.is_ok() || !historyPos->pseudo_legal(move, true) || !historyPos->legal(move))
                {
                    legal = false;
                    break;
                }
                historyPos->do_move(move);
            }
            const auto before = historyPos->sfen();
            const auto key = historyPos->key();
            RepetitionHistory path;
            const auto ready = path.start(*historyPos, 16, 5);
            const auto checkingCycle = USIEngine::to_move(*historyPos, "4c3c");
            historyPos->do_move(checkingCycle);
            const auto fourfold = path.enter(*historyPos);
            historyPos->undo_move(checkingCycle);
            HistoryBoundedProof proof;
            const auto line = proof.run(*historyPos, 5, 1000000, 16);
            bool terminal = false;
            if (line.status == ProofLineStatus::Complete && line.moves.size() == 1)
            {
                historyPos->do_move(line.moves.front());
                terminal = historyPos->checkers() && MoveList<LEGAL_ALL>(*historyPos).size() == 0;
                historyPos->undo_move(line.moves.front());
            }
            tester.test("GPS bounded proof finds immediate mate despite another repeated checking move",
                        set && legal && ready == HistoryStatus::Ready && fourfold == HistoryStatus::Fourfold
                        && line.status == ProofLineStatus::Complete && line.moves.size() == 1 && terminal
                        && historyPos->key() == key && historyPos->sfen() == before);
        }
        {
            auto historyPos = std::make_unique<Position>();
            auto freshPos = std::make_unique<Position>();
            const std::string initialSfen = "l3p4/4g2k1/2pl2nsl/pn1P3p1/1p3P3/3K+b4/PP2PSG2/6S2/5Nr2 b B5Pr2gsnl3p 115";
            const bool set = !historyPos->set(initialSfen).has_value();
            const char* history[] = {"6f7g", "5f7h", "7g6f", "7h5f", "6f7g", "5f7h",
                                     "7g6f", "7h5f", "6f7g", "5f7h", "7g6f"};
            std::vector<ExactHistoryPosition> trace;
            std::vector<Move> playedHistory;
            trace.emplace_back(*historyPos);
            bool legal = true;
            for (const char* text : history)
            {
                const auto move = USIEngine::to_move(*historyPos, text);
                if (!move.is_ok() || !historyPos->pseudo_legal(move, true) || !historyPos->legal(move))
                {
                    legal = false;
                    break;
                }
                playedHistory.push_back(move);
                historyPos->do_move(move);
                trace.emplace_back(*historyPos);
            }
            auto once = std::make_unique<Position>();
            const bool onceSet = !once->set(initialSfen).has_value();
            std::vector<ExactHistoryPosition> onceTrace{ExactHistoryPosition(*once)};
            bool onceLegal = true;
            for (int i = 0; i < 3; ++i) {
                const auto move = USIEngine::to_move(*once, history[i]);
                if (!move.is_ok() || !once->pseudo_legal(move, true) || !once->legal(move)) { onceLegal = false; break; }
                once->do_move(move);
                onceTrace.emplace_back(*once);
            }
            ExactRepetitionHistory twice, four;
            twice.set_twofold_search(true);
            const auto twiceReady = twice.start(*once, onceTrace, 16, 5);
            const auto fourReady = four.start(*once, onceTrace, 16, 5);
            const auto finalMove = USIEngine::to_move(*once, history[3]);
            once->do_move(finalMove);
            const auto twiceStatus = twice.enter(*once);
            const auto fourStatus = four.enter(*once);
            tester.test("GPS twofold search cuts first checking cycle while fourfold continues",
                        onceSet && onceLegal && twiceReady == HistoryStatus::Ready && fourReady == HistoryStatus::Ready
                        && twiceStatus == HistoryStatus::Fourfold && twice.last_fourfold_check() == FourfoldCheck::WhiteOnly
                        && fourStatus == HistoryStatus::Ready);
            {
                // 手順表の訪問中判定は、４回目まで許容する履歴判定と同じではない。
                auto cycleRoot = std::make_unique<Position>();
                const bool rootSet = !cycleRoot->set(initialSfen).has_value();
                PathTable paths(WHITE);
                NodeVisit rootVisit(paths, cycleRoot->board_key(), cycleRoot->hand_of(BLACK), 0);
                NodeVisit repeatVisit(paths, once->board_key(), once->hand_of(BLACK), 4);
                tester.test("GPS path visit cannot replace fourfold history policy",
                            rootSet && onceLegal && cycleRoot->key() == once->key()
                            && rootVisit.status() == NodeVisitStatus::Ready
                            && repeatVisit.status() == NodeVisitStatus::AlreadyVisiting
                            && fourStatus == HistoryStatus::Ready && twiceStatus == HistoryStatus::Fourfold);
            }
            once->undo_move(finalMove);
            const auto before = historyPos->sfen();
            const auto key = historyPos->key();
            const bool fresh = !freshPos->set(before).has_value();
            const auto repeatedMove = USIEngine::to_move(*historyPos, "7h5f");
            ExactRepetitionHistory exactPath;
            const auto exactReady = exactPath.start(*historyPos, trace, 16, 5);
            historyPos->do_move(repeatedMove);
            const auto exactRepeated = exactPath.enter(*historyPos);
            const auto checkType = exactPath.last_fourfold_check();
            const bool repeated = historyPos->is_repetition(0) == REPETITION_WIN;
            historyPos->undo_move(repeatedMove);
            HistoryBoundedProof proof;
            const auto withHistory = proof.run(*historyPos, 5, 1000000, 16);
            const auto withExactHistory = proof.run(*historyPos, 5, 1000000, 16, nullptr, &trace);
            const auto adjudicated = proof.run(*historyPos, 5, 1000000, 16, nullptr, &trace, true);
            const auto adjudicatedCount = proof.repetitions_adjudicated();
            const auto withoutTrace = proof.run(*historyPos, 5, 1000000, 16, nullptr, nullptr, true);
            const auto withoutHistory = proof.run(*freshPos, 5, 1000000, 0);
            HistoryGpsSolver replaySolver, retainedSolver;
            replaySolver.alloc_by_nodes_limit(10000);
            retainedSolver.alloc_by_nodes_limit(10000);
            Mate::Dfpn::MateConfig config;
            config.max_nodes = 10000;
            config.max_depth = 5;
            config.history = Mate::Dfpn::MateHistoryPolicy::IncludePrior;
            replaySolver.set_history(false, initialSfen, playedHistory, true);
            replaySolver.set_config(config);
            config.position_history_plies = int(playedHistory.size());
            retainedSolver.set_config(config);
            const auto replayMove = replaySolver.mate_dfpn(*historyPos);
            const auto retainedMove = retainedSolver.mate_dfpn(*historyPos);
            const bool retainedMatchesReplay = retainedMove == replayMove
                && retainedSolver.get_nodes_searched() == replaySolver.get_nodes_searched()
                && retainedSolver.get_pv() == replaySolver.get_pv();
            tester.test("GPS retained checking history matches replayed history", retainedMatchesReplay);
            tester.test("GPS bounded proof leaves repeated checking history unresolved",
                        set && legal && fresh && repeated && historyPos->rep_window() == 11
                        && exactReady == HistoryStatus::Ready && exactRepeated == HistoryStatus::Fourfold
                        && checkType == FourfoldCheck::WhiteOnly
                        && withHistory.status == ProofLineStatus::Cycle && withHistory.moves.empty()
                        && withExactHistory.status == ProofLineStatus::Cycle && withExactHistory.moves.empty()
                        && adjudicated.status == ProofLineStatus::Complete && adjudicated.moves.size() == 5
                        && adjudicatedCount > 0 && withoutTrace.status == ProofLineStatus::HistoryUnsupported
                        && withoutHistory.status == ProofLineStatus::Complete && withoutHistory.moves.size() == 5
                        && historyPos->key() == key && historyPos->sfen() == before);
        }
        {
            tester.test("GPS repetition adjudication leaves defender-only and mutual checks unresolved",
                        fourfold_definitely_not_mate(FourfoldCheck::Neither, BLACK)
                        && fourfold_definitely_not_mate(FourfoldCheck::Neither, WHITE)
                        && fourfold_definitely_not_mate(FourfoldCheck::BlackOnly, BLACK)
                        && fourfold_definitely_not_mate(FourfoldCheck::WhiteOnly, WHITE)
                        && !fourfold_definitely_not_mate(FourfoldCheck::BlackOnly, WHITE)
                        && !fourfold_definitely_not_mate(FourfoldCheck::WhiteOnly, BLACK)
                        && !fourfold_definitely_not_mate(FourfoldCheck::Both, BLACK)
                        && !fourfold_definitely_not_mate(FourfoldCheck::Both, WHITE)
                        && !fourfold_definitely_not_mate(FourfoldCheck::InvalidTrace, BLACK)
                        && !fourfold_definitely_not_mate(FourfoldCheck::None, WHITE));
        }
        {
            auto historyPos = std::make_unique<Position>();
            auto freshPos = std::make_unique<Position>();
            const std::string initialSfen = "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88";
            const bool set = !historyPos->set(initialSfen).has_value();
            const auto originalKey = historyPos->key();
            const char* cycle[] = {"3c2b", "5i6i", "2b3c", "6i5i"};
            std::vector<ExactHistoryPosition> trace;
            std::vector<Move> replayMoves;
            trace.emplace_back(*historyPos);
            bool legal = true;
            for (const char* text : cycle)
            {
                const auto move = USIEngine::to_move(*historyPos, text);
                if (!move.is_ok() || !historyPos->pseudo_legal(move, true) || !historyPos->legal(move))
                {
                    legal = false;
                    break;
                }
                replayMoves.push_back(move);
                historyPos->do_move(move);
                trace.emplace_back(*historyPos);
            }
            const auto before = historyPos->sfen();
            const bool fresh = !freshPos->set(before).has_value();
            auto copiedPos = std::make_unique<Position>();
            copiedPos->copy_from(*historyPos);
            std::vector<ExactHistoryPosition> replayed;
            const auto replayStatus = replay_exact_history(initialSfen, replayMoves, *copiedPos, 4, replayed);
            bool replayMatches = replayed.size() == trace.size();
            for (std::size_t i = 0; i < replayed.size() && i < trace.size(); ++i)
                replayMatches &= replayed[i] == trace[i] && replayed[i].checked == trace[i].checked;
            const auto emptyHistory = replay_exact_history(before, {}, *freshPos, 0, replayed);
            const bool singleRoot = replayed.size() == 1 && replayed.front() == ExactHistoryPosition(*freshPos);
            const auto mismatch = replay_exact_history(initialSfen, replayMoves, *freshPos, 4, replayed);
            const bool clearedOnMismatch = replayed.empty();
            const auto tooMany = replay_exact_history(initialSfen, replayMoves, *copiedPos, 3, replayed);
            const auto badSfen = replay_exact_history("not a position", replayMoves, *copiedPos, 4, replayed);
            const auto highPlySfen = initialSfen.substr(0, initialSfen.find_last_of(' ') + 1)
                                   + std::to_string(std::numeric_limits<int>::max());
            const auto highPly = replay_exact_history(highPlySfen, replayMoves, *copiedPos, 4, replayed);
            auto invalidMoves = replayMoves;
            if (!invalidMoves.empty()) invalidMoves[0] = Move::null();
            const auto badMove = replay_exact_history(initialSfen, invalidMoves, *copiedPos, 4, replayed);
            if (!invalidMoves.empty()) invalidMoves[0] = make_move(SQ_33, SQ_22, B_ROOK);
            const auto badPiece = replay_exact_history(initialSfen, invalidMoves, *copiedPos, 4, replayed);
            std::atomic<bool> replayStop{true};
            const auto replayStopped = replay_exact_history(initialSfen, replayMoves, *copiedPos, 4, replayed, &replayStop);
            HistoryBoundedProof proof;
            const auto withHistory = proof.run(*historyPos, 5, 1000000, 4);
            const auto required = proof.nodes_searched();
            const auto withoutHistory = proof.run(*freshPos, 5, 1000000, 0);
            const auto withExactHistory = proof.run(*historyPos, 5, 1000000, 4, nullptr, &trace);
            auto badTrace = trace;
            badTrace.back().turn = ~badTrace.back().turn;
            const auto invalidTrace = proof.run(*historyPos, 5, 1000000, 4, nullptr, &badTrace);
            auto badRootCheck = trace;
            badRootCheck.back().checked = !badRootCheck.back().checked;
            const auto invalidRootCheck = proof.run(*historyPos, 5, 1000000, 4, nullptr, &badRootCheck);
            auto badPastKey = trace;
            badPastKey.front().key = trace[1].key;
            const auto invalidPastKey = proof.run(*historyPos, 5, 1000000, 4, nullptr, &badPastKey);
            auto badPastTurn = trace;
            badPastTurn[1].turn = badPastTurn[0].turn;
            const auto invalidPastTurn = proof.run(*historyPos, 5, 1000000, 4, nullptr, &badPastTurn);
            auto invalidColorTrace = trace;
            invalidColorTrace[1].turn = COLOR_NB;
            ExactRepetitionHistory invalidColorHistory;
            const auto invalidColor = invalidColorHistory.start(*historyPos, invalidColorTrace, 4, 5);
            const bool invalidColorCleared = invalidColorHistory.size() == 0;
            const auto validAfterInvalidColor = invalidColorHistory.start(*historyPos, trace, 4, 5);
            tester.test("GPS history rejects invalid turn values and remains reusable",
                        legal && invalidColor == HistoryStatus::InvalidHistory && invalidColorCleared
                        && validAfterInvalidColor == HistoryStatus::Ready);
            auto colliding = trace.front();
            colliding.turn = ~colliding.turn; // キーは同じでも手番が違う。
            auto collidingBoard = trace.front();
            collidingBoard.board[0] = collidingBoard.board[0] == NO_PIECE ? B_PAWN : NO_PIECE;
            auto collidingHand = trace.front();
            collidingHand.black = HAND_ZERO;
            auto differentPastCheck = trace;
            differentPastCheck.front().checked = !differentPastCheck.front().checked;
            auto collidingPast = trace;
            collidingPast.front().board[0] = collidingPast.front().board[0] == NO_PIECE ? B_PAWN : NO_PIECE;
            auto differentHand = trace;
            differentHand.front().black = HAND_ZERO;
            auto differentOrder = trace;
            std::swap(differentOrder[0], differentOrder[1]);
            const std::vector<ExactHistoryPosition> freshContext{ExactHistoryPosition(*freshPos)};
            const std::vector<ExactHistoryPosition> emptyContext;
            tester.test("GPS full history context compares order, board, hands and checks",
                        same_exact_history_context(trace, trace)
                        && !same_exact_history_context(trace, freshContext)
                        && !same_exact_history_context(trace, differentPastCheck)
                        && !same_exact_history_context(trace, collidingPast)
                        && !same_exact_history_context(trace, differentHand)
                        && !same_exact_history_context(trace, differentOrder)
                        && !same_exact_history_context(emptyContext, emptyContext));
            using HOutcome = HistoryProofOutcome;
            const HistoryProofNumbers hMate{HOutcome::Mate, 0, 0}, hRefuted{HOutcome::Refuted, 0, 0};
            const HistoryProofNumbers hUnknownA{HOutcome::Unknown, 2, 7}, hUnknownB{HOutcome::Unknown, 5, 3};
            const auto orNumbers = aggregate_history_proof_numbers(true, {hUnknownA, hUnknownB, hRefuted});
            const auto andNumbers = aggregate_history_proof_numbers(false, {hUnknownA, hUnknownB, hMate});
            const auto cycleBlack = history_fourfold_numbers(FourfoldCheck::BlackOnly, BLACK);
            const auto cycleWhite = history_fourfold_numbers(FourfoldCheck::BlackOnly, WHITE);
            const auto cycleBoth = history_fourfold_numbers(FourfoldCheck::Both, BLACK);
            const auto unknownCycleOr = aggregate_history_proof_numbers(true, {cycleBoth, hRefuted});
            const auto unknownCycleAnd = aggregate_history_proof_numbers(false, {cycleWhite, hMate});
            const auto big = HistoryProofNumbers{HOutcome::Unknown, ProofDisproof::PROOF_LIMIT - 1,
                                                 ProofDisproof::DISPROOF_LIMIT - 1};
            const auto saturatedOr = aggregate_history_proof_numbers(true, {big, big});
            const auto saturatedAnd = aggregate_history_proof_numbers(false, {big, big});
            const HistoryProofNumbers badUnknown{HOutcome::Unknown, 0, 1};
            tester.test("GPS history proof numbers preserve unknown cycles and OR AND bounds",
                        orNumbers.outcome == HOutcome::Unknown && orNumbers.proof == 2 && orNumbers.disproof == 10
                        && andNumbers.outcome == HOutcome::Unknown && andNumbers.proof == 7 && andNumbers.disproof == 3
                        && cycleBlack.outcome == HOutcome::Refuted && cycleWhite.outcome == HOutcome::Unknown
                        && cycleBoth.outcome == HOutcome::Unknown && unknownCycleOr.outcome == HOutcome::Unknown
                        && unknownCycleAnd.outcome == HOutcome::Unknown
                        && aggregate_history_proof_numbers(true, {cycleBoth, hMate}).outcome == HOutcome::Mate
                        && aggregate_history_proof_numbers(false, {cycleBoth, hRefuted}).outcome == HOutcome::Refuted
                        && aggregate_history_proof_numbers(true, {hRefuted, hRefuted}).outcome == HOutcome::Refuted
                        && aggregate_history_proof_numbers(false, {hMate, hMate}).outcome == HOutcome::Mate
                        && aggregate_history_proof_numbers(true, {}).outcome == HOutcome::Invalid
                        && aggregate_history_proof_numbers(false, {badUnknown}).outcome == HOutcome::Invalid
                        && saturatedOr.outcome == HOutcome::Unknown && saturatedOr.disproof == ProofDisproof::DISPROOF_LIMIT - 1
                        && saturatedAnd.outcome == HOutcome::Unknown && saturatedAnd.proof == ProofDisproof::PROOF_LIMIT - 1);
            const ProofDisproof selectionThreshold(20, 30);
            const auto attackSelected = select_history_child(true, {hUnknownA, hUnknownB, hRefuted}, selectionThreshold);
            const auto defenseSelected = select_history_child(false, {hUnknownA, hUnknownB, hMate}, selectionThreshold);
            const auto attackBlocked = select_history_child(true, {cycleBoth, hUnknownA}, selectionThreshold);
            const auto defenseBlocked = select_history_child(false, {cycleBoth, hUnknownA}, selectionThreshold);
            const HistoryProofNumbers attackTie{HOutcome::Unknown, 1, 3, true};
            const HistoryProofNumbers defenseTie{HOutcome::Unknown, 2, 1, true};
            const auto attackTieSelected = select_history_child(true, {cycleBoth, attackTie}, selectionThreshold);
            const auto defenseTieSelected = select_history_child(false, {cycleBoth, defenseTie}, selectionThreshold);
            tester.test("GPS history selection respects blocked cycles and child thresholds",
                        attackSelected.status == HistorySelectionStatus::Selected && attackSelected.index == 0
                        && attackSelected.child_threshold == ProofDisproof(6, 27)
                        && defenseSelected.status == HistorySelectionStatus::Selected && defenseSelected.index == 1
                        && defenseSelected.child_threshold == ProofDisproof(18, 8)
                        && attackBlocked.status == HistorySelectionStatus::Selected && attackBlocked.parent.expandable
                        && attackBlocked.index == 1
                        && defenseBlocked.status == HistorySelectionStatus::Selected && defenseBlocked.parent.expandable
                        && defenseBlocked.index == 1
                        && attackTieSelected.status == HistorySelectionStatus::Selected && attackTieSelected.index == 1
                        && attackTieSelected.parent.expandable
                        && defenseTieSelected.status == HistorySelectionStatus::Selected && defenseTieSelected.index == 1
                        && defenseTieSelected.parent.expandable
                        && select_history_child(true, {attackBlocked.parent, hUnknownA}, selectionThreshold).status
                            == HistorySelectionStatus::Selected
                        && select_history_child(true, {cycleBoth, cycleBoth}, selectionThreshold).status
                            == HistorySelectionStatus::Blocked
                        && select_history_child(true, {cycleBoth, hMate}, selectionThreshold).status == HistorySelectionStatus::Resolved
                        && select_history_child(false, {cycleBoth, hRefuted}, selectionThreshold).status == HistorySelectionStatus::Resolved
                        && select_history_child(true, {hUnknownA}, ProofDisproof(2, 30)).status == HistorySelectionStatus::Threshold
                        && select_history_child(false, {hUnknownA}, ProofDisproof(20, 7)).status == HistorySelectionStatus::Threshold
                        && select_history_child(true, {badUnknown}, selectionThreshold).status == HistorySelectionStatus::Invalid
                        && select_history_child(true, {}, selectionThreshold).status == HistorySelectionStatus::Invalid);
            {
                std::vector<HistoryProofNumbers> attack{cycleBoth, hUnknownA};
                std::vector<HistoryProofNumbers> defense{cycleBoth, hUnknownA};
                const auto attackChoice = select_history_child(true, attack, selectionThreshold);
                const auto defenseChoice = select_history_child(false, defense, selectionThreshold);
                bool alternatives = attackChoice.status == HistorySelectionStatus::Selected && attackChoice.index == 1
                                 && defenseChoice.status == HistorySelectionStatus::Selected && defenseChoice.index == 1;
                if (alternatives)
                {
                    attack[attackChoice.index] = hMate;
                    defense[defenseChoice.index] = hRefuted;
                    alternatives &= aggregate_history_proof_numbers(true, attack).outcome == HOutcome::Mate
                                 && aggregate_history_proof_numbers(false, defense).outcome == HOutcome::Refuted;
                    attack[attackChoice.index] = hRefuted;
                    defense[defenseChoice.index] = hMate;
                    alternatives &= select_history_child(true, attack, selectionThreshold).status == HistorySelectionStatus::Blocked
                                 && select_history_child(false, defense, selectionThreshold).status == HistorySelectionStatus::Blocked;
                }
                tester.test("GPS history selection explores alternatives without resolving unknown cycles", alternatives);
            }
            const std::vector<HistoryProofNumbers> selectionCases{cycleBoth, attackTie, defenseTie, hUnknownA, hMate, hRefuted};
            bool selectionInvariants = true;
            for (bool attacking : {false, true})
                for (const auto& first : selectionCases)
                    for (const auto& second : selectionCases)
                        for (const auto& third : selectionCases)
                        {
                            const std::vector<HistoryProofNumbers> children{first, second, third};
                            const auto selected = select_history_child(attacking, children, selectionThreshold);
                            const auto parent = aggregate_history_proof_numbers(attacking, children);
                            if (parent.outcome != HOutcome::Unknown)
                            {
                                selectionInvariants &= selected.status == HistorySelectionStatus::Resolved;
                                continue;
                            }
                            if (!parent.expandable)
                            {
                                selectionInvariants &= selected.status == HistorySelectionStatus::Blocked;
                                continue;
                            }
                            if (selected.status != HistorySelectionStatus::Selected || selected.index >= children.size())
                            {
                                selectionInvariants = false;
                                continue;
                            }
                            const auto& child = children[selected.index];
                            selectionInvariants &= child.outcome == HOutcome::Unknown && child.expandable
                                                && selected.child_threshold.proof() > child.proof
                                                && selected.child_threshold.disproof() > child.disproof
                                                && selected.child_threshold.proof() <= selectionThreshold.proof()
                                                && selected.child_threshold.disproof() <= selectionThreshold.disproof();
                            for (const auto& other : children)
                                if (other.outcome == HOutcome::Unknown && other.expandable)
                                    selectionInvariants &= attacking ? child.proof <= other.proof : child.disproof <= other.disproof;
                        }
            tester.test("GPS history selection maintains bounds across child combinations", selectionInvariants);
            bool onePlyMatches = true;
            for (const auto& caseSfen : {"4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1",
                                         "4k4/9/9/9/9/9/9/9/4K4 b R 1"})
            {
                auto position = std::make_unique<Position>();
                if (position->set(caseSfen).has_value()) { onePlyMatches = false; continue; }
                const auto original = position->sfen();
                std::vector<HistoryProofNumbers> children;
                for (const auto move : generate_check_moves(*position).moves)
                {
                    position->do_move(move);
                    children.push_back(MoveList<LEGAL_ALL>(*position).size() == 0 ? hMate : hRefuted);
                    position->undo_move(move);
                }
                HistoryBoundedProof reference;
                const auto zero = reference.run(*position, 0, 100000, 0);
                const auto zeroNodes = reference.nodes_searched();
                const auto line = reference.run(*position, 1, 100000, 0);
                const auto requiredNodes = reference.nodes_searched();
                const auto limited = reference.run(*position, 1, requiredNodes - 1, 0);
                const auto aggregate = aggregate_history_proof_numbers(true, children);
                const auto selection = select_history_child(true, children, selectionThreshold);
                onePlyMatches &= !children.empty() && position->sfen() == original
                              && zero.status == ProofLineStatus::MissingProof && zero.moves.empty() && zeroNodes == 1
                              && requiredNodes > 1 && limited.status == ProofLineStatus::NodeLimit && limited.moves.empty()
                              && selection.status == HistorySelectionStatus::Resolved
                              && selection.parent.outcome == aggregate.outcome
                              && ((line.status == ProofLineStatus::Complete && aggregate.outcome == HOutcome::Mate)
                                  || (line.status == ProofLineStatus::MissingProof && aggregate.outcome == HOutcome::Refuted));
            }
            tester.test("GPS history proof numbers match bounded one-ply positions", onePlyMatches);
            bool prototypeMatches = true;
            struct PrototypeCase { const char* sfen; int plies; };
            for (const auto& c : {PrototypeCase{"4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1", 1},
                                  PrototypeCase{"4k4/9/9/9/9/9/9/9/4K4 b R 1", 1},
                                  PrototypeCase{"3sks3/9/4+P4/9/9/+B8/9/9/9 b S2rb4gs4n4l17p 1", 3},
                                  PrototypeCase{"l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88", 5}})
            {
                auto position = std::make_unique<Position>();
                if (position->set(c.sfen).has_value()) { prototypeMatches = false; continue; }
                const auto original = position->sfen();
                const auto originalKey = position->key();
                const std::vector<ExactHistoryPosition> rootTrace{ExactHistoryPosition(*position)};
                HistoryBoundedProof reference;
                const auto line = reference.run(*position, c.plies, 1000000, 0, nullptr, &rootTrace, true);
                HistoryDfpnPrototype prototype;
                const auto found = prototype.run(*position, rootTrace, c.plies, 1000000, 1000000, 0);
                bool witnessValid = found.witness.empty();
                if (found.status == HistoryDfpnStatus::Mate)
                {
                    witnessValid = !found.witness.empty() && found.witness.size() % 2 == 1
                                && found.witness.size() <= static_cast<std::size_t>(c.plies)
                                && found.witness.size() >= line.moves.size();
                    std::size_t applied = 0;
                    for (const auto move : found.witness)
                    {
                        if (!position->pseudo_legal(move, true) || !position->legal(move)
                            || (applied % 2 == 0 && !position->gives_check(move)))
                        {
                            witnessValid = false;
                            break;
                        }
                        position->do_move(move);
                        ++applied;
                    }
                    if (applied != found.witness.size() || !position->checkers() || MoveList<LEGAL_ALL>(*position).size() != 0)
                        witnessValid = false;
                    while (applied) position->undo_move(found.witness[--applied]);
                }
                prototypeMatches &= position->sfen() == original && position->key() == originalKey
                                 && witnessValid
                                 && (!found.optimal || (!found.optimal_line.empty()
                                     && found.optimal_line.size() == line.moves.size()))
                                 && (c.plies != 1 || found.status != HistoryDfpnStatus::Mate || found.optimal)
                                 && (found.optimal || found.optimal_line.empty())
                                 && ((line.status == ProofLineStatus::Complete && found.status == HistoryDfpnStatus::Mate)
                                     || (line.status == ProofLineStatus::MissingProof
                                         && found.status == HistoryDfpnStatus::RefutedWithinDepth));
                if (found.nodes > 1 && found.tree_nodes > 1)
                {
                    const auto nodeBoundary = prototype.run(*position, rootTrace, c.plies, found.nodes - 1, 1000000, 0);
                    const auto treeBoundary = prototype.run(*position, rootTrace, c.plies, 1000000, found.tree_nodes - 1, 0);
                    prototypeMatches &= nodeBoundary.status == HistoryDfpnStatus::NodeLimit
                                     && nodeBoundary.nodes <= found.nodes - 1
                                     && treeBoundary.status == HistoryDfpnStatus::TreeLimit
                                     && treeBoundary.tree_nodes <= found.tree_nodes - 1
                                     && position->sfen() == original && position->key() == originalKey;
                }
            }
            tester.test("GPS history dfpn prototype matches bounded short positions", prototypeMatches);
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
            {
                const std::string sfen = "4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1";
                auto position = std::make_unique<Position>();
                const bool valid = !position->set(sfen).has_value();
                HistoryDfpnSolver adapter;
                adapter.set_history(false, sfen, {}, true);
                adapter.set_flat_paired_test(true);
                adapter.alloc_by_nodes_limit(1000);
                Mate::Dfpn::MateConfig config;
                config.goal = Mate::Dfpn::MateGoal::OptimalLine;
                config.max_depth = 3;
                config.max_nodes = 10000;
                adapter.set_config(config);
                const auto move = adapter.mate_dfpn(*position);
                const bool onePly = valid && move.is_ok() && adapter.get_pv().size() == 1
                                 && adapter.get_nodes_searched() <= config.max_nodes;
                const std::string threeSfen = "3sks3/9/4+P4/9/9/+B8/9/9/K8 b S2rb4gs4n4l17p 1";
                const bool threeValid = !position->set(threeSfen).has_value();
                adapter.set_history(false, threeSfen, {}, true);
                const auto threeMove = adapter.mate_dfpn(*position);
                const bool threePly = threeValid && threeMove.is_ok() && adapter.get_pv().size() == 3
                                   && adapter.get_nodes_searched() <= config.max_nodes;
                const std::string elevenSfen = "lng3gnl/2s2ksR1/p1pp1lpS1/4Bg2P/2PN5/4P4/P2PBPP2/3G1K3/5S1NL b R6Pp 77";
                const bool elevenValid = !position->set(elevenSfen).has_value();
                adapter.set_history(false, elevenSfen, {}, true);
                adapter.alloc_by_nodes_limit(1000000);
                config.max_depth = 13;
                config.max_nodes = 10000000;
                adapter.set_config(config);
                const auto elevenMove = adapter.mate_dfpn(*position);
                tester.test("GPS bounded paired solver accepts node-only allocation",
                            onePly && threePly && elevenValid && elevenMove.is_ok() && adapter.get_pv().size() == 11
                            && adapter.get_nodes_searched() <= config.max_nodes);
            }
#endif
            {
                const std::string sfen = "6+Rnl/4pg3/p4S1kp/1pP1S1pp1/9/4L4/PPN1gPP1P/2K1S+r2L/L8 w 2BG2N2Pgs4p 110";
                auto position = std::make_unique<Position>();
                const bool valid = !position->set(sfen).has_value();
                HistoryDfpnSolver adapter;
                adapter.set_history(false, sfen, {}, true);
                Mate::Dfpn::MateConfig config;
                config.max_depth = 5;
                config.max_nodes = 1000000;
                adapter.set_config(config);
                const auto any = adapter.mate_dfpn(*position);
                const auto anyPv = adapter.get_pv();
                const auto anyNodes = adapter.get_nodes_searched();
                config.max_nodes = anyNodes;
                config.goal = Mate::Dfpn::MateGoal::PreferShort;
                adapter.set_config(config);
                const auto preferred = adapter.mate_dfpn(*position);
                const auto preferredNodes = adapter.get_nodes_searched();
                config.goal = Mate::Dfpn::MateGoal::OptimalLine;
                adapter.set_config(config);
                const auto limited = adapter.mate_dfpn(*position);
                const bool limitedReason = adapter.incomplete_reason() != nullptr;
                config.max_nodes = 1000000;
                adapter.set_config(config);
                const auto optimal = adapter.mate_dfpn(*position);
                const auto optimalPv = adapter.get_pv();
                const auto optimalNodes = adapter.get_nodes_searched();
                adapter.alloc(0);
                const auto memoryLimited = adapter.mate_dfpn(*position);
                const bool memoryReason = adapter.incomplete_reason()
                                       && std::string(adapter.incomplete_reason()) == "history dfpn tree memory limit reached"
                                       && !adapter.is_out_of_memory() && adapter.get_pv().empty();
                adapter.alloc_by_nodes_limit(100000);
                const auto nodesAllocated = adapter.mate_dfpn(*position);
                adapter.alloc(8);
                adapter.set_frontier_test(true);
                config.goal = Mate::Dfpn::MateGoal::AnyMate;
                adapter.set_config(config);
                const auto frontierAny = adapter.mate_dfpn(*position);
                config.goal = Mate::Dfpn::MateGoal::PreferShort;
                adapter.set_config(config);
                const auto frontierShort = adapter.mate_dfpn(*position);
                config.goal = Mate::Dfpn::MateGoal::OptimalLine;
                adapter.set_config(config);
                const auto frontierOptimal = adapter.mate_dfpn(*position);
                const auto frontierPv = adapter.get_pv();
                adapter.set_frontier_test(false);
                adapter.set_tree_node_limit(1);
                const auto treeLimited = adapter.mate_dfpn(*position);
                const bool treeReason = adapter.incomplete_reason() != nullptr;
                adapter.set_tree_node_limit(100000);
                config.max_depth = 1;
                adapter.set_config(config);
                const auto shallow = adapter.mate_dfpn(*position);
                config.max_depth = 5;
                adapter.set_config(config);
                adapter.dfpn_stop(true);
                const auto stopped = adapter.mate_dfpn(*position);
                const auto stoppedNodes = adapter.get_nodes_searched();
                adapter.dfpn_stop(false);
                adapter.set_history(false, sfen, {}, false);
                const auto invalid = adapter.mate_dfpn(*position);
                tester.test("GPS history dfpn solver honors goal limits and history",
                            valid && any.is_ok() && !anyPv.empty() && anyPv.front() == any && anyNodes > 0
                            && preferred.is_ok() && preferredNodes == anyNodes
                            && limited == Move::none() && limitedReason && optimal.is_ok()
                            && memoryLimited == Move::none() && memoryReason && nodesAllocated.is_ok()
                            && frontierAny.is_ok() && frontierShort.is_ok() && frontierOptimal.is_ok()
                            && frontierPv.size() == 5 && frontierPv.front() == frontierOptimal
                            && optimalPv.size() == 5 && optimalPv.front() == optimal && optimalNodes <= config.max_nodes
                            && treeLimited == Move::none() && treeReason && shallow == Move::none()
                            && stopped == Move::none() && stoppedNodes == 0
                            && invalid == Move::none() && adapter.incomplete_reason() && adapter.get_nodes_searched() == 0
                            && position->sfen() == sfen);
            }
            {
                const std::string sfen = "6+Rnl/4pg3/p4S1kp/1pP1S1pp1/9/4L4/PPN1gPP1P/2K1S+r2L/L8 w 2BG2N2Pgs4p 110";
                auto position = std::make_unique<Position>();
                const bool valid = !position->set(sfen).has_value();
                const std::vector<ExactHistoryPosition> rootTrace{ExactHistoryPosition(*position)};
                HistoryDfpnPrototype prototype;
                const auto basic = prototype.run(*position, rootTrace, 5, 1000000, 100000, 0);
                const auto basicProgress = prototype.nodes_searched();
                const auto boundary = prototype.run(*position, rootTrace, 5, basic.nodes, 100000, 0, nullptr, true);
                const auto boundaryProgress = prototype.nodes_searched();
                const auto refined = prototype.run(*position, rootTrace, 5, 1000000, 100000, 0, nullptr, true);
                const auto refinedProgress = prototype.nodes_searched();
                std::atomic<bool> stopped{true};
                const auto stoppedResult = prototype.run(*position, rootTrace, 5, 1000000, 100000, 0, &stopped, true);
                const auto stoppedProgress = prototype.nodes_searched();
                std::atomic<bool> stopAfterProof{false};
                const auto stopAfterWitness = [](void* context) {
                    static_cast<std::atomic<bool>*>(context)->store(true, std::memory_order_relaxed);
                };
                const auto provenThenStopped = prototype.run(
                    *position, rootTrace, 5, 1000000, 100000, 0, &stopAfterProof, true, false,
                    std::numeric_limits<std::size_t>::max(), stopAfterWitness, &stopAfterProof);
                const bool stoppedAfterProof = stopAfterProof.load(std::memory_order_relaxed);
                stopAfterProof.store(false, std::memory_order_relaxed);
                const auto afterProofRestart = prototype.run(
                    *position, rootTrace, 5, 1000000, 100000, 0, &stopAfterProof, true);
                tester.test("GPS history dfpn keeps proven mate when stopped before refinement",
                            valid && stoppedAfterProof && provenThenStopped.status == HistoryDfpnStatus::Mate
                            && provenThenStopped.witness == basic.witness && !provenThenStopped.optimal
                            && provenThenStopped.optimal_line.empty() && provenThenStopped.nodes == basic.nodes
                            && afterProofRestart.status == HistoryDfpnStatus::Mate && afterProofRestart.optimal
                            && afterProofRestart.optimal_line == refined.optimal_line
                            && position->sfen() == sfen);
                HistoryBoundedProof reference;
                const auto exact = reference.run(*position, 5, 1000000, 0, nullptr, &rootTrace, true);
                HistoryBoundedProof hinted;
                const auto hintedLine = hinted.run(*position, 5, 1000000, 0, nullptr, &rootTrace, true,
                                                   nullptr, Move::none(), nullptr, false, &basic.witness);
                auto invalidHint = basic.witness;
                if (!invalidHint.empty()) invalidHint[0] = Move::none();
                HistoryBoundedProof invalidHintProof;
                const auto invalidHintLine = invalidHintProof.run(*position, 5, 1000000, 0, nullptr, &rootTrace, true,
                                                                  nullptr, Move::none(), nullptr, false, &invalidHint);
                const auto checks = generate_check_moves(*position).moves;
                Move treeCandidate = checks.size() > 1 ? checks.back() : Move::none();
                const HistoryProofReuse treeOrder{
                    &treeCandidate,
                    [](const void* p) { return *static_cast<const Move*>(p); },
                    [](const void*, Move) -> const void* { return nullptr; }};
                HistoryBoundedProof treeHintProof;
                const auto treeHintLine = treeHintProof.run(*position, 5, 1000000, 0, nullptr, &rootTrace, true,
                                                            nullptr, Move::none(), nullptr, false, nullptr, &treeOrder);
                treeCandidate = Move::none();
                HistoryBoundedProof invalidTreeProof;
                const auto invalidTreeLine = invalidTreeProof.run(*position, 5, 1000000, 0, nullptr, &rootTrace, true,
                                                                  nullptr, Move::none(), nullptr, false, nullptr, &treeOrder);
                const HistoryProofReuse unvalidatedOrder{
                    &treeCandidate,
                    [](const void*) { return Move::none(); },
                    [](const void* p, Move) -> const void* { return p; },
                    [](const void*) { return 0; },
                    [](const void*) { return true; }, 5};
                HistoryBoundedProof unvalidatedProof;
                const auto unvalidatedLine = unvalidatedProof.run(*position, 5, 1000000, 0, nullptr, &rootTrace, false,
                                                                  nullptr, Move::none(), nullptr, false, nullptr, &unvalidatedOrder);
                auto shallowOrder = unvalidatedOrder;
                const Move shallowNodes[]{Move::resign(), Move::none()};
                shallowOrder.root = shallowNodes;
                shallowOrder.child = [](const void* p, Move) -> const void* {
                    const auto* node = static_cast<const Move*>(p);
                    return *node == Move::resign() ? node + 1 : nullptr;
                };
                shallowOrder.mate_bound = nullptr;
                shallowOrder.proof_depth = 4;
                HistoryBoundedProof shallowProof;
                const auto shallowLine = shallowProof.run(*position, 5, 1000000, 0, nullptr, &rootTrace, true,
                                                          nullptr, Move::none(), nullptr, false, nullptr, &shallowOrder);
                tester.test("GPS history dfpn refinement keeps proof and shares node limit",
                            valid && basic.status == HistoryDfpnStatus::Mate && !basic.optimal
                            && boundary.status == HistoryDfpnStatus::Mate && !boundary.optimal
                            && boundary.witness == basic.witness && boundary.nodes == basic.nodes
                            && basicProgress == basic.nodes && boundaryProgress == boundary.nodes
                            && refined.status == HistoryDfpnStatus::Mate && refined.optimal
                            && refined.proven_defenses_skipped > 0
                            && refined.refuted_attacks_skipped > 0
                            && refined.nodes > basic.nodes && refined.nodes <= 1000000
                            && refinedProgress == refined.nodes && stoppedProgress == 0
                            && stoppedResult.status == HistoryDfpnStatus::Stopped
                            && refined.witness == basic.witness && refined.optimal_line.size() == 5
                            && exact.status == ProofLineStatus::Complete && refined.optimal_line.size() == exact.moves.size()
                            && hintedLine.status == ProofLineStatus::Complete && hintedLine.moves.size() == exact.moves.size()
                            && hinted.line_hint_uses() > 0
                            && invalidHintLine.status == ProofLineStatus::Complete && invalidHintLine.moves == exact.moves
                            && invalidHintProof.line_hint_uses() == 0
                            && checks.size() > 1 && treeHintProof.tree_hint_uses() > 0
                            && treeHintLine.status == ProofLineStatus::Complete && treeHintLine.moves.size() == exact.moves.size()
                            && invalidTreeLine.status == ProofLineStatus::Complete && invalidTreeLine.moves == exact.moves
                            && invalidTreeProof.tree_hint_uses() == 0
                            && unvalidatedLine.status == ProofLineStatus::Complete && unvalidatedLine.moves == exact.moves
                            && unvalidatedProof.proven_defenses_skipped() == 0
                            && unvalidatedProof.refuted_attacks_skipped() == 0
                            && shallowLine.status == ProofLineStatus::Complete && shallowLine.moves == exact.moves
                            && shallowProof.refuted_attacks_skipped() == 0
                            && position->sfen() == sfen);
            }
            {
                auto position = std::make_unique<Position>();
                const bool set = !position->set("4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1").has_value();
                const std::vector<ExactHistoryPosition> rootTrace{ExactHistoryPosition(*position)};
                HistoryDfpnPrototype prototype;
                const auto noNodes = prototype.run(*position, rootTrace, 1, 0, 1000, 0);
                const auto noTree = prototype.run(*position, rootTrace, 1, 1000, 0, 0);
                const auto smallTree = prototype.run(*position, rootTrace, 1, 1000, 1, 0);
                const auto smallMemory = prototype.run(*position, rootTrace, 1, 1000, 1000, 0,
                                                       nullptr, false, false, 1);
                std::atomic<bool> stoppedPrototype{true};
                const auto stoppedResult = prototype.run(*position, rootTrace, 1, 1000, 1000, 0, &stoppedPrototype);
                const auto tooDeep = prototype.run(*position, rootTrace, 14, 1000, 1000, 0);
                const auto frontier = prototype.run(*position, rootTrace, 15, 1000, 1000, 0, nullptr, false, true);
                const auto tooDeepAgain = prototype.run(*position, rootTrace, 14, 1000, 1000, 0);
                const auto resumed = prototype.run(*position, rootTrace, 1, 1000, 1000, 0);
                std::size_t lower = 0, upper = 8192;
                bool memoryBoundary = true;
                while (lower < upper) {
                    const auto middle = lower + (upper - lower) / 2;
                    const auto trial = prototype.run(*position, rootTrace, 1, 1000, 1000, 0,
                                                     nullptr, false, false, middle);
                    if (trial.status == HistoryDfpnStatus::Mate) upper = middle;
                    else if (trial.status == HistoryDfpnStatus::MemoryLimit) lower = middle + 1;
                    else { memoryBoundary = false; break; }
                }
                const auto atMemory = prototype.run(*position, rootTrace, 1, 1000, 1000, 0,
                                                    nullptr, false, false, upper);
                const auto belowMemory = prototype.run(*position, rootTrace, 1, 1000, 1000, 0,
                                                       nullptr, false, false, upper ? upper - 1 : 0);
                memoryBoundary &= upper > 0 && upper < 8192 && atMemory.status == HistoryDfpnStatus::Mate
                               && belowMemory.status == HistoryDfpnStatus::MemoryLimit
                               && atMemory.witness == resumed.witness && atMemory.nodes == resumed.nodes;
                tester.test("GPS history dfpn prototype honors limits stop and restart",
                            set && noNodes.status == HistoryDfpnStatus::NodeLimit && noNodes.nodes == 0
                            && noTree.status == HistoryDfpnStatus::TreeLimit && noTree.tree_nodes == 0
                            && smallTree.status == HistoryDfpnStatus::TreeLimit && smallTree.tree_nodes <= 1
                            && smallMemory.status == HistoryDfpnStatus::MemoryLimit && smallMemory.witness.empty()
                            && memoryBoundary
                            && stoppedResult.status == HistoryDfpnStatus::Stopped && stoppedResult.nodes == 0
                            && tooDeep.status == HistoryDfpnStatus::Unsupported
                            && tooDeepAgain.status == HistoryDfpnStatus::Unsupported
                            && frontier.status == HistoryDfpnStatus::Mate && frontier.witness.size() == 1
                            && resumed.status == HistoryDfpnStatus::Mate && resumed.nodes <= 1000
                            && resumed.witness.size() == 1 && noNodes.witness.empty() && noTree.witness.empty()
                            && stoppedResult.witness.empty()
                            && position->sfen() == "4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1");
            }
#if defined(USE_MATE_DFPN)
            {
                const std::string sfen = "4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1";
                auto root = std::make_unique<Position>();
                auto other = std::make_unique<Position>();
                const bool valid = !root->set(sfen).has_value()
                    && !other->set("4k4/9/3LGL3/9/9/9/9/9/4K4 b G 2").has_value();
                HistoryGpsSolver adapter;
                adapter.alloc(8);
                Mate::Dfpn::MateConfig config;
                config.max_depth = 1;
                config.max_nodes = 100000;
                config.history = Mate::Dfpn::MateHistoryPolicy::IncludePrior;
                adapter.set_config(config);
                adapter.set_history(false, sfen, {}, true);
                const auto normal = adapter.mate_dfpn(*root);
                const auto normalPv = adapter.get_pv();
                const auto normalNodes = adapter.get_nodes_searched();
                SharedMateTable hints(4096);
                hints.store(root->key(), BLACK, normal);
                const bool attackerKey = hints.available() && hints.probe(root->key(), BLACK) == normal
                    && hints.probe(root->key(), WHITE) == Move::none();
                SharedMateTable collision(1);
                SharedMateTable predecessor(4096);
                const auto predecessorKey = root->key();
                const bool noPredecessor = !predecessor.store_predecessor_hint(*root, normal);
                root->do_move(normal);
                const bool predecessorStored = predecessor.store_predecessor_hint(*root, normal)
                    && predecessor.probe(predecessorKey, WHITE) == normal
                    && predecessor.probe(predecessorKey, BLACK) == Move::none();
                root->undo_move(normal);
                tester.test("GPS predecessor hint uses the child attacker and previous key",
                            noPredecessor && predecessorStored && root->key() == predecessorKey);
                auto precedingGame = std::make_unique<Position>();
                precedingGame->set_hirate();
                const auto ancestorKey = precedingGame->key();
                const auto firstGameMove = USIEngine::to_move(*precedingGame, "7g7f");
                precedingGame->do_move(firstGameMove);
                const auto defenseKeyForHint = precedingGame->key();
                const auto secondGameMove = USIEngine::to_move(*precedingGame, "3c3d");
                precedingGame->do_move(secondGameMove);
                SharedMateTable predecessorChain(65536);
                const bool chainStored = predecessorChain.store_predecessor_hint(*precedingGame, secondGameMove);
                tester.test("GPS predecessor hint marks the two-ply ancestor only as candidate",
                            chainStored && predecessorChain.probe(defenseKeyForHint, BLACK) == secondGameMove
                                && predecessorChain.has_no_mate_hint(ancestorKey, BLACK)
                                && !predecessorChain.has_no_mate_hint(ancestorKey, WHITE)
                                && !predecessorChain.probe_proven_no_mate(ancestorKey, BLACK, true, 10, 100,
                                                                          0, 0, 0));
                SharedMateTable candidateOnly(4096);
                candidateOnly.mark_no_mate_candidate(root->key(), BLACK);
                HistoryGpsSolver candidateSolver;
                candidateSolver.alloc(1);
                auto candidateConfig = config;
                candidateConfig.max_depth = 3;
                candidateConfig.history = Mate::Dfpn::MateHistoryPolicy::FromRoot;
                candidateConfig.need_pv = false;
                candidateSolver.set_config(candidateConfig);
                candidateSolver.set_shared_mate_table(&candidateOnly);
                tester.test("GPS no-mate candidate alone does not refute a mate",
                            candidateSolver.mate_dfpn(*root) == normal);
                collision.store_no_checks(root->key(), BLACK, true);
                collision.store(root->key(), BLACK, normal);
                const auto snapshot = collision.probe_attack(root->key(), BLACK);
                const bool preservedTerminal = snapshot.no_checks == 1 && snapshot.move == normal
                    && collision.probe_attack(root->key(), WHITE).no_checks == -1;
                collision.store(root->key(), WHITE, normal);
                tester.test("GPS shared hints distinguish attackers on collision",
                            preservedTerminal && collision.probe_no_checks(root->key(), BLACK) < 0
                                && collision.probe(root->key(), BLACK) == Move::none()
                                && collision.probe(root->key(), WHITE) == normal);
                collision.store_no_escapes(root->key(), BLACK);
                const bool escapeAttacker = collision.probe_no_escapes(root->key(), BLACK)
                    && !collision.probe_no_escapes(root->key(), WHITE);
                collision.store(root->key(), WHITE, normal);
                tester.test("GPS shared no-escape collision clears terminal", escapeAttacker
                            && !collision.probe_no_escapes(root->key(), BLACK)
                            && !collision.probe_no_escapes(root->key(), WHITE));
#if !defined(__EMSCRIPTEN__)
                std::atomic<bool> concurrentOk{true};
                std::vector<std::thread> hintThreads;
                const auto hintKey = root->key();
                for (int i = 0; i < 4; ++i)
                    hintThreads.emplace_back([&] {
                        for (int n = 0; n < 5000; ++n) {
                            hints.store(hintKey, BLACK, normal);
                            if (hints.probe(hintKey, BLACK) != normal) concurrentOk.store(false);
                        }
                    });
                for (auto& t : hintThreads) t.join();
                tester.test("GPS shared hints concurrent access", concurrentOk.load());
                // すべてのキーを1バケットに衝突させ、読み出した各フィールドが
                // 別の攻め方・履歴から混入しないことを並行置換中に確認する。
                SharedMateTable contested(1, 1);
                auto collisionPosition = std::make_unique<Position>();
                const bool collisionSet = !collisionPosition->set("4k4/9/9/9/9/9/9/9/4K4 b - 1").has_value();
                const HASH_KEY contestedKeys[2] = {root->key(), collisionPosition->key()};
                const Color contestedAttackers[2] = {BLACK, WHITE};
                const Move contestedMoves[2] = {normal, make_move_drop(PAWN, SQ_52, BLACK)};
                std::atomic<bool> contestedOk{true};
                std::vector<std::thread> contestedThreads;
                for (int id = 0; id < 2; ++id)
                    contestedThreads.emplace_back([&, id] {
                        for (int n = 0; n < 5000; ++n) {
                            const auto key = contestedKeys[id];
                            const auto attacker = contestedAttackers[id];
                            const u64 first = 101 + id, second = 201 + id;
                            contested.store(key, attacker, contestedMoves[id]);
                            contested.store_no_checks(key, attacker, id != 0);
                            contested.store_history_mate(key, attacker, 3, first, second, 4, contestedMoves[id]);
                            contested.store_proven_no_mate(key, attacker, false, 7 + id, 2, first, second, 4);
                        }
                    });
                for (int id = 0; id < 2; ++id)
                    contestedThreads.emplace_back([&, id] {
                        const auto key = contestedKeys[id];
                        const auto attacker = contestedAttackers[id];
                        const u64 first = 101 + id, second = 201 + id;
                        for (int n = 0; n < 10000; ++n) {
                            const auto entry = contested.probe_attack(key, attacker);
                            const auto mate = contested.probe_history_mate(key, attacker, 3, first, second, 4);
                            const auto proof = contested.probe_proven_no_mate(key, attacker, false, 2, 20,
                                                                              first, second, 4);
                            if ((entry.move.is_ok() && entry.move != contestedMoves[id])
                                || (entry.no_checks >= 0 && entry.no_checks != id)
                                || (mate.is_ok() && mate != contestedMoves[id])
                                || (proof != 0 && proof != unsigned(7 + id))
                                || contested.probe_history_mate(key, attacker, 3, first + 10, second, 4).is_ok())
                                contestedOk.store(false, std::memory_order_relaxed);
                        }
                    });
                for (auto& t : contestedThreads) t.join();
                tester.test("GPS shared table concurrent collision keeps attacker and history separate",
                            collisionSet && contestedKeys[0] != contestedKeys[1] && contestedOk.load());
#endif
                const auto checks = generate_check_moves(*root);
                const auto different = std::find_if(checks.moves.begin(), checks.moves.end(),
                                                    [&](Move m) { return m != normal; });
                if (different != checks.moves.end()) hints.store(root->key(), BLACK, *different);
                adapter.set_shared_mate_table(&hints);
                const bool hintSearch = different != checks.moves.end()
                    && adapter.mate_dfpn(*root) == normal && !adapter.get_pv().empty();
                hints.store(root->key(), BLACK, Move(1));
                const bool illegalHint = adapter.mate_dfpn(*root) == normal && !adapter.get_pv().empty();
                adapter.set_shared_mate_table(nullptr);
                adapter.set_validated_sfen_root(*root);
                const auto fast = adapter.mate_dfpn(*root);
                const bool same = fast == normal && adapter.get_pv() == normalPv
                    && adapter.get_nodes_searched() == normalNodes;
                const auto mismatch = adapter.mate_dfpn(*other);
                const bool rejectedPly = mismatch == Move::none() && adapter.incomplete_reason()
                    && adapter.get_nodes_searched() == 0 && adapter.get_pv().empty();
                adapter.set_history(false, StartSFEN, {}, true);
                const bool invalidated = adapter.mate_dfpn(*root) == Move::none()
                    && adapter.incomplete_reason() && adapter.get_nodes_searched() == 0;
                config.history = Mate::Dfpn::MateHistoryPolicy::FromRoot;
                adapter.set_config(config);
                const bool fromRoot = adapter.mate_dfpn(*root) == normal && adapter.get_pv() == normalPv;
                hints.store(root->key(), BLACK, normal);
                adapter.set_shared_mate_table(&hints);
                const bool rerootHint = other->key() == root->key()
                    && adapter.mate_dfpn(*other) == normal && adapter.get_pv() == normalPv;
                auto noCheckRoot = std::make_unique<Position>();
                const bool noCheckValid = !noCheckRoot->set("4k4/9/9/9/9/9/9/9/4K4 b - 1").has_value();
                const bool noCheckFirst = adapter.mate_dfpn(*noCheckRoot) == Move::null()
                    && hints.probe_no_checks(noCheckRoot->key(), BLACK) >= 0
                    && hints.probe_no_checks(noCheckRoot->key(), WHITE) < 0;
                const bool noCheckReuse = adapter.mate_dfpn(*noCheckRoot) == Move::null()
                    && adapter.get_pv().empty() && adapter.get_nodes_searched() == 0;
                tester.test("GPS shared no-check terminal is attacker-specific and reusable",
                            noCheckValid && noCheckFirst && noCheckReuse);
                auto noCheckCycle = std::make_unique<Position>();
                bool cycleValid = !noCheckCycle->set("4k4/9/9/9/9/9/9/9/4K4 b - 1").has_value();
                const char* kingCycle[] = {"5i6h", "5a6b", "6h5i", "6b5a"};
                for (int i = 0; i < 4 && cycleValid; ++i) {
                    const auto move = USIEngine::to_move(*noCheckCycle, kingCycle[i % 4]);
                    cycleValid = move.is_ok() && noCheckCycle->pseudo_legal(move, true) && noCheckCycle->legal(move);
                    if (cycleValid) noCheckCycle->do_move(move);
                }
                config.history = Mate::Dfpn::MateHistoryPolicy::IncludePrior;
                config.position_history_plies = 4;
                adapter.set_config(config);
                const bool differentNoCheckHistory = adapter.mate_dfpn(*noCheckCycle) == Move::null()
                    && adapter.get_nodes_searched() == 0;
                for (int i = 4; i < 12 && cycleValid; ++i) {
                    const auto move = USIEngine::to_move(*noCheckCycle, kingCycle[i % 4]);
                    cycleValid = move.is_ok() && noCheckCycle->pseudo_legal(move, true) && noCheckCycle->legal(move);
                    if (cycleValid) noCheckCycle->do_move(move);
                }
                config.position_history_plies = 12;
                adapter.set_config(config);
                const bool rejectFourfold = adapter.mate_dfpn(*noCheckCycle) == Move::none();
                tester.test("GPS no-check shortcut validates prior fourfold", cycleValid && differentNoCheckHistory
                            && rejectFourfold);
                config.history = Mate::Dfpn::MateHistoryPolicy::FromRoot;
                config.position_history_plies = -1;
                adapter.set_config(config);
                SharedMateTable mateTerminals(4096);
                adapter.set_shared_mate_table(&mateTerminals);
                const bool firstMate = adapter.mate_dfpn(*root) == normal;
                root->do_move(normal);
                const bool cachedMateLeaf = mateTerminals.probe_no_escapes(root->key(), BLACK)
                    && !mateTerminals.probe_no_escapes(root->key(), WHITE);
                root->undo_move(normal);
                const bool secondMate = adapter.mate_dfpn(*root) == normal && adapter.get_pv() == normalPv;
                tester.test("GPS shared no-escape leaf is reusable", firstMate && cachedMateLeaf && secondMate);
                adapter.set_shared_mate_table(&hints);
                SharedMateTable rootProofs(4096);
                HistoryGpsSolver proofSolver;
                proofSolver.alloc(8);
                Mate::Dfpn::MateConfig proofConfig;
                proofConfig.max_depth = 1;
                proofConfig.max_nodes = 100000;
                proofConfig.history = Mate::Dfpn::MateHistoryPolicy::FromRoot;
                proofConfig.need_pv = false;
                proofSolver.set_config(proofConfig);
                proofSolver.set_shared_mate_table(&rootProofs);
                const auto proofFirst = proofSolver.mate_dfpn(*root);
                const auto proofNodes = proofSolver.get_nodes_searched();
                HistoryGpsSolver otherSolver;
                otherSolver.alloc(1);
                otherSolver.set_config(proofConfig);
                otherSolver.set_shared_mate_table(&rootProofs);
                const auto proofAgain = otherSolver.mate_dfpn(*other);
                const bool reusedRootProof = proofFirst == normal && proofNodes > 0
                    && proofAgain == normal && otherSolver.get_nodes_searched() == 0
                    && otherSolver.get_pv().size() == 1;
                proofConfig.history = Mate::Dfpn::MateHistoryPolicy::IncludePrior;
                proofConfig.position_history_plies = 0;
                proofSolver.set_config(proofConfig);
                // 1手詰めの別履歴向け検証を通らないよう、通常のヒントだけ不正にする。
                rootProofs.store(root->key(), BLACK, Move(1));
                const bool noCrossPolicy = proofSolver.mate_dfpn(*root) == normal
                    && proofSolver.get_nodes_searched() > 0;
                proofConfig.history = Mate::Dfpn::MateHistoryPolicy::FromRoot;
                proofConfig.position_history_plies = -1;
                proofConfig.need_pv = true;
                proofSolver.set_config(proofConfig);
                const bool fullPvSearch = proofSolver.mate_dfpn(*root) == normal
                    && proofSolver.get_nodes_searched() > 0 && proofSolver.get_pv() == normalPv;
                proofConfig.need_pv = false;
                proofSolver.set_config(proofConfig);
                rootProofs.store_root_mate(root->key(), BLACK, 0, Move(1));
                rootProofs.store(root->key(), BLACK, Move(1));
                const bool illegalProofMove = proofSolver.mate_dfpn(*root) == normal
                    && proofSolver.get_nodes_searched() > 0;
                tester.test("GPS root proof reuse respects history and PV policy",
                            reusedRootProof && noCrossPolicy && fullPvSearch && illegalProofMove);
                SharedMateTable proofCollision(1);
                proofCollision.store_root_mate(root->key(), BLACK, 5, normal);
                const bool depths = proofCollision.probe_root_mate(root->key(), BLACK, 4) == Move::none()
                    && proofCollision.probe_root_mate(root->key(), BLACK, 5) == normal
                    && proofCollision.probe_root_mate(root->key(), BLACK, 6) == normal;
                proofCollision.store(root->key(), WHITE, normal);
                tester.test("GPS root proof respects depth, attacker and collision", depths
                            && proofCollision.probe_root_mate(root->key(), BLACK, 5) == Move::none()
                            && proofCollision.probe_root_mate(root->key(), WHITE, 5) == Move::none());
                proofCollision.store_history_mate(root->key(), BLACK, 5, 11, 22, 3, normal);
                const bool historyIdentity = proofCollision.probe_history_mate(root->key(), BLACK, 5, 11, 22, 3) == normal
                    && proofCollision.probe_history_mate(root->key(), BLACK, 4, 11, 22, 3) == Move::none()
                    && proofCollision.probe_history_mate(root->key(), BLACK, 5, 12, 22, 3) == Move::none()
                    && proofCollision.probe_history_mate(root->key(), BLACK, 5, 11, 23, 3) == Move::none()
                    && proofCollision.probe_history_mate(root->key(), BLACK, 5, 11, 22, 4) == Move::none()
                    && proofCollision.probe_history_mate(root->key(), WHITE, 5, 11, 22, 3) == Move::none();
                proofCollision.store_no_checks(root->key(), WHITE, false);
                tester.test("GPS history proof respects digest, length, depth and collision", historyIdentity
                            && proofCollision.probe_history_mate(root->key(), BLACK, 5, 11, 22, 3) == Move::none());
                proofCollision.store_history_no_mate(root->key(), BLACK, 5, 11, 22, 3);
                const bool historyRefutation = proofCollision.probe_history_no_mate(root->key(), BLACK, 5, 11, 22, 3)
                    && proofCollision.probe_history_no_mate(root->key(), BLACK, 4, 11, 22, 3)
                    && !proofCollision.probe_history_no_mate(root->key(), BLACK, 6, 11, 22, 3)
                    && !proofCollision.probe_history_no_mate(root->key(), BLACK, 5, 11, 23, 3)
                    && !proofCollision.probe_history_no_mate(root->key(), WHITE, 5, 11, 22, 3);
                proofCollision.store_history_mate(root->key(), BLACK, 5, 33, 44, 3, normal);
                tester.test("GPS bounded history refutation checks depth and identity", historyRefutation
                            && !proofCollision.probe_history_no_mate(root->key(), BLACK, 5, 11, 22, 3)
                            && !proofCollision.probe_history_no_mate(root->key(), BLACK, 5, 33, 44, 3));
                SharedMateTable provenCandidate(1);
                provenCandidate.store_proven_no_mate(root->key(), BLACK, false, 5, 2, 11, 22, 3);
                tester.test("GPS proven no-mate is a revalidation candidate for other histories",
                            provenCandidate.has_no_mate_hint(root->key(), BLACK)
                                && !provenCandidate.has_no_mate_hint(root->key(), WHITE)
                                && !provenCandidate.probe_proven_no_mate(root->key(), BLACK, false, 3, 100,
                                                                         12, 22, 3));
                auto boundedRoot = std::make_unique<Position>();
                const bool boundedValid = !boundedRoot->set("4k4/9/9/9/9/9/9/9/R3K4 b - 1").has_value();
                SharedMateTable boundedTable(4096);
                HistoryGpsSolver boundedSolver;
                boundedSolver.alloc(1);
                Mate::Dfpn::MateConfig boundedConfig;
                boundedConfig.max_depth = 1;
                boundedConfig.max_nodes = 100000;
                boundedConfig.need_pv = false;
                boundedConfig.history = Mate::Dfpn::MateHistoryPolicy::FromRoot;
                boundedSolver.set_config(boundedConfig);
                boundedSolver.set_shared_mate_table(&boundedTable);
                const auto boundedFirst = boundedSolver.mate_dfpn(*boundedRoot);
                const auto boundedNodes = boundedSolver.get_nodes_searched();
                const auto boundedSecond = boundedSolver.mate_dfpn(*boundedRoot);
                const bool boundedReuse = boundedValid && boundedFirst == Move::none() && boundedNodes > 0
                    && boundedSecond == Move::none() && boundedSolver.get_nodes_searched() == 0;
                boundedConfig.max_depth = 3;
                boundedSolver.set_config(boundedConfig);
                boundedSolver.mate_dfpn(*boundedRoot);
                tester.test("GPS bounded refutation reuse never reports unbounded no mate", boundedReuse
                            && boundedSolver.get_nodes_searched() > 0);
                boundedConfig.max_depth = 1;
                boundedConfig.history = Mate::Dfpn::MateHistoryPolicy::IncludePrior;
                boundedConfig.position_history_plies = 0;
                boundedSolver.set_config(boundedConfig);
                const auto priorFirst = boundedSolver.mate_dfpn(*boundedRoot);
                const auto priorFirstNodes = boundedSolver.get_nodes_searched();
                const auto priorSecond = boundedSolver.mate_dfpn(*boundedRoot);
                tester.test("GPS bounded refutation keeps history policy separate",
                            priorFirst == Move::none() && priorFirstNodes > 0 && priorSecond == Move::none()
                                && boundedSolver.get_nodes_searched() == 0);
                const std::string noMateSfen = "9/3k4g/1G7/9/9/r8/9/9/4K4 b - 1";
                auto noMateRoot = std::make_unique<Position>();
                auto noMateCycled = std::make_unique<Position>();
                bool noMateValid = !noMateRoot->set(noMateSfen).has_value() && !noMateCycled->set(noMateSfen).has_value();
                for (const char* text : {"8c8b", "1b1a", "8b8c", "1a1b"}) {
                    const auto move = USIEngine::to_move(*noMateCycled, text);
                    if (!move.is_ok() || !noMateCycled->pseudo_legal(move, true) || !noMateCycled->legal(move)) {
                        noMateValid = false;
                        break;
                    }
                    noMateCycled->do_move(move);
                }
                SharedMateTable noMateTable(65536), missingNoMateTable(65536);
                HistoryGpsSolver noMateSource, noMateTarget, noMateMissing;
                noMateSource.alloc(8);
                noMateTarget.alloc(8);
                noMateMissing.alloc(8);
                Mate::Dfpn::MateConfig noMateConfig;
                noMateConfig.max_nodes = 100000;
                noMateConfig.max_depth = 3;
                noMateConfig.need_pv = false;
                noMateConfig.history = Mate::Dfpn::MateHistoryPolicy::IncludePrior;
                noMateConfig.position_history_plies = 0;
                noMateSource.set_config(noMateConfig);
                noMateSource.set_shared_mate_table(&noMateTable);
                const auto noMateFirst = noMateSource.mate_dfpn(*noMateRoot);
                const bool sourceHint = noMateTable.has_no_mate_hint(noMateRoot->key(), BLACK);
                SharedMateTable naturalTable(65536);
                HistoryGpsSolver naturalSource, naturalRefutation;
                naturalSource.alloc(8);
                naturalRefutation.alloc(8);
                naturalSource.set_config(noMateConfig);
                naturalSource.set_shared_mate_table(&naturalTable);
                naturalSource.mate_dfpn(*noMateRoot);
                const auto naturalSameHistory = naturalSource.mate_dfpn(*noMateRoot);
                tester.test("GPS promotes a bounded refutation when all checks are stopped",
                            naturalSameHistory == Move::null() && naturalSource.get_nodes_searched() > 0);
                auto naturalConfig = noMateConfig;
                naturalConfig.position_history_plies = 4;
                naturalRefutation.set_config(naturalConfig);
                naturalRefutation.set_shared_mate_table(&naturalTable);
                const auto naturalResult = naturalRefutation.mate_dfpn(*noMateCycled);
                tester.test("GPS naturally shares unbounded refutation across different histories",
                            noMateValid && noMateFirst == Move::none() && naturalResult == Move::null()
                                && naturalRefutation.get_nodes_searched() > 0);
                missingNoMateTable.store_history_no_mate(noMateRoot->key(), BLACK, 3, 11, 22, 1);
                const auto allChecks = generate_check_moves(*noMateRoot);
                bool seededAll = !allChecks.moves.empty();
                std::size_t seededChecks = 0;
                for (const auto check : allChecks.moves) {
                    noMateRoot->do_move(check);
                    const auto defenderKey = noMateRoot->key();
                    const auto defenses = generate_escape_moves(*noMateRoot);
                    bool seeded = false;
                    for (const auto defense : defenses.moves) {
                        noMateRoot->do_move(defense);
                        const auto nextChecks = generate_check_moves(*noMateRoot);
                        if (nextChecks.moves.empty()) {
                            noMateTable.store_no_checks(noMateRoot->key(), BLACK, nextChecks.has_pawn_checkmate);
                            if (seededChecks == 0)
                                missingNoMateTable.store_no_checks(noMateRoot->key(), BLACK, nextChecks.has_pawn_checkmate);
                            seeded = true;
                        }
                        noMateRoot->undo_move(defense);
                        if (seeded) {
                            noMateTable.store(defenderKey, BLACK, defense);
                            if (seededChecks == 0) missingNoMateTable.store(defenderKey, BLACK, defense);
                            break;
                        }
                    }
                    noMateRoot->undo_move(check);
                    seededAll &= seeded;
                    ++seededChecks;
                }
                noMateConfig.position_history_plies = 4;
                noMateTarget.set_config(noMateConfig);
                noMateTarget.set_shared_mate_table(&noMateTable);
                noMateMissing.set_config(noMateConfig);
                noMateMissing.set_shared_mate_table(&missingNoMateTable);
                const auto noMateReused = noMateTarget.mate_dfpn(*noMateCycled);
                const auto incompleteRefutation = noMateMissing.mate_dfpn(*noMateCycled);
                bool fallbackBudget = true;
                for (u64 budget = 1; budget <= 12; ++budget) {
                    HistoryGpsSolver limited;
                    limited.alloc(1);
                    auto config = noMateConfig; config.max_nodes = budget;
                    limited.set_config(config);
                    limited.set_shared_mate_table(&missingNoMateTable);
                    const auto result = limited.mate_dfpn(*noMateCycled);
                    fallbackBudget &= result != Move::null() && limited.get_nodes_searched() <= budget;
                }
                tester.test("GPS failed shared verification and fallback share node budget", fallbackBudget);
                {
                    auto parallelRoot = std::make_unique<Position>();
                    const bool validRoot = !parallelRoot->set(
                        "9/1r6l/3pk2g1/1+bP1nN1g1/5p1pp/KP7/1G7/4s4/1+l5RL w BG2S2NLPs11p 138").has_value();
                    const auto checks = generate_check_moves(*parallelRoot);
                    SharedMateTable hints(65536);
                    if (!checks.moves.empty()) hints.store(parallelRoot->key(), parallelRoot->side_to_move(), checks.moves[0]);
                    HistoryGpsSolver solver;
                    solver.alloc(8);
                    Mate::Dfpn::MateConfig config;
                    config.max_nodes = 600;
                    config.max_depth = 19;
                    config.need_pv = false;
                    config.history = Mate::Dfpn::MateHistoryPolicy::FromRoot;
                    solver.set_config(config);
                    solver.set_shared_mate_table(&hints);
                    std::atomic<unsigned> workers{0};
                    solver.set_parallel_executor(4, [&](std::size_t count, const HistoryGpsSolver::ParallelTask& task) {
                        std::vector<std::thread> threads;
                        for (std::size_t i = 0; i < count; ++i)
                            threads.emplace_back([&, i] { workers.fetch_add(1, std::memory_order_relaxed); task(i); });
                        for (auto& thread : threads) thread.join();
                    });
                    const auto first = validRoot && !checks.moves.empty() ? solver.mate_dfpn(*parallelRoot) : Move::win();
                    const auto firstNodes = solver.get_nodes_searched();
                    const auto firstWorkers = workers.load(std::memory_order_relaxed);
                    solver.dfpn_stop(true);
                    const auto stopped = solver.mate_dfpn(*parallelRoot);
                    const auto stoppedNodes = solver.get_nodes_searched();
                    solver.dfpn_stop(false);
                    const auto resumed = solver.mate_dfpn(*parallelRoot);
                    tester.test("GPS shared verification budget survives parallel start and stop/restart",
                                validRoot && !checks.moves.empty() && first == Move::none() && firstNodes == 600
                                && firstWorkers == 4 && stopped == Move::none() && stoppedNodes == 0
                                && resumed == Move::none() && solver.get_nodes_searched() <= 600
                                && workers.load(std::memory_order_relaxed) >= 8);
                }
                tester.test("GPS verifies unbounded no mate under a different history",
                            noMateValid && noMateCycled->key() == noMateRoot->key() && allChecks.moves.size() > 1
                                && seededAll && sourceHint && noMateFirst == Move::none()
                                && noMateReused == Move::null() && noMateTarget.get_nodes_searched() > 0);
                tester.test("GPS searches if a shared refutation omits a checking move",
                            incompleteRefutation != Move::null() && noMateMissing.get_nodes_searched() > 0);
                if (!allChecks.moves.empty()) {
                    noMateRoot->do_move(allChecks.moves.front());
                    noMateTable.store(noMateRoot->key(), BLACK, Move(1));
                    noMateRoot->undo_move(allChecks.moves.front());
                }
                const auto exactHistoryProof = noMateTarget.mate_dfpn(*noMateCycled);
                tester.test("GPS reuses verified unbounded refutation for the same history",
                            noMateReused == Move::null() && exactHistoryProof == Move::null()
                                && noMateTarget.get_nodes_searched() == 0);
                HistoryGpsSolver differentHistoryProof;
                differentHistoryProof.alloc(1);
                auto differentHistoryConfig = noMateConfig;
                differentHistoryConfig.position_history_plies = 0;
                differentHistoryProof.set_config(differentHistoryConfig);
                differentHistoryProof.set_shared_mate_table(&noMateTable);
                tester.test("GPS does not reuse unbounded refutation with different history",
                            differentHistoryProof.mate_dfpn(*noMateRoot) != Move::null()
                                && differentHistoryProof.get_nodes_searched() > 0);
                HistoryGpsSolver noMateLimited;
                noMateLimited.alloc(1);
                noMateLimited.set_shared_mate_table(&noMateTable);
                noMateConfig.max_depth = 1;
                noMateLimited.set_config(noMateConfig);
                const bool noMateDepthLimit = noMateLimited.mate_dfpn(*noMateCycled) == Move::none();
                noMateConfig.max_depth = 3;
                noMateConfig.max_nodes = 1;
                noMateLimited.set_config(noMateConfig);
                const bool noMateNodeLimit = noMateLimited.mate_dfpn(*noMateCycled) == Move::none()
                    && noMateLimited.get_nodes_searched() <= 1;
                tester.test("GPS shared unbounded refutation respects depth and node limits",
                            noMateDepthLimit && noMateNodeLimit);
                const std::string ancestorSfen = "9/1K7/3r5/9/8k/9/6G2/9/5g3 b - 1";
                auto ancestor = std::make_unique<Position>();
                bool ancestorValid = !ancestor->set(ancestorSfen).has_value();
                SharedMateTable ancestorTable(65536);
                HistoryGpsSolver ancestorSolver, childProofSolver;
                ancestorSolver.alloc(8);
                childProofSolver.alloc(8);
                Mate::Dfpn::MateConfig ancestorConfig;
                ancestorConfig.max_nodes = 100000;
                ancestorConfig.max_depth = 5;
                ancestorConfig.need_pv = false;
                ancestorConfig.history = Mate::Dfpn::MateHistoryPolicy::IncludePrior;
                ancestorConfig.position_history_plies = 0;
                ancestorSolver.set_config(ancestorConfig);
                ancestorSolver.set_shared_mate_table(&ancestorTable);
                const bool ancestorInitiallyUnknown = !ancestorTable.has_no_mate_hint(ancestor->key(), BLACK);
                const auto ancestorCheck = USIEngine::to_move(*ancestor, "3g2f");
                ancestorValid &= ancestorCheck.is_ok() && ancestor->pseudo_legal(ancestorCheck, true)
                    && ancestor->legal(ancestorCheck) && ancestor->gives_check(ancestorCheck);
                if (ancestorValid) ancestor->do_move(ancestorCheck);
                const auto ancestorDefense = ancestorValid ? USIEngine::to_move(*ancestor, "1e2d") : Move::none();
                ancestorValid &= ancestorDefense.is_ok() && ancestor->pseudo_legal(ancestorDefense, true)
                    && ancestor->legal(ancestorDefense);
                if (ancestorValid) {
                    ancestor->do_move(ancestorDefense);
                }
                auto childConfig = ancestorConfig;
                childConfig.max_depth = 3;
                childConfig.position_history_plies = 2;
                childProofSolver.set_config(childConfig);
                childProofSolver.set_shared_mate_table(&ancestorTable);
                auto childProof = ancestorValid ? childProofSolver.mate_dfpn(*ancestor) : Move::none();
                if (ancestorValid && childProof != Move::null()) {
                    // 候補は合法手生成で組み立て、検証側が全枝を照合する。
                    ancestorTable.store_history_no_mate(ancestor->key(), BLACK, 3, 11, 22, 1);
                    const auto childChecks = generate_check_moves(*ancestor);
                    for (const auto check : childChecks.moves) {
                        ancestor->do_move(check);
                        const auto defenderKey = ancestor->key();
                        const auto defenses = generate_escape_moves(*ancestor);
                        for (const auto defense : defenses.moves) {
                            ancestor->do_move(defense);
                            const auto nextChecks = generate_check_moves(*ancestor);
                            const bool terminal = nextChecks.moves.empty();
                            if (terminal)
                                ancestorTable.store_no_checks(ancestor->key(), BLACK, nextChecks.has_pawn_checkmate);
                            ancestor->undo_move(defense);
                            if (terminal) {
                                ancestorTable.store(defenderKey, BLACK, defense);
                                break;
                            }
                        }
                        ancestor->undo_move(check);
                    }
                    childProof = childProofSolver.mate_dfpn(*ancestor);
                }
                const bool childPredecessorHint = ancestorValid && childProof == Move::null()
                    && ancestorTable.store_predecessor_hint(*ancestor, ancestorDefense);
                if (ancestorValid) {
                    ancestor->undo_move(ancestorDefense);
                    ancestor->undo_move(ancestorCheck);
                }
                const auto ancestorProof = ancestorValid ? ancestorSolver.mate_dfpn(*ancestor) : Move::none();
                const bool sharedAncestor = ancestorValid && ancestorInitiallyUnknown
                    && childProof == Move::null() && childPredecessorHint && ancestorProof == Move::null()
                    && ancestorSolver.get_nodes_searched() > 0;
                ancestorConfig.max_depth = 3;
                ancestorSolver.set_config(ancestorConfig);
                const auto shallowAncestor = ancestorValid ? ancestorSolver.mate_dfpn(*ancestor) : Move::win();
                ancestorConfig.max_depth = 5;
                ancestorConfig.max_nodes = 1;
                ancestorSolver.set_config(ancestorConfig);
                const auto lowBudgetAncestor = ancestorValid ? ancestorSolver.mate_dfpn(*ancestor) : Move::win();
                auto otherAncestor = std::make_unique<Position>();
                bool otherValid = !otherAncestor->set(ancestorSfen).has_value();
                for (const char* text : {"3g3f", "4i4h", "3f3g", "4h4i"}) {
                    const auto move = USIEngine::to_move(*otherAncestor, text);
                    if (!move.is_ok() || !otherAncestor->pseudo_legal(move, true) || !otherAncestor->legal(move)) {
                        otherValid = false;
                        break;
                    }
                    otherAncestor->do_move(move);
                }
                HistoryGpsSolver otherAncestorSolver;
                otherAncestorSolver.alloc(8);
                ancestorConfig.max_nodes = 100000;
                ancestorConfig.position_history_plies = 4;
                otherAncestorSolver.set_config(ancestorConfig);
                otherAncestorSolver.set_shared_mate_table(&ancestorTable);
                std::vector<ExactHistoryPosition> otherTrace;
                for (int distance = 4; distance > 0 && otherValid; --distance) {
                    HASH_KEY key;
                    bool checked = false;
                    otherValid &= otherAncestor->mate_history_key_and_check(distance, key, checked);
                    if (otherValid)
                        otherTrace.emplace_back(key, (distance & 1) ? ~otherAncestor->side_to_move()
                                                                     : otherAncestor->side_to_move(), checked);
                }
                if (otherValid) otherTrace.emplace_back(*otherAncestor);
                const auto otherDigest = HistorySearchContext::digest_of(otherTrace);
                const bool otherNotCached = otherValid && !ancestorTable.probe_proven_no_mate(
                    otherAncestor->key(), BLACK, false, 5, 100000,
                    otherDigest.first, otherDigest.second, otherTrace.size());
                bool otherChildNotCached = false;
                if (otherValid) {
                    otherAncestor->do_move(ancestorCheck);
                    ancestorTable.store(otherAncestor->key(), BLACK, ancestorDefense);
                    otherAncestor->do_move(ancestorDefense);
                    std::vector<ExactHistoryPosition> childTrace;
                    for (int distance = 6; distance > 0 && otherValid; --distance) {
                        HASH_KEY key;
                        bool checked = false;
                        otherValid &= otherAncestor->mate_history_key_and_check(distance, key, checked);
                        if (otherValid)
                            childTrace.emplace_back(key, (distance & 1) ? ~otherAncestor->side_to_move()
                                                                         : otherAncestor->side_to_move(), checked);
                    }
                    if (otherValid) childTrace.emplace_back(*otherAncestor);
                    const auto childDigest = HistorySearchContext::digest_of(childTrace);
                    otherChildNotCached = otherValid && !ancestorTable.probe_proven_no_mate(
                        otherAncestor->key(), BLACK, false, 3, 100000,
                        childDigest.first, childDigest.second, childTrace.size());
                    otherAncestor->undo_move(ancestorDefense);
                    otherAncestor->undo_move(ancestorCheck);
                }
                const auto otherAncestorResult = otherValid ? otherAncestorSolver.mate_dfpn(*otherAncestor) : Move::win();
                tester.test("GPS ancestor fixture legal", ancestorValid);
                tester.test("GPS ancestor starts without a no-mate candidate", ancestorInitiallyUnknown);
                tester.test("GPS child unbounded proof exists", childProof == Move::null());
                tester.test("GPS ancestor unbounded proof exists", ancestorProof == Move::null());
                tester.test("GPS ancestor depth cap enforced", shallowAncestor != Move::null());
                tester.test("GPS ancestor predecessor hint present", childPredecessorHint);
                tester.test("GPS ancestor direct proof reused", sharedAncestor);
                tester.test("GPS ancestor low budget is unknown", lowBudgetAncestor == Move::none());
                tester.test("GPS ancestor alternative history legal", otherValid && otherAncestor->key() == ancestor->key());
                tester.test("GPS ancestor alternative history does not reuse exact proof", otherNotCached
                            && otherAncestorResult != Move::win());
                tester.test("GPS revalidates the child refutation for a different history",
                            otherNotCached && otherChildNotCached && otherAncestorResult == Move::null()
                                && otherAncestorSolver.get_nodes_searched() > 0);
                auto limitedOtherConfig = ancestorConfig;
                limitedOtherConfig.max_depth = 3;
                otherAncestorSolver.set_config(limitedOtherConfig);
                const bool otherShallow = otherAncestorSolver.mate_dfpn(*otherAncestor) != Move::null();
                limitedOtherConfig.max_depth = 5;
                limitedOtherConfig.max_nodes = 1;
                otherAncestorSolver.set_config(limitedOtherConfig);
                const bool otherNodeLimit = otherAncestorSolver.mate_dfpn(*otherAncestor) != Move::null()
                    && otherAncestorSolver.get_nodes_searched() <= 1;
                tester.test("GPS revalidated child proof respects parent limits", otherShallow && otherNodeLimit);
                bool missingChildBranch = otherValid;
                if (missingChildBranch) {
                    // 親と子の保存済み証明を外し、子の王手一枝だけ候補応手を無効化する。
                    ancestorTable.store_history_no_mate(otherAncestor->key(), BLACK, 5, 901, 902, 1);
                    otherAncestor->do_move(ancestorCheck);
                    ancestorTable.store(otherAncestor->key(), BLACK, ancestorDefense);
                    otherAncestor->do_move(ancestorDefense);
                    ancestorTable.store_history_no_mate(otherAncestor->key(), BLACK, 3, 903, 904, 1);
                    const auto missingChecks = generate_check_moves(*otherAncestor);
                    missingChildBranch = !missingChecks.moves.empty();
                    if (missingChildBranch) {
                        otherAncestor->do_move(missingChecks.moves[0]);
                        ancestorTable.store(otherAncestor->key(), BLACK, Move(1));
                        otherAncestor->undo_move(missingChecks.moves[0]);
                    }
                    otherAncestor->undo_move(ancestorDefense);
                    otherAncestor->undo_move(ancestorCheck);
                }
                HistoryGpsSolver missingChildSolver;
                missingChildSolver.alloc(8);
                missingChildSolver.set_config(ancestorConfig);
                missingChildSolver.set_shared_mate_table(&ancestorTable);
                const auto missingChildResult = missingChildBranch ? missingChildSolver.mate_dfpn(*otherAncestor)
                                                                    : Move::win();
                tester.test("GPS searches if a revalidated child lacks an escape proof",
                            missingChildBranch && missingChildResult != Move::null()
                                && missingChildSolver.get_nodes_searched() > 0);
                tester.test("GPS propagates a proven child no-mate to the prior leaf",
                            sharedAncestor && shallowAncestor != Move::null() && lowBudgetAncestor == Move::none()
                                && otherValid && otherAncestor->key() == ancestor->key()
                                && otherNotCached && otherAncestorResult != Move::win());
                auto pawnRoot = std::make_unique<Position>();
                const bool pawnValid = !pawnRoot->set("4k4/9/9/9/9/9/9/9/4K4 b P 1").has_value();
                const auto pawnHint = USIEngine::to_move(*pawnRoot, "P*5b");
                SharedMateTable pawnTable(4096);
                pawnTable.store(pawnRoot->key(), BLACK, pawnHint);
                pawnRoot->do_move(pawnHint);
                // 不正な終端情報を注入しても、歩打ちを1手詰めとして使わない。
                pawnTable.store_no_escapes(pawnRoot->key(), BLACK);
                pawnRoot->undo_move(pawnHint);
                HistoryGpsSolver pawnSolver;
                pawnSolver.alloc(1);
                Mate::Dfpn::MateConfig pawnConfig;
                pawnConfig.max_depth = 1;
                pawnConfig.max_nodes = 100;
                pawnConfig.need_pv = false;
                pawnConfig.history = Mate::Dfpn::MateHistoryPolicy::FromRoot;
                pawnSolver.set_config(pawnConfig);
                pawnSolver.set_shared_mate_table(&pawnTable);
                tester.test("GPS shared one-ply shortcut rejects pawn drop", pawnValid && pawnHint.is_ok()
                            && pawnSolver.mate_dfpn(*pawnRoot) != pawnHint);
                auto continuation = std::make_unique<Position>();
                const bool continuationValid = !continuation->set(
                    "+B+R5n1/5gk2/p1pps1gp1/4ppnsK/6pP1/1PPSP3L/PR1P1PP2/6S2/L2G1G3 w B2N2LP2p 1").has_value();
                SharedMateTable continuationTable(65536);
                HistoryGpsSolver parentSolver, leafSolver;
                parentSolver.alloc(8);
                leafSolver.alloc(8);
                Mate::Dfpn::MateConfig continuationConfig;
                continuationConfig.max_nodes = 100000;
                continuationConfig.max_depth = 3;
                continuationConfig.history = Mate::Dfpn::MateHistoryPolicy::IncludePrior;
                continuationConfig.position_history_plies = 0;
                parentSolver.set_config(continuationConfig);
                parentSolver.set_shared_mate_table(&continuationTable);
                const auto parentMove = parentSolver.mate_dfpn(*continuation);
                const auto parentLine = parentSolver.get_pv();
                auto forcedRoot = std::make_unique<Position>();
                auto cycledRoot = std::make_unique<Position>();
                const std::string forcedSfen = "l3k3l/4g1G2/p1npsp+P1p/4p3g/2p3K1B/P1P1P2GP/4+n+rP2/9/L+p3+ns1L w rb2sn5p 136";
                bool cycledValid = !cycledRoot->set(forcedSfen).has_value() && !forcedRoot->set(forcedSfen).has_value();
                for (const char* text : {"5c6b", "3b3a", "6b5c", "3a3b"}) {
                    const auto move = USIEngine::to_move(*cycledRoot, text);
                    if (!move.is_ok() || !cycledRoot->pseudo_legal(move, true) || !cycledRoot->legal(move)) {
                        cycledValid = false;
                        break;
                    }
                    cycledRoot->do_move(move);
                }
                HistoryGpsSolver cycledSolver;
                HistoryGpsSolver forcedSolver;
                cycledSolver.alloc(8);
                forcedSolver.alloc(8);
                SharedMateTable forcedTable(65536);
                forcedSolver.set_config(continuationConfig);
                forcedSolver.set_shared_mate_table(&forcedTable);
                const auto forcedMove = forcedSolver.mate_dfpn(*forcedRoot);
                const auto forcedLine = forcedSolver.get_pv();
                bool oneDefense = false;
                if (forcedLine.size() == 3) {
                    forcedRoot->do_move(forcedLine[0]);
                    oneDefense = generate_escape_moves(*forcedRoot).moves.size() == 1;
                    forcedRoot->undo_move(forcedLine[0]);
                }
                auto cycledConfig = continuationConfig;
                cycledConfig.position_history_plies = 4;
                cycledConfig.need_pv = false;
                cycledSolver.set_config(cycledConfig);
                cycledSolver.set_shared_mate_table(&forcedTable);
                bool verificationBudget = true;
                for (u64 budget = 1; budget <= 8; ++budget) {
                    SharedMateTable budgetTable(65536);
                    HistoryGpsSolver seedSolver, budgetSolver;
                    seedSolver.alloc(1); budgetSolver.alloc(1);
                    seedSolver.set_config(continuationConfig);
                    seedSolver.set_shared_mate_table(&budgetTable);
                    const auto seeded = seedSolver.mate_dfpn(*forcedRoot);
                    auto budgetConfig = cycledConfig; budgetConfig.max_nodes = budget;
                    budgetSolver.set_config(budgetConfig);
                    budgetSolver.set_shared_mate_table(&budgetTable);
                    const auto result = budgetSolver.mate_dfpn(*cycledRoot);
                    verificationBudget &= seeded == forcedMove && (result == Move::none() || result == forcedMove)
                        && budgetSolver.get_nodes_searched() <= budget
                        && (budget > 1 || (result == Move::none() && budgetSolver.get_nodes_searched() == 1));
                }
                tester.test("GPS shared mate verification charges and respects small node budgets", verificationBudget);
                const auto cycledMove = cycledSolver.mate_dfpn(*cycledRoot);
                tester.test("GPS verifies forced three-ply mate under a different history",
                            cycledValid && cycledRoot->key() == forcedRoot->key() && forcedLine.size() == 3
                                && oneDefense && cycledMove == forcedMove && cycledSolver.get_nodes_searched() > 0);
                HistoryGpsSolver limitedSharedSolver;
                limitedSharedSolver.alloc(1);
                auto limitedSharedConfig = cycledConfig;
                limitedSharedConfig.max_depth = 1;
                limitedSharedSolver.set_config(limitedSharedConfig);
                limitedSharedSolver.set_shared_mate_table(&forcedTable);
                const bool depthRespected = limitedSharedSolver.mate_dfpn(*cycledRoot) == Move::none();
                limitedSharedConfig.max_depth = 3;
                limitedSharedConfig.max_nodes = 1;
                limitedSharedSolver.set_config(limitedSharedConfig);
                const bool nodesRespected = limitedSharedSolver.mate_dfpn(*cycledRoot) == Move::none()
                    && limitedSharedSolver.get_nodes_searched() <= 1;
                tester.test("GPS shared three-ply verification respects depth and node limits",
                            depthRespected && nodesRespected);
                auto branchedRoot = std::make_unique<Position>();
                bool branchedValid = !branchedRoot->set(
                    "+B+R5n1/5gk2/p1pps1gp1/4ppnsK/6pP1/1PPSP3L/PR1P1PP2/6S2/L2G1G3 w B2N2LP2p 1").has_value();
                for (const char* text : {"5c6b", "6f7e", "6b5c", "7e6f"}) {
                    const auto move = USIEngine::to_move(*branchedRoot, text);
                    if (!move.is_ok() || !branchedRoot->pseudo_legal(move, true) || !branchedRoot->legal(move)) {
                        branchedValid = false;
                        break;
                    }
                    branchedRoot->do_move(move);
                }
                bool multipleDefenses = false;
                if (branchedValid && parentLine.size() == 3) {
                    branchedRoot->do_move(parentLine[0]);
                    multipleDefenses = generate_escape_moves(*branchedRoot).moves.size() > 1;
                    branchedRoot->undo_move(parentLine[0]);
                }
                HistoryGpsSolver branchedSolver;
                HistoryGpsSolver branchedParent;
                branchedSolver.alloc(8);
                branchedParent.alloc(8);
                SharedMateTable branchedTable(65536);
                branchedParent.set_config(continuationConfig);
                branchedParent.set_shared_mate_table(&branchedTable);
                branchedParent.mate_dfpn(*continuation);
                branchedSolver.set_config(cycledConfig);
                branchedSolver.set_shared_mate_table(&branchedTable);
                const auto branchedMove = branchedSolver.mate_dfpn(*branchedRoot);
                tester.test("GPS verifies every defense when reusing three-ply mate",
                            branchedValid && multipleDefenses && branchedMove.is_ok()
                                && branchedSolver.get_nodes_searched() > 0);
                if (branchedValid && multipleDefenses) {
                    branchedRoot->do_move(parentLine[0]);
                    const auto escapes = generate_escape_moves(*branchedRoot);
                    branchedRoot->do_move(escapes.moves[0]);
                    branchedTable.store(branchedRoot->key(), branchedRoot->side_to_move(), Move(1));
                    branchedRoot->undo_move(escapes.moves[0]);
                    branchedRoot->undo_move(parentLine[0]);
                }
                const auto afterMissing = branchedSolver.mate_dfpn(*branchedRoot);
                tester.test("GPS searches when a defense has no usable shared proof",
                            branchedValid && multipleDefenses && afterMissing.is_ok()
                                && branchedSolver.get_nodes_searched() > 0);
                bool continuationHit = continuationValid && parentMove.is_ok() && parentLine.size() == 3;
                if (continuationHit) {
                    continuation->do_move(parentLine[0]);
                    continuation->do_move(parentLine[1]);
                    continuationConfig.max_depth = 1;
                    continuationConfig.position_history_plies = 2;
                    continuationConfig.need_pv = false;
                    leafSolver.set_config(continuationConfig);
                    leafSolver.set_shared_mate_table(&continuationTable);
                    const auto leafMove = leafSolver.mate_dfpn(*continuation);
                    continuationHit = leafMove == parentLine[2] && leafSolver.get_nodes_searched() == 0;
                    auto freshLeaf = std::make_unique<Position>();
                    const bool freshValid = !freshLeaf->set(continuation->sfen()).has_value();
                    continuationTable.store(freshLeaf->key(), freshLeaf->side_to_move(), Move(1));
                    continuationConfig.position_history_plies = 0;
                    leafSolver.set_config(continuationConfig);
                    const auto freshMove = leafSolver.mate_dfpn(*freshLeaf);
                    continuationHit &= freshValid && freshLeaf->key() == continuation->key()
                        && freshMove.is_ok() && leafSolver.get_nodes_searched() > 0;
                }
                tester.test("GPS shares an internal proof with a later leaf root", continuationHit);
                SharedMateTable refutationTable(65536);
                HistoryGpsSolver refutationParent, refutationLeaf;
                refutationParent.alloc(8);
                refutationLeaf.alloc(8);
                Mate::Dfpn::MateConfig refutationConfig;
                refutationConfig.max_nodes = 100000;
                refutationConfig.max_depth = 3;
                refutationConfig.need_pv = false;
                refutationConfig.history = Mate::Dfpn::MateHistoryPolicy::IncludePrior;
                refutationConfig.position_history_plies = 0;
                refutationParent.set_config(refutationConfig);
                refutationParent.set_shared_mate_table(&refutationTable);
                const auto parentRefutation = refutationParent.mate_dfpn(*boundedRoot);
                bool refutationHit = false;
                bool sharedDefense = false;
                const auto checkingMoves = generate_check_moves(*boundedRoot);
                std::vector<ExactHistoryPosition> refutationTrace;
                refutationTrace.emplace_back(*boundedRoot);
                for (Move check : checkingMoves.moves) {
                    boundedRoot->do_move(check);
                    refutationTrace.emplace_back(*boundedRoot);
                    const auto escapes = generate_escape_moves(*boundedRoot);
                    const auto defenseHint = refutationTable.probe(boundedRoot->key(), BLACK);
                    sharedDefense |= defenseHint.is_ok()
                        && std::find(escapes.moves.begin(), escapes.moves.end(), defenseHint) != escapes.moves.end()
                        && refutationTable.probe(boundedRoot->key(), WHITE) == Move::none();
                    for (Move escape : escapes.moves) {
                        boundedRoot->do_move(escape);
                        refutationTrace.emplace_back(*boundedRoot);
                        const auto digest = HistorySearchContext::digest_of(refutationTrace);
                        if (refutationTable.probe_history_no_mate(boundedRoot->key(), boundedRoot->side_to_move(),
                                                                  1, digest.first, digest.second, refutationTrace.size(), true)) {
                            refutationConfig.max_depth = 1;
                            refutationConfig.position_history_plies = 2;
                            refutationLeaf.set_config(refutationConfig);
                            refutationLeaf.set_shared_mate_table(&refutationTable);
                            refutationHit = refutationLeaf.mate_dfpn(*boundedRoot) == Move::none()
                                && refutationLeaf.get_nodes_searched() == 0;
                        }
                        refutationTrace.pop_back();
                        boundedRoot->undo_move(escape);
                        if (refutationHit) break;
                    }
                    refutationTrace.pop_back();
                    boundedRoot->undo_move(check);
                    if (refutationHit) break;
                }
                tester.test("GPS shares an internal bounded refutation with a later leaf root",
                            parentRefutation == Move::none() && refutationHit);
                {
                    SharedMateTable isolated(64);
                    const auto k = boundedRoot->key();
                    const auto legalHint = checkingMoves.moves.empty() ? Move::none() : checkingMoves.moves.front();
                    isolated.store(k, BLACK, legalHint);
                    isolated.store_no_checks(k, BLACK, false);
                    isolated.store_root_no_mate(k, BLACK, 5);
                    const bool fourOnly = isolated.probe_root_no_mate(k, BLACK, 5)
                        && !isolated.probe_root_no_mate(k, BLACK, 5, true);
                    isolated.store_root_no_mate(k, BLACK, 3, true);
                    const bool twoOnly = isolated.probe_root_no_mate(k, BLACK, 3, true)
                        && !isolated.probe_root_no_mate(k, BLACK, 3)
                        && isolated.probe(k, BLACK) == legalHint && isolated.probe_no_checks(k, BLACK) == 0;
                    isolated.store_root_no_mate(k, BLACK, 2);
                    const bool switchedBack = isolated.probe_root_no_mate(k, BLACK, 2)
                        && !isolated.probe_root_no_mate(k, BLACK, 2, true);
                    tester.test("GPS shared proof cache isolates repetition policies", fourOnly && twoOnly && switchedBack);
                    isolated.store_history_mate(k, BLACK, 3, 11, 17, 2, legalHint, true);
                    const bool matePolicy = isolated.probe_history_mate(k, BLACK, 3, 11, 17, 2, true) == legalHint
                        && !isolated.probe_history_mate(k, BLACK, 3, 11, 17, 2).is_ok();
                    isolated.store_history_no_mate(k, BLACK, 4, 11, 17, 2);
                    const bool historyPolicy = isolated.probe_history_no_mate(k, BLACK, 4, 11, 17, 2)
                        && !isolated.probe_history_no_mate(k, BLACK, 4, 11, 17, 2, true)
                        && !isolated.probe_history_mate(k, BLACK, 3, 11, 17, 2, true).is_ok();
                    isolated.store_proven_no_mate(k, BLACK, true, 8, 4, 0, 0, 0, true);
                    const bool provenPolicy = isolated.probe_proven_no_mate(k, BLACK, true, 4, 8, 0, 0, 0, nullptr, true) == 8
                        && !isolated.probe_proven_no_mate(k, BLACK, true, 4, 8, 0, 0, 0);
                    tester.test("GPS history and proven caches isolate repetition policies", matePolicy && historyPolicy && provenPolicy);
#if !defined(__EMSCRIPTEN__)
                    SharedMateTable concurrent(64);
                    concurrent.store(k, BLACK, legalHint);
                    concurrent.store_no_checks(k, BLACK, false);
                    std::atomic<bool> begin{false}, noCrossPolicy{legalHint.is_ok()};
                    std::thread fourWriter([&] {
                        while (!begin.load(std::memory_order_acquire)) std::this_thread::yield();
                        for (int i = 0; i < 2000; ++i) {
                            concurrent.store_root_mate(k, BLACK, 5, legalHint);
                            if (concurrent.probe_root_mate(k, BLACK, 5, true).is_ok())
                                noCrossPolicy.store(false, std::memory_order_relaxed);
                        }
                    });
                    std::thread twoWriter([&] {
                        while (!begin.load(std::memory_order_acquire)) std::this_thread::yield();
                        for (int i = 0; i < 2000; ++i) {
                            concurrent.store_root_no_mate(k, BLACK, 5, true);
                            if (concurrent.probe_root_no_mate(k, BLACK, 5))
                                noCrossPolicy.store(false, std::memory_order_relaxed);
                        }
                    });
                    begin.store(true, std::memory_order_release);
                    fourWriter.join();
                    twoWriter.join();
                    tester.test("GPS concurrent shared proofs isolate repetition policies",
                                noCrossPolicy.load(std::memory_order_relaxed)
                                && concurrent.probe(k, BLACK) == legalHint && concurrent.probe_no_checks(k, BLACK) == 0);
#endif // !defined(__EMSCRIPTEN__)
                }
                {
                    HistoryGpsSolver usage;
                    const bool initiallyEmpty = usage.hashfull() == 0;
                    usage.alloc(1);
                    void* allocated = usage.arena_ ? usage.arena_->allocate(256 * 1024) : nullptr;
                    const int occupied = usage.hashfull();
                    if (allocated) usage.arena_->release(allocated);
                    const bool released = usage.hashfull() == 0;
                    usage.release();
                    tester.test("GPS hashfull reports current arena usage",
                                initiallyEmpty && allocated && occupied >= 250 && occupied <= 251
                                && released && usage.hashfull() == 0);
                }
                tester.test("GPS shares a legal defensive hint with the attacker key", sharedDefense);
                SharedMateTable defenseOrder(65536);
                bool seededDefense = false;
                HASH_KEY defenseKey{};
                for (Move check : checkingMoves.moves) {
                    boundedRoot->do_move(check);
                    const auto escapes = generate_escape_moves(*boundedRoot);
                    if (escapes.moves.size() > 1) {
                        defenseOrder.store(boundedRoot->key(), BLACK, escapes.moves.back());
                        defenseKey = boundedRoot->key();
                        seededDefense = true;
                    }
                    boundedRoot->undo_move(check);
                    if (seededDefense) break;
                }
                HistoryGpsSolver orderedDefense;
                orderedDefense.alloc(8);
                refutationConfig.max_depth = 3;
                refutationConfig.position_history_plies = 0;
                orderedDefense.set_config(refutationConfig);
                orderedDefense.set_shared_mate_table(&defenseOrder);
                const auto orderedResult = orderedDefense.mate_dfpn(*boundedRoot);
                tester.test("GPS defensive hint ordering preserves bounded refutation",
                            seededDefense && orderedResult == parentRefutation && orderedDefense.get_nodes_searched() > 0);
                SharedMateTable invalidDefenseOrder(65536);
                invalidDefenseOrder.store(defenseKey, BLACK, Move(1));
                HistoryGpsSolver invalidDefense;
                invalidDefense.alloc(8);
                invalidDefense.set_config(refutationConfig);
                invalidDefense.set_shared_mate_table(&invalidDefenseOrder);
                tester.test("GPS ignores an illegal defensive hint", seededDefense
                            && invalidDefense.mate_dfpn(*boundedRoot) == parentRefutation
                            && invalidDefense.get_nodes_searched() > 0);
                Mate::Dfpn::MateDfpnSolver wrapped(Mate::Dfpn::DfpnSolverType::GpsHistoryExperimental);
                wrapped.alloc(8);
                wrapped.set_config(config);
                const bool attached = wrapped.set_shared_mate_table(&hints);
                const auto wrappedMove = wrapped.mate_dfpn(*root);
                config.need_pv = false;
                wrapped.set_config(config);
                const auto firstMoveOnly = wrapped.mate_dfpn(*root);
                const bool shortResult = firstMoveOnly == normal && wrapped.get_pv().size() == 1;
                auto fourConfig = config;
                fourConfig.repetition = Mate::Dfpn::MateRepetitionPolicy::Fourfold;
                wrapped.set_config(fourConfig);
                const auto fourMove = wrapped.mate_dfpn(*root);
                auto twoConfig = config;
                twoConfig.repetition = Mate::Dfpn::MateRepetitionPolicy::Twofold;
                wrapped.set_config(twoConfig);
                const auto twoMove = wrapped.mate_dfpn(*root);
                auto invalidConfig = config;
                invalidConfig.repetition = static_cast<Mate::Dfpn::MateRepetitionPolicy>(99);
                wrapped.set_config(invalidConfig);
                const bool invalidRejected = wrapped.mate_dfpn(*root) == Move::none() && wrapped.config_error();
                tester.test("GPS common interface switches repetition policy safely",
                            wrapped.supports_repetition_policy(Mate::Dfpn::MateRepetitionPolicy::Twofold)
                            && wrapped.supports_repetition_policy(Mate::Dfpn::MateRepetitionPolicy::Fourfold)
                            && fourMove == normal && twoMove == normal && invalidRejected);
                config.need_pv = true;
                Mate::Dfpn::MateDfpnSolver legacy(Mate::Dfpn::DfpnSolverType::Node32bit);
                legacy.set_config(config);
                const bool legacyRejected = legacy.mate_dfpn(*root, 100) == Move::none()
                    && legacy.config_error() != nullptr;
                auto unsupportedRepetition = config;
                unsupportedRepetition.history = Mate::Dfpn::MateHistoryPolicy::Legacy;
                unsupportedRepetition.repetition = Mate::Dfpn::MateRepetitionPolicy::Fourfold;
                legacy.set_config(unsupportedRepetition);
                const bool repetitionRejected = legacy.mate_dfpn(*root, 100) == Move::none()
                    && legacy.config_error() != nullptr;
                tester.test("GPS explicit repetition policy rejects unsupported solver", repetitionRejected);
                Mate::Dfpn::MateDfpnSolver nodesOnly(Mate::Dfpn::DfpnSolverType::GpsHistoryExperimental);
                nodesOnly.alloc_by_nodes_limit(100);
                nodesOnly.set_config(config);
                const bool nodeAllocation = nodesOnly.mate_dfpn(*root) == normal;
                tester.test("GPS shared table and history policy through common solver interface",
                            attached && wrapped.supports_history_policy(Mate::Dfpn::MateHistoryPolicy::FromRoot)
                                && wrappedMove == normal && shortResult && nodeAllocation
                                && legacyRejected && !legacy.set_shared_mate_table(&hints)
                                && !legacy.supports_history_policy(Mate::Dfpn::MateHistoryPolicy::FromRoot)
                                && !legacy.supports_history_policy(Mate::Dfpn::MateHistoryPolicy::IncludePrior)
                                && legacy.supports_history_policy(Mate::Dfpn::MateHistoryPolicy::Legacy));
#if !defined(__EMSCRIPTEN__)
                std::atomic<bool> solversOk{true};
                std::vector<std::thread> solverThreads;
                for (int i = 0; i < 4; ++i)
                    solverThreads.emplace_back([&] {
                        Mate::Dfpn::MateDfpnSolver local(Mate::Dfpn::DfpnSolverType::GpsHistoryExperimental);
                        auto localRoot = std::make_unique<Position>();
                        if (!localRoot->copy_mate_root_from(*root, 19)) { solversOk.store(false); return; }
                        local.alloc_by_nodes_limit(100);
                        auto localConfig = config;
                        localConfig.need_pv = false;
                        local.set_config(localConfig);
                        if (!local.set_shared_mate_table(&hints)) { solversOk.store(false); return; }
                        for (int n = 0; n < 64; ++n) {
                            const auto found = local.mate_dfpn(*localRoot);
                            if (!found.is_ok() || !localRoot->legal(found) || !localRoot->gives_check(found))
                                solversOk.store(false);
                        }
                    });
                for (auto& t : solverThreads) t.join();
                tester.test("GPS independent solvers share a table concurrently", solversOk.load());
                SharedMateTable tinyShared(1, 1);
                std::atomic<bool> tinyOk{true};
                std::vector<std::thread> tinyThreads;
                for (int id = 0; id < 4; ++id)
                    tinyThreads.emplace_back([&, id] {
                        auto position = std::make_unique<Position>();
                        const bool mateCase = (id % 2) == 0;
                        const auto problem = mateCase ? sfen : "4k4/9/9/9/9/9/9/9/4K4 b - 1";
                        if (position->set(problem).has_value()) { tinyOk.store(false); return; }
                        Mate::Dfpn::MateDfpnSolver solver(Mate::Dfpn::DfpnSolverType::GpsHistoryExperimental);
                        solver.alloc_by_nodes_limit(100);
                        Mate::Dfpn::MateConfig localConfig;
                        localConfig.max_nodes = 100;
                        localConfig.max_depth = 1;
                        localConfig.need_pv = false;
                        localConfig.history = Mate::Dfpn::MateHistoryPolicy::FromRoot;
                        solver.set_config(localConfig);
                        if (!solver.set_shared_mate_table(&tinyShared)) { tinyOk.store(false); return; }
                        bool solvedMate = false;
                        for (int n = 0; n < 100; ++n) {
                            if (n % 10 == 0) {
                                solver.dfpn_stop(true);
                                if (solver.mate_dfpn(*position) != Move::none()) tinyOk.store(false);
                                solver.dfpn_stop(false);
                            }
                            const auto result = solver.mate_dfpn(*position);
                            if (mateCase) {
                                if (result == Move::null()) tinyOk.store(false);
                                if (result.is_ok()) {
                                    if (!position->pseudo_legal(result, true) || !position->legal(result)
                                        || !position->gives_check(result)) { tinyOk.store(false); continue; }
                                    position->do_move(result);
                                    const auto escapes = generate_escape_moves(*position);
                                    if (!escapes.in_check || !escapes.moves.empty()) tinyOk.store(false);
                                    position->undo_move(result);
                                    solvedMate = true;
                                }
                            } else if (result.is_ok()) tinyOk.store(false);
                        }
                        if (mateCase && !solvedMate) tinyOk.store(false);
                    });
                for (auto& t : tinyThreads) t.join();
                tester.test("GPS solvers tolerate concurrent shared-table collisions and stop/resume", tinyOk.load());
#endif
                adapter.set_shared_mate_table(nullptr);
                config.history = Mate::Dfpn::MateHistoryPolicy::IncludePrior;
                adapter.set_config(config);
                adapter.set_history(false, sfen, {}, true);
                adapter.set_validated_sfen_root(*root);
                adapter.dfpn_stop(true);
                const bool stopped = adapter.mate_dfpn(*root) == Move::none()
                    && adapter.get_nodes_searched() == 0 && adapter.get_pv().empty();
                adapter.dfpn_stop(false);
                const bool resumed = adapter.mate_dfpn(*root) == normal && adapter.get_pv() == normalPv;
                tester.test("GPS validated SFEN root preserves mismatch stop and replay behavior",
                            valid && normal.is_ok() && attackerKey && hintSearch && illegalHint && same && rejectedPly
                                && invalidated && fromRoot && rerootHint && stopped && resumed);
            }
            bool verifiedPreferFallback = false;
            for (const auto& caseSfen : {"6+Rnl/4pg3/p4S1kp/1pP1S1pp1/9/4L4/PPN1gPP1P/2K1S+r2L/L8 w 2BG2N2Pgs4p 110",
                                         "l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88"})
            {
                auto position = std::make_unique<Position>();
                if (position->set(caseSfen).has_value()) continue;
                HistoryProofSolver adapter;
                adapter.set_history(false, caseSfen, {}, true);
                Mate::Dfpn::MateConfig config;
                config.max_depth = 5;
                config.max_nodes = 1000000;
                config.goal = Mate::Dfpn::MateGoal::AnyMate;
                adapter.set_config(config);
                const auto first = adapter.mate_dfpn(*position);
                const auto firstNodes = adapter.get_nodes_searched();
                if (!first.is_ok() || !firstNodes) continue;
                config.max_nodes = firstNodes;
                config.goal = Mate::Dfpn::MateGoal::OptimalLine;
                adapter.set_config(config);
                const auto exact = adapter.mate_dfpn(*position);
                if (exact.is_ok()) continue;
                config.goal = Mate::Dfpn::MateGoal::PreferShort;
                adapter.set_config(config);
                const auto preferred = adapter.mate_dfpn(*position);
                verifiedPreferFallback = preferred.is_ok() && !adapter.get_pv().empty()
                                      && adapter.get_pv().front() == preferred
                                      && adapter.get_nodes_searched() <= firstNodes;
                if (verifiedPreferFallback) break;
            }
            tester.test("GPS mate config preserves proven move at prefer-short node limit", verifiedPreferFallback);
            {
                // 問題集由来のSFENから2手進めた15手詰め。最善性は別実装でも検証する。
                const std::string initial = "ln5+S+R/3rg4/3kbs+B2/pLplp1n2/1p1p3S1/PPN1P4/3+pg+pP+p1/6S2/5GKN1 w GL4P2p 126";
                auto position = std::make_unique<Position>();
                bool valid = !position->set(initial).has_value();
                std::vector<Move> moves;
                for (const auto token : {"2g1g", "L*1d"}) {
                    const auto move = USIEngine::to_move(*position, token);
                    if (!move.is_ok() || !position->pseudo_legal(move, true) || !position->legal(move)) {
                        valid = false;
                        break;
                    }
                    moves.push_back(move);
                    position->do_move(move);
                }
                const auto before = position->sfen();
                for (int mode : {0, 1, 2}) {
                    HistoryProofSolver proofAdapter;
                    HistoryDfpnSolver dfpnAdapter;
                    proofAdapter.set_guided(mode == 1);
                    proofAdapter.set_history(false, initial, moves, true);
                    dfpnAdapter.set_frontier_test(true);
                    dfpnAdapter.set_tree_node_limit(2000000);
                    dfpnAdapter.set_history(false, initial, moves, true);
                    Mate::Dfpn::MateDfpnSolverInterface& adapter = mode == 2
                        ? static_cast<Mate::Dfpn::MateDfpnSolverInterface&>(dfpnAdapter)
                        : static_cast<Mate::Dfpn::MateDfpnSolverInterface&>(proofAdapter);
                    adapter.alloc(8);
                    Mate::Dfpn::MateConfig config;
                    config.max_depth = 15;
                    config.max_nodes = 1000000;
                    config.goal = Mate::Dfpn::MateGoal::AnyMate;
                    adapter.set_config(config);
                    const auto first = adapter.mate_dfpn(*position);
                    const auto firstNodes = adapter.get_nodes_searched();
                    config.max_nodes = firstNodes;
                    config.goal = Mate::Dfpn::MateGoal::PreferShort;
                    adapter.set_config(config);
                    const auto preferred = adapter.mate_dfpn(*position);
                    const auto preferredPv = adapter.get_pv();
                    const auto preferredNodes = adapter.get_nodes_searched();
                    config.goal = Mate::Dfpn::MateGoal::OptimalLine;
                    adapter.set_config(config);
                    const auto limited = adapter.mate_dfpn(*position);
                    const bool limitedReason = adapter.incomplete_reason() != nullptr;
                    adapter.dfpn_stop(true);
                    const auto stopped = adapter.mate_dfpn(*position);
                    const bool stoppedClean = adapter.get_pv().empty() && adapter.get_nodes_searched() == 0;
                    adapter.dfpn_stop(false);
                    config.max_nodes = 1000000;
                    adapter.set_config(config);
                    const auto optimal = adapter.mate_dfpn(*position);
                    const auto optimalPv = adapter.get_pv();
                    tester.test(mode == 2 ? "GPS history dfpn 15-ply goals honor budget and stop"
                                : mode == 1 ? "GPS guided 15-ply goals honor budget and stop"
                                            : "GPS history 15-ply goals honor budget and stop",
                                valid && first.is_ok() && firstNodes > 1 && preferred == first
                                && !preferredPv.empty() && preferredPv.front() == first && preferredNodes <= firstNodes
                                && limited == Move::none() && limitedReason && stopped == Move::none() && stoppedClean
                                && optimal.is_ok() && optimalPv.size() == 15 && optimalPv.front() == optimal
                                && adapter.get_nodes_searched() <= config.max_nodes && position->sfen() == before);
                }
            }
#endif // defined(USE_MATE_DFPN)
            HistoryRecordTable historyRecords(1, trace.size());
            const HistoryRecordTable::Context recordContext{trace, BLACK, 5, historyPos->game_ply(), Move::none(), NO_PIECE};
            Record record(trace.back().black, trace.back().white);
            record.proof_disproof = ProofDisproof::checkmate();
            record.solved.set(65);
            const bool stored = historyRecords.store(recordContext, record);
            Record recovered;
            const bool found = historyRecords.probe(recordContext, recovered);
            recovered.solved.set(66);
            Record copied;
            const bool independent = historyRecords.probe(recordContext, copied) && copied.solved.test(65)
                                  && !copied.solved.test(66);
            const auto contextFor = [&](const std::vector<ExactHistoryPosition>& history) {
                return HistoryRecordTable::Context{history, BLACK, 5, historyPos->game_ply(), Move::none(), NO_PIECE};
            };
            Record untouched;
            untouched.proof_disproof = ProofDisproof::no_checkmate();
            const bool distinct = !historyRecords.probe(contextFor(freshContext), untouched)
                               && !historyRecords.probe(contextFor(differentPastCheck), untouched)
                               && !historyRecords.probe(contextFor(collidingPast), untouched)
                               && !historyRecords.probe(contextFor(differentHand), untouched)
                               && !historyRecords.probe(contextFor(differentOrder), untouched)
                               && untouched.proof_disproof == ProofDisproof::no_checkmate();
            auto attackContext = recordContext;
            attackContext.attacker = WHITE;
            const bool differentAttack = !historyRecords.probe(attackContext, untouched);
            auto depthContext = recordContext;
            depthContext.remaining = 4;
            const bool differentDepth = !historyRecords.probe(depthContext, untouched);
            auto plyContext = recordContext;
            plyContext.game_ply++;
            const bool differentPly = !historyRecords.probe(plyContext, untouched);
            auto moveContext = recordContext;
            moveContext.last_move = Move::null();
            const bool differentMove = !historyRecords.probe(moveContext, untouched);
            auto captureContext = recordContext;
            captureContext.captured = B_PAWN;
            const bool differentCapture = !historyRecords.probe(captureContext, untouched);
            auto loopRecord = record;
            loopRecord.proof_disproof = ProofDisproof::loop_detection();
            const bool refusedLoop = !historyRecords.store(recordContext, loopRecord);
            auto busyRecord = record;
            busyRecord.working_threads = 1;
            const bool refusedBusy = !historyRecords.store(recordContext, busyRecord);
            auto wrongStands = record;
            if (trace.back().black == HAND_ZERO) add_hand(wrongStands.stands[BLACK], PAWN);
            else wrongStands.stands[BLACK] = HAND_ZERO;
            const bool refusedHands = !historyRecords.store(recordContext, wrongStands);
            HistoryRecordTable noEntries(0, trace.size()), shortHistory(1, trace.size() - 1);
            const bool refusedLimits = !noEntries.store(recordContext, record) && !shortHistory.store(recordContext, record)
                                    && !historyRecords.probe(contextFor(emptyContext), untouched);
            const bool full = !historyRecords.store(contextFor(freshContext), record) && historyRecords.size() == 1;
            auto updatedRecord = record;
            updatedRecord.proof_disproof = ProofDisproof(2, 3);
            const bool updated = historyRecords.store(recordContext, updatedRecord) && historyRecords.size() == 1
                              && historyRecords.probe(recordContext, copied)
                              && copied.proof_disproof == updatedRecord.proof_disproof;
            historyRecords.clear();
            tester.test("GPS history record table isolates complete contexts and bounded records",
                        stored && found && independent && distinct && differentAttack && differentDepth
                        && differentPly && differentMove && differentCapture && refusedLoop && refusedBusy
                        && refusedHands && refusedLimits && full && updated
                        && historyRecords.size() == 0 && !historyRecords.probe(recordContext, copied));
            {
                // ダイジェストを使わない完全履歴の再索引付けも検査する。
                BoundedArena arena(2 * 1024 * 1024);
                BoundedHistoryRecordTable table(arena, 128, trace.size(), 1);
                bool ok = true;
                for (int i = 0; i < 64 && ok; ++i) {
                    auto ctx = recordContext; ctx.remaining = i;
                    Record value = record; value.node_count = i + 1;
                    ok = table.store(ctx, value);
                }
                for (int i = 0; i < 64 && ok; ++i) {
                    auto ctx = recordContext; ctx.remaining = i;
                    Record value;
                    ok = table.probe(ctx, value) && value.node_count == static_cast<unsigned>(i + 1);
                }
                tester.test("GPS full history survives dynamic reindex", ok && table.size() == 64);
            }
            {
                // 索引を拡張する領域がなくても、既存の記録を失わず検索できる。
                BoundedArena arena(8192);
                BoundedHistoryRecordTable table(arena, 128, trace.size(), 1);
                bool ok = true;
                for (int i = 0; i < 15 && ok; ++i) {
                    HistoryDigest digest{}; digest.first = i;
                    auto ctx = recordContext; ctx.digest = &digest;
                    Record value(trace.back().black, trace.back().white); value.node_count = i + 1;
                    ok = table.store(ctx, value);
                }
                const auto free = arena.capacity() - arena.used();
                void* filler = free > 512 ? arena.allocate(free - 480) : nullptr;
                ok = ok && filler;
                for (int i = 15; i < 16 && ok; ++i) {
                    HistoryDigest digest{}; digest.first = i;
                    auto ctx = recordContext; ctx.digest = &digest;
                    Record value(trace.back().black, trace.back().white); value.node_count = i + 1;
                    ok = table.store(ctx, value);
                }
                arena.release(filler);
                for (int i = 0; i < 16 && ok; ++i) {
                    HistoryDigest digest{}; digest.first = i;
                    auto ctx = recordContext; ctx.digest = &digest;
                    Record value;
                    ok = table.probe(ctx, value) && value.node_count == static_cast<unsigned>(i + 1);
                }
                tester.test("GPS index allocation failure preserves records", ok && table.size() == 16);
            }
            {
                // 全エントリを同じ区画へ入れ、段階的な再索引付け後に全件照合する。
                BoundedArena arena(2 * 1024 * 1024);
                ConcurrentHistoryRecordTable shared(arena, 4096, trace.size(), 1);
                bool ok = true;
                for (std::uint64_t i = 0; i < 1000 && ok; ++i) {
                    HistoryDigest digest{}; digest.first = (i << 13) ^ trace.size(); digest.second = 0;
                    auto ctx = recordContext; ctx.digest = &digest;
                    Record value = record; value.node_count = static_cast<std::uint32_t>(i + 1);
                    ok = shared.store(ctx, value);
                }
                for (std::uint64_t i = 0; i < 1000 && ok; ++i) {
                    HistoryDigest digest{}; digest.first = (i << 13) ^ trace.size(); digest.second = 0;
                    auto ctx = recordContext; ctx.digest = &digest;
                    Record value;
                    ok = shared.probe(ctx, value) && value.node_count == i + 1;
                }
                tester.test("GPS dynamic shard index preserves colliding records", ok && shared.size() == 1000);
            }
#if !defined(__EMSCRIPTEN__)
            {
                BoundedArena arena(4 * 1024 * 1024);
                ConcurrentHistoryRecordTable shared(arena, 4096, trace.size(), 1);
                std::atomic<bool> ok{true};
                std::vector<std::thread> threads;
                for (unsigned id = 0; id < 4; ++id) threads.emplace_back([&, id] {
                    for (unsigned i = 0; i < 512; ++i) {
                        const std::uint64_t n = id * 512 + i;
                        HistoryDigest digest{}; digest.first = (n << 13) ^ trace.size(); digest.second = 0;
                        auto ctx = recordContext; ctx.digest = &digest;
                        Record value = record, read; value.node_count = static_cast<std::uint32_t>(n + 1);
                        if (!shared.store(ctx, value) || !shared.probe(ctx, read) || read.node_count != n + 1)
                            ok.store(false, std::memory_order_relaxed);
                    }
                });
                for (auto& thread : threads) thread.join();
                tester.test("GPS concurrent dynamic shard reindex preserves records",
                            ok.load(std::memory_order_relaxed) && shared.size() == 2048);
            }
#endif
            {
                // Simulate workers saving snapshots in reverse order, both before
                // and after the table is moved into its parallel shards.
                BoundedArena arena(1024 * 1024);
                ConcurrentHistoryRecordTable shared(arena, 64, trace.size(), 8, false);
                HistoryDigest digest{};
                auto ctx = recordContext; ctx.digest = &digest;
                Record stale = record;
                stale.proof_disproof = ProofDisproof(1, 1);
                stale.need_full_width = 0;
                Record widened = stale;
                widened.need_full_width = 1;
                Record read;
                bool ok = shared.store(ctx, widened) && shared.store(ctx, stale)
                       && shared.probe(ctx, read) && read.need_full_width == 1;
                ok = ok && shared.activate_parallel();
                widened.need_full_width = 2;
                ok = ok && shared.store(ctx, widened) && shared.store(ctx, stale)
                   && shared.probe(ctx, read) && read.need_full_width == 2;
                tester.test("GPS concurrent record retains widened defense state", ok);
            }
#if !defined(__EMSCRIPTEN__)
            {
                // A worker saves an old partial snapshot after a second worker
                // has widened the node, and again after it has been finalized.
                BoundedArena arena(1024 * 1024);
                ConcurrentHistoryRecordTable shared(arena, 64, trace.size(), 8, false);
                HistoryDigest digest{};
                auto ctx = recordContext; ctx.digest = &digest;
                Record initial = record;
                initial.proof_disproof = ProofDisproof(1, 1);
                initial.need_full_width = 0;
                bool ready = shared.store(ctx, initial) && shared.activate_parallel();
                std::atomic<int> phase{0};
                std::atomic<bool> ok{ready};
                auto wait = [&](int n) {
                    while (phase.load(std::memory_order_acquire) < n) std::this_thread::yield();
                };
                std::thread staleWorker([&] {
                    Record stale;
                    if (!shared.probe(ctx, stale)) ok.store(false);
                    phase.store(1, std::memory_order_release);
                    wait(2);
                    stale.solved.set(1);
                    if (!shared.store(ctx, stale)) ok.store(false);
                    phase.store(3, std::memory_order_release);
                    wait(4);
                    if (!shared.store(ctx, stale)) ok.store(false);
                    phase.store(5, std::memory_order_release);
                });
                std::thread fullWorker([&] {
                    wait(1);
                    Record widened = initial;
                    widened.need_full_width = 1;
                    widened.solved.set(2);
                    if (!shared.store(ctx, widened)) ok.store(false);
                    phase.store(2, std::memory_order_release);
                    wait(3);
                    Record merged;
                    if (!shared.probe(ctx, merged) || merged.need_full_width != 1
                        || !merged.solved.test(1) || !merged.solved.test(2)) ok.store(false);
                    merged.proof_disproof = ProofDisproof::checkmate();
                    merged.set_proof_pieces(HAND_ZERO);
                    if (!shared.store(ctx, merged)) ok.store(false);
                    phase.store(4, std::memory_order_release);
                    wait(5);
                });
                staleWorker.join();
                fullWorker.join();
                Record final;
                tester.test("GPS stale partial worker cannot undo widened or final record",
                            ok.load() && shared.probe(ctx, final) && final.need_full_width == 1
                            && final.proof_disproof.is_checkmate_success()
                            && final.solved.test(1) && final.solved.test(2));
            }
#endif
            {
                std::atomic<std::size_t> used{0}, peak{0};
                BoundedArena arena(256 * 1024, &used, &peak);
                ConcurrentHistoryRecordTable shared(arena, 10000, trace.size(), 256, false);
                Record input = record;
                input.proof_disproof = ProofDisproof::checkmate();
                input.solved.set(2); input.solved.set(65);
                input.dag_moves.set(4); input.dag_moves.set(66);
                input.best_move = Move::resign(); input.last_move = Move::null();
                input.node_count = 123; input.tried_oracle = 17; input.min_pdp = 19;
                input.pieces = Hand(3); input.pieces_candidate = Hand(8);
                input.pieces_type = RecordBase::PiecesType::Proof;
                input.last_to = SQ_11; input.need_full_width = 2; input.false_branch = true;
                input.dag_terminal = true; input.last_captured = B_PAWN;
                HistoryDigest digest{};
                auto ctx = recordContext; ctx.digest = &digest;
                const bool saved = shared.store(ctx, input);
                Record output;
                const bool restored = shared.probe(ctx, output)
                    && output.proof_disproof == input.proof_disproof && output.solved.test(2) && output.solved.test(65)
                    && output.dag_moves.test(4) && output.dag_moves.test(66)
                    && output.best_move == input.best_move && output.last_move == input.last_move
                    && output.node_count == input.node_count && output.tried_oracle == input.tried_oracle
                    && output.min_pdp == input.min_pdp && output.last_to == input.last_to
                    && output.pieces == input.pieces && output.pieces_candidate == input.pieces_candidate
                    && output.pieces_type == input.pieces_type && output.need_full_width == input.need_full_width && output.false_branch == input.false_branch
                    && output.dag_terminal == input.dag_terminal && output.last_captured == input.last_captured
                    && output.stands == input.stands && output.working_threads == 0;
                std::size_t count = saved ? 1 : 0;
                for (std::size_t i = 1; i < 10000; ++i) {
                    digest.first = i;
                    Record compact = record; compact.proof_disproof = ProofDisproof::checkmate();
                    compact.solved.reset(); compact.dag_moves.reset();
                    compact.node_count = static_cast<std::uint32_t>(i);
                    if (!shared.store(ctx, compact)) break;
                    ++count;
                }
                bool preserved = shared.activate_parallel();
                for (std::size_t i = 1; i < count && preserved; ++i) {
                    digest.first = i;
                    Record found;
                    preserved = shared.probe(ctx, found) && found.node_count == i;
                }
                std::size_t baselineCount = 0;
                {
                    BoundedArena baselineArena(256 * 1024);
                    BoundedHistoryRecordTable baseline(baselineArena, 10000, trace.size(), 256);
                    HistoryDigest baselineDigest{};
                    auto baselineContext = recordContext; baselineContext.digest = &baselineDigest;
                    if (baseline.store(baselineContext, input)) ++baselineCount;
                    for (std::size_t i = 1; i < 10000; ++i) {
                        baselineDigest.first = i;
                        Record compact = record; compact.proof_disproof = ProofDisproof::checkmate();
                        compact.solved.reset(); compact.dag_moves.reset();
                        compact.node_count = static_cast<std::uint32_t>(i);
                        if (!baseline.store(baselineContext, compact)) break;
                        ++baselineCount;
                    }
                }
                tester.test("GPS compact pool preserves fields and increases bounded capacity",
                            saved && restored && count > baselineCount && preserved && peak.load() <= arena.capacity());
            }
            {
                BoundedArena arena(4096);
                BoundedHistoryRecordTable table(arena, 1, trace.size(), 1);
                HistoryDigest digest{};
                auto ctx = recordContext; ctx.digest = &digest;
                Record plain = record; plain.solved.reset(); plain.dag_moves.reset();
                plain.proof_disproof = ProofDisproof(3, 4);
                const bool saved = table.store(ctx, plain);
                const auto plainBytes = arena.used();
                Record rare = plain;
                rare.tried_oracle = 17; rare.last_move = Move::null();
                rare.last_to = SQ_11; rare.last_captured = B_PAWN;
                Record output;
                const bool rareSaved = table.store(ctx, rare) && table.probe(ctx, output)
                    && output.tried_oracle == rare.tried_oracle && output.last_move == rare.last_move
                    && output.last_to == rare.last_to && output.last_captured == rare.last_captured;
                const bool reset = table.store(ctx, plain) && table.probe(ctx, output)
                    && output.tried_oracle == plain.tried_oracle && output.last_move == plain.last_move
                    && output.last_to == plain.last_to && output.last_captured == plain.last_captured
                    && arena.used() == plainBytes;
                std::vector<void*> fillers;
                while (void* memory = arena.allocate(1)) fillers.push_back(memory);
                const bool failure = !table.store(ctx, rare) && table.probe(ctx, output)
                    && output.tried_oracle == plain.tried_oracle && output.last_move == plain.last_move
                    && output.last_to == plain.last_to && output.last_captured == plain.last_captured;
                for (void* memory : fillers) arena.release(memory);
                tester.test("GPS rare record fields round trip and preserve old data on allocation failure",
                            saved && rareSaved && reset && failure);
            }
            {
                BoundedArena arena(4096);
                BoundedHistoryRecordTable table(arena, 1, trace.size(), 1);
                HistoryDigest digest{};
                auto ctx = recordContext; ctx.digest = &digest;
                Record plain = record; plain.solved.reset(); plain.dag_moves.reset();
                plain.proof_disproof = ProofDisproof(3, 4);
                const bool saved = table.store(ctx, plain);
                void* reserve = arena.allocate(sizeof(ChildMask::Extra));
                std::vector<void*> fillers;
                while (void* memory = arena.allocate(1)) fillers.push_back(memory);
                arena.release(reserve);
                Record extended = plain; extended.solved.set(65);
                const bool rejected = !table.store(ctx, extended);
                Record output;
                const bool unchanged = table.probe(ctx, output) && output.proof_disproof == plain.proof_disproof
                    && !output.solved.has_extended_words();
                for (void* memory : fillers) arena.release(memory);
                tester.test("GPS extra metadata allocation failure preserves old record",
                            saved && reserve && rejected && unchanged);
            }
            {
                BoundedArena arena(65536);
                BoundedHistoryRecordTable::EntryPool pool(arena);
                void* a = pool.allocate();
                void* b = pool.allocate();
                void* c = pool.allocate();
                const auto before = arena.used();
                if (a) pool.release(a);
                pool.trim();
                const auto after = arena.used();
                void* d = pool.allocate();
                const bool ok = a && b && c && d && after < before && arena.used() <= arena.capacity();
                if (b) pool.release(b);
                if (c) pool.release(c);
                if (d) pool.release(d);
                pool.trim();
                tester.test("GPS shared fixed record pool trims empty blocks without losing live slots", ok && arena.used() == 0);
            }
            {
                std::atomic<std::size_t> used{0}, peak{0};
                BoundedArena arena(65536, &used, &peak);
                BoundedHistoryRecordTable table(arena, 1, trace.size());
                Record extended = record;
                extended.solved.set(1);
                extended.solved.set(65);
                extended.dag_moves.set(66);
                extended.node_count = 123;
                extended.best_move = Move::resign();
                extended.last_captured = B_PAWN;
                const bool saved = table.store(recordContext, extended);
                Record read;
                const bool retrieved = table.probe(recordContext, read) && read.solved.test(1) && read.solved.test(65)
                                    && read.dag_moves.test(66) && read.proof_disproof == extended.proof_disproof
                                    && read.node_count == 123 && read.best_move == Move::resign()
                                    && read.last_captured == B_PAWN && read.stands == extended.stands;
                read.solved.reset();
                const bool independent = table.probe(recordContext, read) && read.solved.test(65);
                const bool isolated = !table.probe(contextFor(differentPastCheck), read)
                                   && !table.probe(contextFor(collidingPast), read)
                                   && !table.probe(contextFor(differentHand), read)
                                   && !table.probe(contextFor(differentOrder), read)
                                   && !table.probe(attackContext, read) && !table.probe(depthContext, read)
                                   && !table.probe(plyContext, read) && !table.probe(moveContext, read)
                                   && !table.probe(captureContext, read)
                                   && !table.store(contextFor(freshContext), record);
                auto replacement = extended;
                replacement.proof_disproof = ProofDisproof(7, 11);
                const bool updated = table.store(recordContext, replacement)
                                  && table.probe(recordContext, read) && read.proof_disproof == replacement.proof_disproof;
                std::vector<void*> fillers;
                while (void* memory = arena.allocate(1)) fillers.push_back(memory);
                auto failedReplacement = replacement;
                failedReplacement.proof_disproof = ProofDisproof(12, 13);
                const bool failureAtomic = !table.store(recordContext, failedReplacement)
                                        && table.probe(recordContext, read)
                                        && read.proof_disproof == replacement.proof_disproof
                                        && read.solved.test(65) && read.dag_moves.test(66);
                for (void* memory : fillers) arena.release(memory);
                auto loop = record;
                loop.proof_disproof = ProofDisproof::loop_detection();
                const bool rejects = !table.store(recordContext, loop) && !table.store(recordContext, busyRecord)
                                  && !table.store(recordContext, wrongStands);
                const bool bounded = used.load() <= arena.capacity() && peak.load() <= arena.capacity();
                table.clear();
                std::atomic<std::size_t> smallUsed{0};
                BoundedArena smallArena(512, &smallUsed);
                BoundedHistoryRecordTable small(smallArena, 1, trace.size());
                const bool smallFailure = !small.store(recordContext, extended) && small.size() == 0 && smallUsed.load() == 0;
                tester.test("GPS bounded history records enforce arena limits and isolate exact contexts",
                            saved && retrieved && independent && isolated && updated && failureAtomic && rejects && bounded
                            && table.size() == 0 && used.load() == 0 && !table.probe(recordContext, read) && smallFailure);
            }
            {
                std::atomic<std::size_t> used{0};
                BoundedArena arena(65536, &used);
                bool indexed = false;
                {
                    // 全て同じbucketに入れ、キー・盤面・王手状態を完全照合する。
                    BoundedHistoryRecordTable table(arena, 2, trace.size(), 1);
                    Record first = record, second = record, read;
                    first.proof_disproof = ProofDisproof(3, 4);
                    second.proof_disproof = ProofDisproof(7, 8);
                    const bool inserted = table.index_slots() == 1 && table.store(recordContext, first)
                                       && table.store(contextFor(freshContext), second);
                    const bool exact = table.probe(recordContext, read) && read.proof_disproof == first.proof_disproof
                                    && table.probe(contextFor(freshContext), read) && read.proof_disproof == second.proof_disproof
                                    && !table.probe(contextFor(collidingPast), read)
                                    && !table.probe(contextFor(differentPastCheck), read);
                    table.clear();
                    const bool reused = table.size() == 0 && table.index_slots() == 1
                                     && table.store(recordContext, first) && table.probe(recordContext, read)
                                     && read.proof_disproof == first.proof_disproof;
                    indexed = inserted && exact && reused;
                }
                const bool released = used.load() == 0;
                BoundedHistoryRecordTable fallback(arena, 1, trace.size(), 1000000);
                Record read;
                const bool linearFallback = fallback.index_slots() == 0 && fallback.store(recordContext, record)
                                         && fallback.probe(recordContext, read)
                                         && read.proof_disproof == record.proof_disproof;
                tester.test("GPS bounded history index handles collisions, reset and allocation fallback",
                            indexed && released && linearFallback);
            }
            {
                bool ok = true;
                for (const std::size_t slots : {std::size_t(3), std::size_t(4)}) {
                    BoundedArena arena(2 * 1024 * 1024);
                    BoundedHistoryRecordTable table(arena, 128, trace.size(), slots);
                    std::array<HistoryDigest, 32> digests{};
                    for (std::size_t i = 0; i < digests.size(); ++i) {
                        digests[i].first = i * 0x9e3779b97f4a7c15ULL + 1;
                        digests[i].second = i * 0x517cc1b727220a95ULL + 3;
                        auto ctx = recordContext;
                        ctx.remaining = int(i);
                        Record input = record;
                        input.node_count = std::uint32_t(i + 1);
                        ok = table.store(ctx, input) && ok;
                        ctx.digest = &digests[i];
                        input.node_count += 100;
                        ok = table.store(ctx, input) && ok;
                    }
                    ok = table.index_slots() > slots && ok;
                    for (std::size_t i = 0; i < digests.size(); ++i) {
                        auto ctx = recordContext;
                        ctx.remaining = int(i);
                        Record output;
                        ok = table.probe(ctx, output) && output.node_count == i + 1 && ok;
                        ctx.digest = &digests[i];
                        ok = table.probe(ctx, output) && output.node_count == i + 101 && ok;
                    }
                }
                tester.test("GPS history index preserves exact and digest records after mixed-size rehash", ok);
            }
            {
                BoundedArena arena(65536);
                BoundedHistoryRecordTable table(arena, 3, trace.size(), 1);
                Record shallow = record, deep = record, terminal = record, read;
                shallow.proof_disproof = ProofDisproof(3, 4);
                shallow.node_count = 2;
                deep.proof_disproof = ProofDisproof(5, 6);
                deep.node_count = 20;
                terminal.proof_disproof = ProofDisproof::checkmate();
                terminal.node_count = 1;
                const bool inserted = table.store(recordContext, shallow)
                    && table.store(contextFor(freshContext), deep) && table.store(depthContext, terminal);
                const auto removed = table.collect_small_trees(10);
                const bool retained = !table.probe(recordContext, read)
                    && table.probe(contextFor(freshContext), read) && read.node_count == 20
                    && table.probe(depthContext, read) && read.proof_disproof.is_checkmate_success();
                const bool reused = table.store(recordContext, shallow) && table.probe(recordContext, read);
                tester.test("GPS garbage collection keeps final and large trees under bucket collisions",
                            inserted && removed == 1 && retained && reused && table.size() == 3);
            }
            {
                BoundedArena arena(65536);
                HistorySearchContext gcContext(1, trace.size(), &arena, 1, true, true);
                Record shallow = record, terminal = record, read;
                shallow.proof_disproof = ProofDisproof(3, 4);
                shallow.node_count = 20;
                terminal.proof_disproof = ProofDisproof::checkmate();
                const bool ready = gcContext.start(*historyPos, trace, BLACK, trace.size(), 0) == HistoryStatus::Ready;
                const bool inserted = ready && gcContext.store(*historyPos, 5, Move::none(), NO_PIECE, shallow);
                const bool recovered = inserted && gcContext.store(*historyPos, 4, Move::none(), NO_PIECE, terminal)
                    && !gcContext.probe(*historyPos, 5, Move::none(), NO_PIECE, read)
                    && gcContext.probe(*historyPos, 4, Move::none(), NO_PIECE, read)
                    && read.proof_disproof.is_checkmate_success();
                const bool finalPreserved = !gcContext.store(*historyPos, 5, Move::none(), NO_PIECE, shallow)
                    && gcContext.probe(*historyPos, 4, Move::none(), NO_PIECE, read);
                tester.test("GPS garbage collection retries a full table and preserves final records",
                            ready && inserted && recovered && finalPreserved);
            }
            {
                BoundedArena arena(65536);
                HistorySearchContext context(1, trace.size(), &arena, 1, true, true);
                Record saturated = record, terminal = record, read;
                saturated.proof_disproof = ProofDisproof(3, 4);
                saturated.node_count = std::numeric_limits<std::uint32_t>::max();
                const bool ready = context.start(*historyPos, trace, BLACK, trace.size(), 0) == HistoryStatus::Ready;
                const bool stored = ready && context.store(*historyPos, 5, Move::none(), NO_PIECE, saturated);
                const bool collected = stored && context.store(*historyPos, 4, Move::none(), NO_PIECE, terminal)
                    && !context.probe(*historyPos, 5, Move::none(), NO_PIECE, read)
                    && context.probe(*historyPos, 4, Move::none(), NO_PIECE, read)
                    && read.proof_disproof.is_checkmate_success();
                tester.test("GPS single-thread GC can evict saturated unresolved records", ready && collected);
            }
            {
                BoundedArena arena(65536);
                ConcurrentHistoryRecordTable shared(arena, 1, trace.size(), 1);
                HistoryDigest firstDigest{}, secondDigest{};
                ++secondDigest.first;
                auto first = recordContext; first.digest = &firstDigest;
                auto second = recordContext; second.digest = &secondDigest;
                Record saturated = record, terminal = record, read;
                saturated.proof_disproof = ProofDisproof(3, 4);
                saturated.node_count = std::numeric_limits<std::uint32_t>::max();
                terminal.node_count = saturated.node_count;
                const bool stored = shared.store(first, saturated);
                bool protectedEntry = false;
                {
                    ConcurrentHistoryRecordTable::WorkGuard guard(
                        &shared, ConcurrentHistoryRecordTable::scheduling_key(firstDigest, trace.size()));
                    protectedEntry = !shared.store(second, terminal) && shared.probe(first, read);
                }
                const bool collected = shared.store(second, terminal) && !shared.probe(first, read)
                    && shared.probe(second, read) && read.proof_disproof.is_checkmate_success();
                const bool finalProtected = !shared.store(first, saturated) && shared.probe(second, read);
                tester.test("GPS parallel GC protects active and final saturated records", stored && protectedEntry
                            && collected && finalProtected);
            }
            {
                BoundedArena arena(65536);
                ConcurrentHistoryRecordTable shared(arena, 2, trace.size(), 1);
                HistoryDigest digests[3]{};
                for (unsigned i = 0; i < 3; ++i) {
                    digests[i].first = (i * 3000u + 10u) ^ trace.size();
                    digests[i].second = 0;
                }
                auto active = recordContext; active.digest = &digests[0];
                auto old = recordContext; old.digest = &digests[1];
                auto replacement = recordContext; replacement.digest = &digests[2];
                Record pending = record, saturated = record, final = record, read;
                pending.proof_disproof = ProofDisproof(3, 4);
                saturated.proof_disproof = ProofDisproof(3, 4);
                saturated.node_count = std::numeric_limits<std::uint32_t>::max();
                const auto key = ConcurrentHistoryRecordTable::scheduling_key(digests[0], trace.size());
                bool ok = shared.configure_workers(2) && shared.store(active, pending) && shared.store(old, saturated);
                {
                    ConcurrentHistoryRecordTable::WorkGuard first(&shared, key, 0);
                    ConcurrentHistoryRecordTable::WorkGuard second(&shared, key, 1);
                    std::uint64_t target = 0;
                    std::atomic<bool> start{false}, published{false}, replaced{false};
                    std::thread publisher([&] {
                        while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
                        published.store(shared.store(active, final, 0), std::memory_order_relaxed);
                    });
                    std::thread collector([&] {
                        while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
                        replaced.store(shared.store(replacement, pending, 1), std::memory_order_relaxed);
                    });
                    start.store(true, std::memory_order_release);
                    publisher.join(); collector.join();
                    ok = ok && published.load(std::memory_order_relaxed) && replaced.load(std::memory_order_relaxed)
                        && !shared.probe(old, read)
                        && shared.probe(active, read) && read.proof_disproof.is_checkmate_success()
                        && shared.probe(replacement, read) && shared.restart_pending(1, target) && target == key;
                    shared.clear_restart(1, key);
                    ok = ok && !shared.restart_pending(1, target);
                }
                tester.test("GPS saturated GC preserves final record and pending restart", ok && shared.size() == 2);
            }
            {
                BoundedArena arena(65536);
                ConcurrentHistoryRecordTable shared(arena, 4, trace.size(), 1);
                HistorySearchContext ctx(4, trace.size(), nullptr, 0, true, false, &shared);
                Record bad = record, out;
                const auto king = historyPos->square<KING>(historyPos->side_to_move());
                bad.best_move = make_move_drop(PAWN, king, historyPos->side_to_move());
                const bool ready = king != SQ_NB
                    && ctx.start(*historyPos, trace, BLACK, trace.size(), 0) == HistoryStatus::Ready;
                const bool stored = ready && ctx.store(*historyPos, 5, Move::none(), NO_PIECE, bad);
                tester.test("GPS shared history refuses illegal cached best move",
                            stored && !ctx.probe(*historyPos, 5, Move::none(), NO_PIECE, out));
            }
            {
                BoundedArena arena(65536);
                ConcurrentHistoryRecordTable shared(arena, 4, trace.size(), 1, false);
                HistoryDigest digest;
                auto ctx = recordContext;
                ctx.digest = &digest;
                Record pending = record, found;
                pending.proof_disproof = ProofDisproof(3, 4);
                const bool pilot = shared.store(ctx, pending) && shared.size() == 1
                    && shared.probe(ctx, found) && found.proof_disproof == pending.proof_disproof;
                const bool activated = shared.activate_parallel() && shared.parallel_active();
                const bool preserved = shared.probe(ctx, found) && shared.size() == 1
                    && found.proof_disproof == pending.proof_disproof;
                tester.test("GPS parallel activation preserves pilot records", pilot && activated && preserved);
            }
            {
                BoundedArena arena(65536);
                ConcurrentHistoryRecordTable shared(arena, 64, trace.size(), 8, false);
                std::array<HistoryDigest, 32> digests{};
                bool ok = true;
                for (std::size_t i = 0; i < digests.size(); ++i) {
                    digests[i].first = i * 8192 + (i % 7);
                    digests[i].second = i * 31;
                    auto ctx = recordContext; ctx.digest = &digests[i];
                    Record value = record; value.proof_disproof = ProofDisproof(3, 4); value.node_count = i + 1;
                    ok = shared.store(ctx, value) && ok;
                }
                ok = ok && shared.size() == digests.size() && shared.activate_parallel();
                for (std::size_t i = 0; i < digests.size(); ++i) {
                    auto ctx = recordContext; ctx.digest = &digests[i];
                    Record out;
                    ok = shared.probe(ctx, out) && out.node_count == i + 1 && ok;
                }
                tester.test("GPS parallel migration retains multiple indexed records", ok && shared.size() == digests.size());
            }
            {
                BoundedArena arena(65536);
                ConcurrentHistoryRecordTable shared(arena, 4, trace.size(), 1);
                HistoryDigest digest;
                auto context = recordContext;
                context.digest = &digest;
                const auto key = ConcurrentHistoryRecordTable::scheduling_key(digest, trace.size());
                std::uint64_t target = 0;
                bool notified = shared.configure_workers(2);
                {
                    ConcurrentHistoryRecordTable::WorkGuard first(&shared, key, 0);
                    ConcurrentHistoryRecordTable::WorkGuard second(&shared, key, 1);
                    Record observed;
                    unsigned working = 0;
                    const bool missing = !shared.probe(context, observed, &working) && working == 2;
                    notified = notified && missing && shared.working_count(key) == 2
                        && shared.store(context, record, 0)
                        && shared.probe(context, observed, &working) && working == 2
                        && shared.restart_pending(1, target) && target == key
                        && !shared.restart_pending(0, target);
                    shared.clear_restart(1, key ^ 1);
                    notified = notified && shared.restart_pending(1, target) && target == key;
                    shared.clear_restart(1, key);
                    notified = notified && !shared.restart_pending(1, target);
                }
                tester.test("GPS final record notifies its other workers", notified && !shared.working_count(key));
            }
            {
                // 通知された局面を離れた後に別の根の探索が始まった場合、
                // 根で古い通知を破棄し、未解決にせず探索を続ける。
                const std::string sfen =
                    "9/1r6l/3pk2g1/1+bP1nN1g1/5p1pp/KP7/1G7/4s4/1+l5RL w BG2S2NLPs11p 138";
                auto position = std::make_unique<Position>();
                bool success = !position->set(sfen).has_value();
                std::vector<ExactHistoryPosition> rootTrace;
                if (success) rootTrace.emplace_back(*position);
                BoundedArena arena(4 * 1024 * 1024);
                ConcurrentHistoryRecordTable shared(arena, 65536, 8, 16);
                success = success && shared.configure_workers(2);
                if (success) {
                    auto digest = HistorySearchContext::digest_of(rootTrace);
                    digest.first ^= 1;
                    const auto key = ConcurrentHistoryRecordTable::scheduling_key(digest, rootTrace.size());
                    HistoryRecordTable::Context fake{rootTrace, position->side_to_move(), 7,
                                                    position->game_ply(), Move::none(), NO_PIECE, &digest};
                    Record final(position->hand_of(BLACK), position->hand_of(WHITE));
                    final.proof_disproof = ProofDisproof::checkmate();
                    {
                        ConcurrentHistoryRecordTable::WorkGuard oldPath(&shared, key, 1);
                        success = shared.store(fake, final, 0);
                    }
                    std::uint64_t pending = 0;
                    success = success && shared.restart_pending(1, pending) && pending == key;
                    if (success) {
                        HistoryGpsSearch search;
                        const auto result = search.run(*position, rootTrace, 7, 1000000, 65536, 0,
                                                       nullptr, 0, 4096, false, true, nullptr, nullptr,
                                                       nullptr, nullptr, &shared, nullptr, nullptr, 1);
                        success = result.outcome() == HistoryGpsOutcome::MateWithinDepth
                            && !shared.restart_pending(1, pending);
                    }
                }
                tester.test("GPS discards stale restart outside the active path", success);
            }
            {
                BoundedArena arena(65536);
                ConcurrentHistoryRecordTable shared(arena, 16, trace.size(), 1);
                HistoryDigest digest;
                auto sharedContext = recordContext;
                sharedContext.digest = &digest;
                Record pending = record, final = record, read;
                pending.proof_disproof = ProofDisproof(3, 4);
                final.proof_disproof = ProofDisproof::checkmate();
                std::atomic<bool> valid{true};
                std::vector<std::thread> threads;
                for (int i = 0; i < 4; ++i)
                    threads.emplace_back([&, i] {
                        for (int n = 0; n < 1000; ++n) {
                            if (!shared.store(sharedContext, (i == 0 && n == 50) ? final : pending))
                                valid.store(false, std::memory_order_relaxed);
                            Record observed;
                            if (!shared.probe(sharedContext, observed)) valid.store(false, std::memory_order_relaxed);
                        }
                    });
                for (auto& thread : threads) thread.join();
                const bool retained = shared.probe(sharedContext, read) && read.proof_disproof.is_checkmate_success();
                auto otherTrace = trace;
                otherTrace.back().turn = ~otherTrace.back().turn;
                HistoryRecordTable::Context other{otherTrace, BLACK, 5, historyPos->game_ply(),
                                                  Move::none(), NO_PIECE, &digest};
                tester.test("GPS parallel history table preserves final records and isolates turns",
                            valid.load() && retained && !shared.probe(other, read) && shared.size() == 1);
            }
            {
                BoundedArena arena(65536);
                ConcurrentHistoryRecordTable shared(arena, 1, trace.size(), 1, false);
                HistoryDigest firstDigest{}, secondDigest{};
                firstDigest.second = secondDigest.second = 0;
                firstDigest.first = 8000 ^ trace.size();
                secondDigest.first = 4 ^ trace.size();
                auto first = recordContext; first.digest = &firstDigest;
                auto second = recordContext; second.digest = &secondDigest;
                Record pending = record, read;
                pending.proof_disproof = ProofDisproof(3, 4);
                pending.node_count = 1;
                const bool migrated = shared.store(first, pending) && shared.activate_parallel();
                bool protectedEntry = false;
                {
                    ConcurrentHistoryRecordTable::WorkGuard guard(
                        &shared, ConcurrentHistoryRecordTable::scheduling_key(firstDigest, trace.size()));
                    protectedEntry = !shared.store(second, pending) && shared.probe(first, read);
                }
                const bool forward = shared.store(second, pending) && shared.probe(second, read)
                    && !shared.probe(first, read);
                const bool wrap = shared.store(first, pending) && shared.probe(first, read)
                    && !shared.probe(second, read);
                tester.test("GPS sparse shard GC retains pilot and reused shard visibility",
                            migrated && protectedEntry && forward && wrap && shared.size() == 1);
            }
            {
                BoundedArena arena(65536);
                ConcurrentHistoryRecordTable shared(arena, 1, trace.size(), 1);
                HistoryDigest firstDigest, secondDigest;
                ++secondDigest.first;
                auto first = recordContext;
                first.digest = &firstDigest;
                auto second = recordContext;
                second.digest = &secondDigest;
                Record pending = record, read;
                pending.proof_disproof = ProofDisproof(3, 4);
                pending.node_count = 1;
                const bool inserted = shared.store(first, pending);
                bool protectedFromGc = false;
                {
                    ConcurrentHistoryRecordTable::WorkGuard working(
                        &shared, ConcurrentHistoryRecordTable::scheduling_key(firstDigest, trace.size()));
                    protectedFromGc = !shared.store(second, pending) && shared.probe(first, read);
                }
                const bool released = shared.store(second, pending) && !shared.probe(first, read)
                    && shared.probe(second, read);
                tester.test("GPS parallel GC preserves records currently being explored",
                            inserted && protectedFromGc && released);
            }
            {
                std::atomic<std::size_t> peak{0};
                BoundedArena arena(256 * 1024, nullptr, &peak);
                ConcurrentHistoryRecordTable shared(arena, 64, trace.size(), 16);
                std::atomic<bool> ok{true};
                std::vector<std::thread> threads;
                for (unsigned id = 0; id < 4; ++id) threads.emplace_back([&, id] {
                    for (unsigned i = 0; i < 300; ++i) {
                        HistoryDigest digest{}; digest.first = 1 + id * 100000 + i;
                        auto ctx = recordContext; ctx.digest = &digest;
                        const auto key = ConcurrentHistoryRecordTable::scheduling_key(digest, trace.size());
                        ConcurrentHistoryRecordTable::WorkGuard guard(&shared, key, id);
                        Record input = record; input.solved.reset(); input.dag_moves.reset();
                        input.proof_disproof = ProofDisproof(3, 4); input.node_count = 1;
                        Record output;
                        if (!shared.store(ctx, input, id) || !shared.probe(ctx, output)
                            || output.proof_disproof != input.proof_disproof)
                            ok.store(false, std::memory_order_relaxed);
                    }
                });
                for (auto& thread : threads) thread.join();
                tester.test("GPS compact pool concurrent GC protects active records",
                            ok.load(std::memory_order_relaxed) && peak.load() <= arena.capacity());
            }
            {
                std::atomic<std::size_t> exactUsed{0}, digestUsed{0};
                BoundedArena exactArena(65536, &exactUsed), digestArena(65536, &digestUsed);
                BoundedHistoryRecordTable exact(exactArena, 2, trace.size(), 1);
                BoundedHistoryRecordTable hashed(digestArena, 2, trace.size(), 1);
                HistoryDigest digest, otherDigest;
                otherDigest.second ^= 1;
                auto hashedContext = recordContext;
                hashedContext.digest = &digest;
                auto differentDigest = hashedContext;
                differentDigest.digest = &otherDigest;
                Record read;
                const bool saved = exact.store(recordContext, record) && hashed.store(hashedContext, record);
                const bool hit = hashed.probe(hashedContext, read) && read.proof_disproof == record.proof_disproof;
                const bool isolated = !hashed.probe(differentDigest, read) && !hashed.probe(recordContext, read);
                tester.test("GPS digest table avoids history copies and isolates paths",
                            saved && hit && isolated && digestUsed.load() < exactUsed.load());
            }
            HistorySearchContext scopedHistory(2, trace.size() + 1);
            const auto started = scopedHistory.start(*historyPos, trace, historyPos->side_to_move(), 4, 1);
            const bool rootStored = scopedHistory.store(*historyPos, 5, Move::none(), NO_PIECE, record);
            const MoveList<LEGAL_ALL> legalMoves(*historyPos);
            const Move visitMove = legalMoves.size() ? *legalMoves.begin() : Move::none();
            {
                BoundedArena arena(65536);
                HistorySearchContext digestHistory(16, trace.size() + 2, &arena, 16, true);
                bool savedChild = false, recoveredChild = false;
                const auto digestStart = digestHistory.start(*historyPos, trace, historyPos->side_to_move(), 4, 2);
                const auto rootBefore = historyPos->sfen();
                if (digestStart == HistoryStatus::Ready && visitMove.is_ok()) {
                    const auto captured = historyPos->piece_on(visitMove.to_sq());
                    digestHistory.visit_child(*historyPos, visitMove, [&](HistoryStatus state) {
                        if (state != HistoryStatus::Ready) return;
                        Record child(historyPos->hand_of(BLACK), historyPos->hand_of(WHITE));
                        child.proof_disproof = ProofDisproof(4, 5);
                        savedChild = digestHistory.store(*historyPos, 4, visitMove, captured, child);
                    });
                    digestHistory.visit_child(*historyPos, visitMove, [&](HistoryStatus state) {
                        if (state != HistoryStatus::Ready) return;
                        Record child;
                        recoveredChild = digestHistory.probe(*historyPos, 4, visitMove, captured, child)
                            && child.proof_disproof == ProofDisproof(4, 5);
                    });
                }
                tester.test("GPS digest is restored after leaving and revisiting a path",
                            savedChild && recoveredChild && historyPos->sfen() == rootBefore);
            }
            bool visitChecks = false;
            if (visitMove.is_ok())
            {
                const auto captured = historyPos->piece_on(visitMove.to_sq());
                historyPos->do_move(visitMove);
                const bool rejectedUnentered = !scopedHistory.probe(*historyPos, 5, Move::none(), NO_PIECE, copied)
                                             && !scopedHistory.leave(*historyPos);
                const auto entered = scopedHistory.enter(*historyPos);
                Record childRecord(historyPos->hand_of(BLACK), historyPos->hand_of(WHITE));
                childRecord.proof_disproof = ProofDisproof(4, 5);
                const bool childStored = scopedHistory.store(*historyPos, 4, visitMove, captured, childRecord);
                const bool childFound = scopedHistory.probe(*historyPos, 4, visitMove, captured, copied)
                                     && copied.proof_disproof == childRecord.proof_disproof;
                const bool rejectedDuplicate = scopedHistory.enter(*historyPos) == HistoryStatus::InvalidHistory;
                const bool left = scopedHistory.leave(*historyPos);
                const bool rejectedAfterLeave = !scopedHistory.probe(*historyPos, 4, visitMove, captured, copied);
                historyPos->undo_move(visitMove);
                visitChecks = rejectedUnentered && entered == HistoryStatus::Ready && childStored && childFound
                           && rejectedDuplicate && left && rejectedAfterLeave
                           && scopedHistory.probe(*historyPos, 5, Move::none(), NO_PIECE, copied)
                           && copied.proof_disproof == record.proof_disproof;
            }
            tester.test("GPS history search context tracks entered positions and isolates records",
                        started == HistoryStatus::Ready && rootStored && visitChecks && scopedHistory.record_count() == 2
                        && historyPos->sfen() == before && historyPos->key() == originalKey);
            bool calledChild = false;
            bool rejectedGrandchild = false;
            const auto visitStatus = scopedHistory.visit_child(*historyPos, visitMove, [&](HistoryStatus state) {
                calledChild = state == HistoryStatus::Ready && scopedHistory.path_size() == trace.size() + 1;
                const MoveList<LEGAL_ALL> replies(*historyPos);
                if (replies.size())
                {
                    bool calledGrandchild = false;
                    const auto childSfen = historyPos->sfen();
                    const auto limitedStatus = scopedHistory.visit_child(*historyPos, *replies.begin(),
                        [&](HistoryStatus) { calledGrandchild = true; });
                    const Move reply = *replies.begin();
                    const auto limitedProbe = scopedHistory.probe_child(*historyPos, reply, 0,
                                                                        historyPos->piece_on(reply.to_sq()));
                    rejectedGrandchild = limitedStatus == HistoryStatus::PathLimit && !calledGrandchild
                                      && limitedProbe.status == HistoryStatus::PathLimit && !limitedProbe.found
                                      && historyPos->sfen() == childSfen;
                }
            });
            bool invalidCalled = false;
            const auto invalidVisit = scopedHistory.visit_child(*historyPos, Move::none(),
                [&](HistoryStatus) { invalidCalled = true; });
            tester.test("GPS scoped child visit restores position and history on path limit",
                        visitStatus == HistoryStatus::Ready && calledChild && rejectedGrandchild
                        && invalidVisit == HistoryStatus::InvalidHistory && !invalidCalled
                        && scopedHistory.path_size() == trace.size() && historyPos->sfen() == before
                        && historyPos->key() == originalKey
                        && scopedHistory.probe(*historyPos, 5, Move::none(), NO_PIECE, copied));
            const auto childCapture = historyPos->piece_on(visitMove.to_sq());
            const auto cachedChild = scopedHistory.probe_child(*historyPos, visitMove, 4, childCapture);
            const auto otherDepth = scopedHistory.probe_child(*historyPos, visitMove, 3, childCapture);
            const auto invalidDepth = scopedHistory.probe_child(*historyPos, visitMove, -1, childCapture);
            tester.test("GPS child record probe uses the entered history and remaining depth",
                        cachedChild.status == HistoryStatus::Ready && cachedChild.found
                        && cachedChild.record.proof_disproof == ProofDisproof(4, 5)
                        && otherDepth.status == HistoryStatus::Ready && !otherDepth.found
                        && otherDepth.record.proof_disproof == ProofDisproof::unknown()
                        && otherDepth.record.stands == cachedChild.record.stands
                        && invalidDepth.status == HistoryStatus::InvalidHistory && !invalidDepth.found
                        && scopedHistory.path_size() == trace.size() && historyPos->sfen() == before);
            const auto rootChecks = generate_check_moves(*freshPos).moves;
            HistoryBoundedProof hintProof;
            const auto hintLine = hintProof.run(*freshPos, 5, 1000000, 0, nullptr, &freshContext, true,
                                                nullptr, rootChecks.size() > 1 ? rootChecks[1] : Move::none());
            const bool usedHint = hintProof.root_hint_used();
            const auto noHintLine = hintProof.run(*freshPos, 5, 1000000, 0, nullptr, &freshContext, true,
                                                  nullptr, Move::null());
            tester.test("GPS history proof treats root hint as ordering only",
                        rootChecks.size() > 1 && usedHint && !hintProof.root_hint_used()
                        && hintLine.status == ProofLineStatus::Complete && hintLine.moves.size() == 5
                        && noHintLine.status == ProofLineStatus::Complete && noHintLine.moves.size() == 5
                        && freshPos->sfen() == before);
            const auto noHistoryRoom = proof.run(*historyPos, 5, 1000000, 3);
            const auto limited = proof.run(*historyPos, 5, required ? required - 1 : 0, 4);
            std::atomic<bool> stop{true};
            const auto stopped = proof.run(*historyPos, 5, 1000000, 4, &stop);
            tester.test("GPS history-aware bounded proof preserves root and limits",
                        set && legal && fresh && historyPos->key() == originalKey && historyPos->sfen() == before
                        && withHistory.status == ProofLineStatus::Complete && withHistory.moves.size() == 5
                        && withoutHistory.status == ProofLineStatus::Complete && withoutHistory.moves == withHistory.moves
                        && withExactHistory.status == ProofLineStatus::Complete && withExactHistory.moves == withHistory.moves
                        && invalidTrace.status == ProofLineStatus::HistoryUnsupported
                        && invalidRootCheck.status == ProofLineStatus::HistoryUnsupported
                        && invalidPastKey.status == ProofLineStatus::HistoryUnsupported
                        && invalidPastTurn.status == ProofLineStatus::HistoryUnsupported
                        && !(colliding == trace.front()) && !(collidingBoard == trace.front())
                        && !(collidingHand == trace.front())
                        && noHistoryRoom.status == ProofLineStatus::HistoryUnsupported
                        && replayStatus == ReplayHistoryStatus::Complete && replayMatches
                        && emptyHistory == ReplayHistoryStatus::Complete && singleRoot
                        && mismatch == ReplayHistoryStatus::Mismatch && clearedOnMismatch
                        && tooMany == ReplayHistoryStatus::Limit && badSfen == ReplayHistoryStatus::InvalidSfen
                        && highPly == ReplayHistoryStatus::Limit
                        && badMove == ReplayHistoryStatus::InvalidMove && badPiece == ReplayHistoryStatus::InvalidMove
                        && replayStopped == ReplayHistoryStatus::Stopped && replayed.empty()
                        && limited.status == ProofLineStatus::NodeLimit && stopped.status == ProofLineStatus::Stopped);
        }
        {
            auto historyPos = std::make_unique<Position>();
            auto freshPos = std::make_unique<Position>();
            auto copiedPos = std::make_unique<Position>();
            const bool set = !historyPos->set_hirate().has_value();
            const char* cycle[] = {"5i6h", "5a6b", "6h5i", "6b5a"};
            std::vector<ExactHistoryPosition> trace;
            trace.emplace_back(*historyPos);
            for (int i = 0; i < 8; ++i)
            {
                historyPos->do_move(USIEngine::to_move(*historyPos, cycle[i % 4]));
                trace.emplace_back(*historyPos);
            }
            const auto rootSfen = historyPos->sfen();
            const auto rootKey = historyPos->key();
            HistoryGpsSearch historyGps;
            const auto historicalLeaf = historyGps.run(*historyPos, trace, 0, 100, 10, 8);
            const auto shortHistoryLimit = historyGps.run(*historyPos, trace, 0, 100, 10, 7);
            tester.test("GPS history recursion uses the replayed root history",
                        historicalLeaf.status() == HistoryGpsStatus::Complete
                        && historicalLeaf.outcome() == HistoryGpsOutcome::NoMateWithinDepth
                        && shortHistoryLimit.status() == HistoryGpsStatus::Invalid
                        && historyPos->sfen() == rootSfen && historyPos->key() == rootKey);
            const bool freshSet = !freshPos->set(rootSfen).has_value();
            copiedPos->copy_from(*historyPos);
            HASH_KEY currentKey, copiedKey, unchanged = rootKey;
            bool historyKeys = historyPos->mate_history_key(0, currentKey) && currentKey == rootKey
                            && historyPos->mate_history_key(8, currentKey) && currentKey == rootKey
                            && !historyPos->mate_history_key(-1, unchanged) && unchanged == rootKey
                            && !historyPos->mate_history_key(9, unchanged) && unchanged == rootKey;
            for (int distance = 0; distance <= 8; ++distance)
                historyKeys &= historyPos->mate_history_key(distance, currentKey)
                            && copiedPos->mate_history_key(distance, copiedKey) && currentKey == copiedKey;
            RepetitionHistory path;
            const auto tooShort = path.start(*historyPos, 7, 4);
            const auto ready = path.start(*historyPos, 8, 4);
            ExactRepetitionHistory exactPath;
            const auto exactReady = exactPath.start(*historyPos, trace, 8, 4);
            HistorySearchContext scopedCycle(0, 0);
            const auto scopedReady = scopedCycle.start(*historyPos, trace, BLACK, 8, 4);
            bool sawFourfold = false;
            auto checkScopedCycle = [&](auto&& self, int index) -> bool {
                const auto beforeVisit = historyPos->sfen();
                const auto beforeSize = scopedCycle.path_size();
                const auto move = USIEngine::to_move(*historyPos, cycle[index]);
                bool inside = false;
                if (index == 3)
                {
                    const auto probed = scopedCycle.probe_child(*historyPos, move, 0,
                                                               historyPos->piece_on(move.to_sq()));
                    if (probed.status != HistoryStatus::Fourfold || probed.fourfold != FourfoldCheck::Neither
                        || probed.found || historyPos->sfen() != beforeVisit || scopedCycle.path_size() != beforeSize)
                        return false;
                }
                const auto status = scopedCycle.visit_child(*historyPos, move, [&](HistoryStatus state) {
                    if (index == 3)
                    {
                        sawFourfold = state == HistoryStatus::Fourfold
                                   && scopedCycle.last_fourfold_check() == FourfoldCheck::Neither;
                        inside = sawFourfold;
                    }
                    else
                        inside = state == HistoryStatus::Ready && self(self, index + 1);
                });
                return inside && status == (index == 3 ? HistoryStatus::Fourfold : HistoryStatus::Ready)
                    && historyPos->sfen() == beforeVisit && scopedCycle.path_size() == beforeSize;
            };
            const bool cycleRestored = scopedReady == HistoryStatus::Ready && checkScopedCycle(checkScopedCycle, 0);
            tester.test("GPS scoped child visit restores nested path after fourfold", cycleRestored && sawFourfold);
            bool entered = true;
            std::vector<Move> moves;
            for (int i = 0; i < 4; ++i)
            {
                const auto move = USIEngine::to_move(*historyPos, cycle[i]);
                moves.push_back(move);
                historyPos->do_move(move);
                const auto status = path.enter(*historyPos);
                const auto exactStatus = exactPath.enter(*historyPos);
                entered &= status == (i == 3 ? HistoryStatus::Fourfold : HistoryStatus::Ready);
                entered &= exactStatus == status;
            }
            const auto checkType = exactPath.last_fourfold_check();
            const bool repetition = historyPos->is_repetition(0) == REPETITION_DRAW;
            RepetitionHistory alreadyRepeated;
            const auto fourfoldAtStart = alreadyRepeated.start(*historyPos, 12, 4);
            std::vector<Move> replayCycle;
            auto replayPos = std::make_unique<Position>();
            const bool replaySet = !replayPos->set_hirate().has_value();
            for (int i = 0; i < 13; ++i)
            {
                const auto move = USIEngine::to_move(*replayPos, cycle[i % 4]);
                replayCycle.push_back(move);
                replayPos->do_move(move);
            }
            std::vector<ExactHistoryPosition> replayed;
            auto firstTwelve = std::vector<Move>(replayCycle.begin(), replayCycle.begin() + 12);
            const auto fourfoldReplay = replay_exact_history(StartSFEN, firstTwelve, *historyPos, 13, replayed);
            const bool fourfoldCleared = replayed.empty();
            const auto classifyFourfold = replay_exact_history(StartSFEN, firstTwelve, *historyPos, 13, replayed, nullptr, true);
            const bool classifiedTrace = replayed.size() == 13;
            const auto classifyAfter = replay_exact_history(StartSFEN, replayCycle, *replayPos, 13, replayed, nullptr, true);
            const bool afterCleared = replayed.empty();
            const auto afterFourfold = replay_exact_history(StartSFEN, replayCycle, *replayPos, 13, replayed);
            tester.test("GPS replay rejects fourfold and moves after it",
                        replaySet && fourfoldReplay == ReplayHistoryStatus::Fourfold && fourfoldCleared
                        && classifyFourfold == ReplayHistoryStatus::Complete && classifiedTrace
                        && classifyAfter == ReplayHistoryStatus::Fourfold && afterCleared
                        && afterFourfold == ReplayHistoryStatus::Fourfold && replayed.empty());
            for (int i = 3; i >= 0; --i)
            {
                historyPos->undo_move(moves[i]);
                if (i < 3) entered &= path.leave() && exactPath.leave();
            }
            const bool restored = !path.leave() && path.size() == 9 && historyPos->key() == rootKey
                               && historyPos->sfen() == rootSfen;
            RepetitionHistory freshPath;
            const auto freshReady = freshPath.start(*freshPos, 0, 0);
            const auto pathLimit = freshPath.enter(*freshPos);
            auto handOne = std::make_unique<Position>();
            auto handTwo = std::make_unique<Position>();
            auto oppositeSide = std::make_unique<Position>();
            const bool handsSet = !handOne->set("4k4/9/9/9/9/9/9/9/4K4 b P 1").has_value()
                               && !handTwo->set("4k4/9/9/9/9/9/9/9/4K4 b 2P 1").has_value()
                               && !oppositeSide->set("4k4/9/9/9/9/9/9/9/4K4 w P 1").has_value();
            RepetitionHistory differentKeys;
            const auto handsReady = differentKeys.start(*handOne, 0, 4);
            const auto otherHand = differentKeys.enter(*handTwo);
            const auto otherSide = differentKeys.enter(*oppositeSide);
            tester.test("GPS repetition history distinguishes equal SFENs and detects fourth occurrence",
                        set && freshSet && historyKeys && tooShort == HistoryStatus::HistoryLimit
                        && ready == HistoryStatus::Ready && entered && repetition && restored
                        && exactReady == HistoryStatus::Ready && checkType == FourfoldCheck::Neither
                        && fourfoldAtStart == HistoryStatus::Fourfold
                        && freshPos->key() == rootKey && freshPos->rep_window() == 0
                        && freshReady == HistoryStatus::Ready && pathLimit == HistoryStatus::PathLimit
                        && handsSet && handOne->key() != handTwo->key() && handOne->key() != oppositeSide->key()
                        && handsReady == HistoryStatus::Ready && otherHand == HistoryStatus::Ready
                        && otherSide == HistoryStatus::Ready);
        }
        {
            // UCTの短い循環判定と、GPSの実際の四回一致は異なる方針。
            auto cyclePos = std::make_unique<Position>();
            const bool set = !cyclePos->set_hirate().has_value();
            std::vector<ExactHistoryPosition> initial{ExactHistoryPosition(*cyclePos)};
            ExactRepetitionHistory gpsHistory;
            bool states = gpsHistory.start(*cyclePos, initial, 0, 12) == HistoryStatus::Ready;
            const char* cycle[] = {"5i6h", "5a6b", "6h5i", "6b5a"};
            bool shortLoop = false;
            for (int i = 0; i < 12 && states; ++i) {
                const auto move = USIEngine::to_move(*cyclePos, cycle[i % 4]);
                cyclePos->do_move(move);
                const auto status = gpsHistory.enter(*cyclePos);
                states &= status == (i == 11 ? HistoryStatus::Fourfold : HistoryStatus::Ready);
                if (i == 3 && MAX_REPETITION_PLY >= 4)
                    shortLoop = cyclePos->is_repetition(16) == REPETITION_DRAW && status == HistoryStatus::Ready;
            }
            tester.test("GPS fourfold and UCT short-loop policies remain distinct",
                        set && states && (MAX_REPETITION_PLY < 4 || shortLoop)
                            && gpsHistory.last_fourfold_check() == FourfoldCheck::Neither);
        }
        {
            // 履歴のない根からでも、王手と応手の12手で4回目に達する。
            auto root = std::make_unique<Position>();
            const bool set = !root->set("ln1g3nl/1Bskg4/3pps1pp/1ppP5/p8/1PPGPP1P1/PSN3+r1P/1KG6/L6RL b B3Psn 67").has_value();
            const auto initial = root->sfen();
            std::vector<ExactHistoryPosition> initialTrace{ExactHistoryPosition(*root)};
            ExactRepetitionHistory path;
            bool valid = path.start(*root, initialTrace, 0, 13) == HistoryStatus::Ready;
            const char* cycle[] = {"8b7a", "6b7c", "7a8b", "7c6b"};
            std::vector<Move> played;
            for (int i = 0; i < 12 && valid; ++i)
            {
                const auto move = USIEngine::to_move(*root, cycle[i % 4]);
                if (!move.is_ok() || !root->pseudo_legal(move, true) || !root->legal(move)) { valid = false; break; }
                root->do_move(move);
                played.push_back(move);
                if (i % 2 == 0) valid &= bool(root->checkers());
                const auto status = path.enter(*root);
                valid &= status == (i == 11 ? HistoryStatus::Fourfold : HistoryStatus::Ready);
            }
            const auto check = path.last_fourfold_check();
            auto retained = std::make_unique<Position>();
            bool retainedOk = retained->copy_mate_history_from(*root, 12, 1);
            std::vector<ExactHistoryPosition> retainedTrace;
            for (int distance = 12; retainedOk && distance > 0; --distance) {
                HASH_KEY key;
                bool checked = false;
                retainedOk = retained->mate_history_key_and_check(distance, key, checked);
                if (retainedOk)
                    retainedTrace.emplace_back(key, (distance & 1) ? ~retained->side_to_move()
                                                                  : retained->side_to_move(), checked);
            }
            ExactRepetitionHistory retainedPath;
            if (retainedOk) {
                retainedTrace.emplace_back(*retained);
                retainedOk = retainedPath.start(*retained, retainedTrace, 12, 1) == HistoryStatus::Fourfold
                    && retainedPath.last_fourfold_check() == FourfoldCheck::BlackOnly;
            }
            while (!played.empty()) { root->undo_move(played.back()); played.pop_back(); }
            tester.test("GPS fresh root detects continuous-check repetition at ply twelve",
                        set && valid && retainedOk && check == FourfoldCheck::BlackOnly && root->sfen() == initial);
        }
        {
            auto historyPos = std::make_unique<Position>();
            const bool positionSet = !historyPos->set_hirate().has_value();
            const auto move = USIEngine::to_move(*historyPos, "7g7f");
            historyPos->do_move(move);
            const auto before = historyPos->sfen();
            const auto key = historyPos->key();
            Record root(historyPos->hand_of(BLACK), historyPos->hand_of(WHITE));
            root.proof_disproof = ProofDisproof::checkmate();
            root.set_proof_pieces(HAND_ZERO);
            RecordTable records(WHITE);
            ProofTreeTraversal traversal;
            const ProofTreeConfig strict{true, true, false, true, true, true, true, true};
            const auto line = traversal.run(*historyPos, records, root, 11, 100000, nullptr, strict);
            std::atomic<bool> stopHistory{true};
            const auto stopped = traversal.run(*historyPos, records, root, 11, 100000, &stopHistory, strict);
            auto searchConfig = dagOracleConfig;
            searchConfig.short_search.proof_tree_require_shortest = true;
            ExperimentalSolver historySolver;
            const auto search = run_engine_search(*historyPos, historySolver, searchConfig);
            tester.test("GPS precise proof rejects prior history without altering the position",
                        positionSet && move.is_ok() && historyPos->rep_window() > 0
                        && line.status == ProofLineStatus::HistoryUnsupported && line.moves.empty()
                        && stopped.status == ProofLineStatus::Stopped
                        && search.search.status == ExperimentalStatus::Unsupported
                        && search.search.nodes == 0 && search.result.status == EngineResultStatus::Unknown
                        && historyPos->key() == key && historyPos->sfen() == before);
        }
        {
            auto elevenPos = std::make_unique<Position>();
            const bool positionSet = !elevenPos->set("lnR4n1/4gkg+L1/p+L4pp1/4p4/3G3P1/4P1Pn1/PP1P1PN1+B/2+s2GS1p/L3K2Rb b 2S6P 87").has_value();
            const auto before = elevenPos->sfen();
            const auto key = elevenPos->key();
            Record root(elevenPos->hand_of(BLACK), elevenPos->hand_of(WHITE));
            root.proof_disproof = ProofDisproof::checkmate();
            root.set_proof_pieces(HAND_ZERO);
            RecordTable records(BLACK);
            ProofTreeTraversal traversal;
            const ProofTreeConfig precise{true, true, false, true, true, true, true};
            const auto line = traversal.run(*elevenPos, records, root, 11, 1000000, nullptr, precise);
            const auto required = traversal.nodes_searched();
            const auto limited = traversal.run(*elevenPos, records, root, 11, required ? required - 1 : 0, nullptr, precise);
            std::atomic<bool> stop{true};
            const auto stopped = traversal.run(*elevenPos, records, root, 11, 1000000, &stop, precise);
            tester.test("GPS eleven-ply proof checks all defenses and respects limits",
                        positionSet && line.status == ProofLineStatus::Complete && line.moves.size() == 11
                        && limited.status == ProofLineStatus::NodeLimit && stopped.status == ProofLineStatus::Stopped
                        && elevenPos->key() == key && elevenPos->sfen() == before);
        }
        {
            auto ninePos = std::make_unique<Position>();
            const bool positionSet = !ninePos->set("2r2g1nl/lP4sP1/3pk3p/2P1p1Pp1/3n5/p3P4/3PSPN1P/2sKGpR2/LN3g2L w BS4Pbg 90").has_value();
            const auto before = ninePos->sfen();
            const auto key = ninePos->key();
            Record root(ninePos->hand_of(BLACK), ninePos->hand_of(WHITE));
            root.proof_disproof = ProofDisproof::checkmate();
            root.set_proof_pieces(HAND_ZERO);
            RecordTable records(WHITE);
            ProofTreeTraversal traversal;
            const ProofTreeConfig precise{true, true, false, true, true, true};
            const auto line = traversal.run(*ninePos, records, root, 9, 1000000, nullptr, precise);
            const auto required = traversal.nodes_searched();
            const ProofTreeConfig strictFive{true, true, false, true, false, false, false, true};
            const auto unverified = traversal.run(*ninePos, records, root, 9, 1000000, nullptr, strictFive);
            const ProofTreeConfig strictNine{true, true, false, true, true, true, false, true};
            const auto verified = traversal.run(*ninePos, records, root, 9, 1000000, nullptr, strictNine);
            const auto preferred = USIEngine::to_move(*ninePos, "B*7i");
            root.best_move = preferred;
            const ProofTreeConfig ordered{true, true, false, true, true, true, false, true, true};
            const auto orderedLine = traversal.run(*ninePos, records, root, 9, 1000000, nullptr, ordered);
            root.best_move = Move::null();
            const auto invalidCandidate = traversal.run(*ninePos, records, root, 9, 1000000, nullptr, ordered);
            bool storedDescendant = false;
            if (line.moves.size() >= 2)
            {
                ninePos->do_move(line.moves[0]);
                ninePos->do_move(line.moves[1]);
                const auto checks = generate_check_moves(*ninePos).moves;
                if (checks.size() >= 2)
                {
                    Record hint(ninePos->hand_of(BLACK), ninePos->hand_of(WHITE));
                    hint.proof_disproof = ProofDisproof::checkmate();
                    hint.set_proof_pieces(HAND_ZERO);
                    hint.best_move = checks.back();
                    storedDescendant = records.store(ninePos->board_key(), hint);
                }
                ninePos->undo_move(line.moves[1]);
                ninePos->undo_move(line.moves[0]);
            }
            const auto descendantLine = traversal.run(*ninePos, records, root, 9, 1000000, nullptr, ordered);
            const auto descendantOrders = traversal.descendant_proof_orders();
            auto noTreeConfig = dagOracleConfig;
            noTreeConfig.proof_tree_node_limit = 0;
            noTreeConfig.short_search.proof_tree_require_shortest = true;
            ExperimentalSolver noTreeSolver;
            const auto noTree = run_engine_search(*ninePos, noTreeSolver, noTreeConfig);
            const auto limited = traversal.run(*ninePos, records, root, 9, required ? required - 1 : 0, nullptr, precise);
            std::atomic<bool> stop{true};
            const auto stopped = traversal.run(*ninePos, records, root, 9, 1000000, &stop, precise);
            tester.test("GPS nine-ply proof checks all defenses and respects limits",
                        positionSet && line.status == ProofLineStatus::Complete && line.moves.size() == 9
                        && unverified.status == ProofLineStatus::MissingProof && unverified.moves.empty()
                        && verified.status == ProofLineStatus::Complete && verified.moves == line.moves
                        && orderedLine.status == ProofLineStatus::Complete && orderedLine.moves.size() == 9
                        && orderedLine.moves.front() == preferred
                        && storedDescendant && descendantOrders > 0
                        && descendantLine.status == ProofLineStatus::Complete && descendantLine.moves.size() == 9
                        && invalidCandidate.status == ProofLineStatus::Complete && invalidCandidate.moves == line.moves
                        && noTree.search.record.proof_disproof.is_checkmate_success()
                        && noTree.result.status == EngineResultStatus::Unknown
                        && limited.status == ProofLineStatus::NodeLimit && stopped.status == ProofLineStatus::Stopped
                        && ninePos->key() == key && ninePos->sfen() == before);
        }
        {
            auto sevenPos = std::make_unique<Position>();
            const bool positionSet = !sevenPos->set("lnS2R1nl/1p1+S5/1kp1ppp1b/p2p4p/7p1/2rGKP2P/PPNP5/3S+b4/L1G5L b GSgn4p 75").has_value();
            const auto before = sevenPos->sfen();
            const auto key = sevenPos->key();
            Record root(sevenPos->hand_of(BLACK), sevenPos->hand_of(WHITE));
            root.proof_disproof = ProofDisproof::checkmate();
            root.set_proof_pieces(HAND_ZERO);
            RecordTable records(BLACK);
            ProofTreeTraversal traversal;
            const ProofTreeConfig precise{true, false, false, true, true};
            const auto line = traversal.run(*sevenPos, records, root, 7, 1000000, nullptr, precise);
            const auto required = traversal.nodes_searched();
            const ProofTreeConfig cached{true, true, false, true, true};
            const auto cachedLine = traversal.run(*sevenPos, records, root, 7, 1000000, nullptr, cached);
            const auto cacheHits = traversal.short_mate_cache_hits();
            const auto threeCacheHits = traversal.three_ply_cache_hits();
            const auto limited = traversal.run(*sevenPos, records, root, 7, required ? required - 1 : 0, nullptr, precise);
            std::atomic<bool> stop{true};
            const auto stopped = traversal.run(*sevenPos, records, root, 7, 1000000, &stop, precise);
            tester.test("GPS seven-ply proof checks all defenses and respects limits",
                        positionSet && line.status == ProofLineStatus::Complete && line.moves.size() == 7
                        && cachedLine.status == ProofLineStatus::Complete && cachedLine.moves == line.moves && cacheHits > 0
                        && threeCacheHits > 0
                        && limited.status == ProofLineStatus::NodeLimit && stopped.status == ProofLineStatus::Stopped
                        && sevenPos->key() == key && sevenPos->sfen() == before);
        }
        {
            auto fivePos = std::make_unique<Position>();
            const bool positionSet = !fivePos->set("l4k1nl/4g1g2/p5sp1/PBpsp1p2/5P1Pp/3p2P2/N1P1PSN2/4N4/L3K1S+rL w Br2g5p 88").has_value();
            const auto before = fivePos->sfen();
            const auto key = fivePos->key();
            auto fiveConfig = dagOracleConfig;
            fiveConfig.proof_tree_node_limit = 100000;
            fiveConfig.short_search.shorten_proof_tree = true;
            fiveConfig.short_search.proof_tree_five_ply_root = true;
            ExperimentalSolver fiveSolver;
            const auto five = run_engine_search(*fivePos, fiveSolver, fiveConfig);
            tester.test("GPS proof tree finds a five-ply line against all defenses",
                        positionSet && five.result.status == EngineResultStatus::Mate
                        && five.result.line.size() == 5 && five.search.proof_tree_nodes > 0
                        && five.search.proof_tree_nodes <= fiveConfig.proof_tree_node_limit
                        && fivePos->key() == key && fivePos->sfen() == before);
            Record missingMove(fivePos->hand_of(BLACK), fivePos->hand_of(WHITE));
            missingMove.proof_disproof = ProofDisproof::checkmate();
            missingMove.set_proof_pieces(HAND_ZERO);
            RecordTable emptyRecords(WHITE);
            ProofTreeTraversal traversal;
            const ProofTreeConfig precise{true, false, false, true};
            const auto direct = traversal.run(*fivePos, emptyRecords, missingMove, 5, 100000, nullptr, precise);
            const auto required = traversal.nodes_searched();
            const auto exact = traversal.run(*fivePos, emptyRecords, missingMove, 5, required, nullptr, precise);
            const auto limited = traversal.run(*fivePos, emptyRecords, missingMove, 5, required ? required - 1 : 0,
                                               nullptr, precise);
            std::atomic<bool> stopFive{true};
            const auto stopped = traversal.run(*fivePos, emptyRecords, missingMove, 5, 100000, &stopFive, precise);
            tester.test("GPS five-ply proof respects limits and restores the position",
                        direct.status == ProofLineStatus::Complete && direct.moves.size() == 5 && required > 0
                        && exact.status == ProofLineStatus::Complete && exact.moves == direct.moves
                        && limited.status == ProofLineStatus::NodeLimit && stopped.status == ProofLineStatus::Stopped
                        && fivePos->key() == key && fivePos->sfen() == before);
        }
        {
            auto threePos = std::make_unique<Position>();
            const bool positionSet = !threePos->set("l1B4nl/7g1/p1+NppSpkp/7p1/1P+b1S4/8P/2N1PSP2/+r3g4/6KNL w GL2Prgs6p 100").has_value();
            const auto before = threePos->sfen();
            const auto key = threePos->key();
            auto config = dagOracleConfig;
            config.short_search.three_ply_root = true;
            config.short_search.shorten_proof_tree = true;
            config.short_search.proof_tree_five_ply_root = true;
            config.proof_tree_node_limit = 100000;
            ExperimentalSolver solver;
            const auto result = run_engine_search(*threePos, solver, config);
            tester.test("GPS precise tree solves a three-ply dataset position",
                        positionSet && result.result.status == EngineResultStatus::Mate
                        && result.result.line.size() == 3 && result.search.short_search_nodes > 0
                        && result.search.nodes <= config.nodes_limit
                        && threePos->key() == key && threePos->sfen() == before);
        }
        const auto dagOracle = run_engine_search(pos, experimental, dagOracleConfig);
        tester.test("GPS DAG tracing and oracle verification work together",
                    dagOracle.search.status == ExperimentalStatus::Complete
                    && dagOracle.result.status == EngineResultStatus::Mate
                    && dagOracle.search.dag_final_found + dagOracle.search.dag_self_found > 0
                    && dagOracle.search.grandparent_oracle_proven > 0
                    && pos.key() == dagOracleKey && pos.sfen() == dagOracleSfen);
        {
            pos_init("GR7/r8/k8/N8/3l5/9/9/9/5K3 b P 1");
            const auto cacheSfen = pos.sfen();
            const auto cacheKey = pos.key();
            auto cacheConfig = dagOracleConfig;
            cacheConfig.proof_tree_node_limit = 100000;
            cacheConfig.short_search.shorten_proof_tree = true;
            const auto withoutCache = run_engine_search(pos, experimental, cacheConfig);
            cacheConfig.short_search.cache_proof_short_mate = true;
            const auto withCache = run_engine_search(pos, experimental, cacheConfig);
            std::atomic<bool> cacheStop{true};
            const auto stoppedCache = run_engine_search(pos, experimental, cacheConfig, &cacheStop);
            const auto repeatedCache = run_engine_search(pos, experimental, cacheConfig);
            tester.test("GPS proof tree reuses completed one-ply checks",
                        withoutCache.result.status == EngineResultStatus::Mate
                        && withCache.result.status == withoutCache.result.status
                        && withCache.result.line == withoutCache.result.line
                        && withCache.search.nodes == withoutCache.search.nodes
                        && withoutCache.search.proof_tree_cache_hits == 0
                        && withCache.search.proof_tree_cache_hits > 0
                        && withCache.search.proof_tree_nodes < withoutCache.search.proof_tree_nodes
                        && stoppedCache.result.status == EngineResultStatus::Stopped
                        && repeatedCache.result.line == withCache.result.line
                        && repeatedCache.search.proof_tree_cache_hits == withCache.search.proof_tree_cache_hits
                        && repeatedCache.search.proof_tree_nodes == withCache.search.proof_tree_nodes
                        && pos.key() == cacheKey && pos.sfen() == cacheSfen);
        }
        // 合流と証明再利用が成功した後、両表を回収して容量またはノードの上限で戻る局面。
        pos_init("Skg1n4/3L5/9/2BR5/9/9/9/8K/9 b P 1");
        const auto dagOracleGcSfen = pos.sfen();
        const auto dagOracleGcKey = pos.key();
        dagOracleConfig.table_limits.position_record_bytes = 65536;
        dagOracleConfig.table_limits.path_record_bytes = 65536;
        dagOracleConfig.table_limits.path_twin_bytes = 65536;
        dagOracleConfig.path_collection = {128, 64};
        dagOracleConfig.record_collection = {128, 64, 10};
        const auto dagOracleGc = run_engine_search(pos, experimental, dagOracleConfig);
        tester.test("GPS DAG tracing and oracle verification survive table collection",
                    (dagOracleGc.search.status == ExperimentalStatus::TableLimit
                     || dagOracleGc.search.status == ExperimentalStatus::NodeLimit)
                    && dagOracleGc.result.status == EngineResultStatus::Unknown
                    && dagOracleGc.search.dag_final_found > 0
                    && dagOracleGc.search.grandparent_oracle_proven > 0
                    && dagOracleGc.search.path_records_collected > 0 && dagOracleGc.search.records_collected > 0
                    && pos.key() == dagOracleGcKey && pos.sfen() == dagOracleGcSfen);
#if !defined(__EMSCRIPTEN__)
        // 探索中の停止後、同じ探索器と局面を再び使っても結果が変わらない。
        std::atomic<std::uint64_t> dagOracleProgress{0};
        std::atomic<bool> dagOracleStop{false}, dagOracleDone{false};
        TableMemoryProgress dagOracleMemory;
        EngineSearchResult dagOracleInterrupted;
        std::thread dagOracleWorker([&] {
            dagOracleInterrupted = run_engine_search(pos, experimental, dagOracleConfig, &dagOracleStop,
                                                       &dagOracleProgress, &dagOracleMemory);
            dagOracleDone.store(true, std::memory_order_release);
        });
        while (dagOracleProgress.load(std::memory_order_relaxed) < 100
               && !dagOracleDone.load(std::memory_order_acquire))
            std::this_thread::yield();
        dagOracleStop.store(true, std::memory_order_relaxed);
        dagOracleWorker.join();
        const auto dagOracleAfterStop = run_engine_search(pos, experimental, dagOracleConfig);
        tester.test("GPS combined search restores state after a live stop",
                    (dagOracleInterrupted.search.status == ExperimentalStatus::Stopped
                     || dagOracleInterrupted.search.status == ExperimentalStatus::TableLimit)
                    && dagOracleInterrupted.result.status != EngineResultStatus::Mate
                    && dagOracleInterrupted.search.nodes >= 100
                    && dagOracleProgress.load(std::memory_order_relaxed) == dagOracleInterrupted.search.nodes
                    && dagOracleMemory.position.load(std::memory_order_relaxed) == 0
                    && dagOracleMemory.path.load(std::memory_order_relaxed) == 0
                    && dagOracleMemory.twin.load(std::memory_order_relaxed) == 0
                    && dagOracleAfterStop.search.status == dagOracleGc.search.status
                    && dagOracleAfterStop.search.nodes == dagOracleGc.search.nodes
                    && dagOracleAfterStop.result.status == dagOracleGc.result.status
                    && pos.key() == dagOracleGcKey && pos.sfen() == dagOracleGcSfen);
#endif // !defined(__EMSCRIPTEN__)
        pos_init("9/9/9/9/9/4K4/6p2/4k1G1R/R8 b p 1");
        const auto partialThreeSfen = pos.sfen();
        const auto partialThreeKey = pos.key();
        ShortSearchConfig partialThreeConfig;
        partialThreeConfig.osl_partial_defense = true;
        partialThreeConfig.defense_children = true;
        partialThreeConfig.cache_defense_children = true;
        partialThreeConfig.defense_three_ply = true;
        partialThreeConfig.defense_three_ply_node_limit = 64;
        partialThreeConfig.defense_three_ply_total_limit = 256;
        const auto partialThree = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, partialThreeConfig);
        const auto partialThreeResult = make_engine_result(pos, partialThree);
        tester.test("GPS partial defense combines three-ply proofs and widening",
                    partialThree.status == ExperimentalStatus::Complete
                    && partialThree.record.proof_disproof.is_checkmate_success()
                    && partialThree.partial_defense_nodes > 0 && partialThree.partial_defense_widened > 0
                    && partialThree.defense_three_ply_calls > 0 && partialThree.defense_three_ply_proven > 0
                    && partialThreeResult.status == EngineResultStatus::Mate
                    && pos.key() == partialThreeKey && pos.sfen() == partialThreeSfen);
#if defined(USE_MATE_DFPN)
        ExperimentalEngineSolver stagedThreeInterface(ExperimentalEngineMode::StagedThree);
        stagedThreeInterface.alloc(8);
        stagedThreeInterface.set_max_game_ply(pos.game_ply() + 49);
        const auto stagedThreeMove = stagedThreeInterface.mate_dfpn(pos, 5000);
        tester.test("GPS staged three-ply engine adapter uses the tested configuration",
                    stagedThreeMove.is_ok() && !partialThree.line.moves.empty()
                    && stagedThreeMove == partialThree.line.moves.front()
                    && stagedThreeInterface.get_pv() == partialThree.line.moves
                    && stagedThreeInterface.get_nodes_searched() == partialThree.nodes
                    && pos.key() == partialThreeKey && pos.sfen() == partialThreeSfen);
#endif // defined(USE_MATE_DFPN)
        // 同じ局面でも短手数探索の併用により循環扱いになることがある。
        // 循環を根の不詰証明として返さないことを確認する。
        pos_init(partialNoMateSfen);
        const auto partialThreeLoop = experimental.search(pos, 50000, 50, 0, nullptr, {}, {}, {}, partialThreeConfig);
        const auto partialThreeLoopResult = make_engine_result(pos, partialThreeLoop);
        tester.test("GPS partial defense with three-ply search handles a loop conservatively",
                    partialThreeLoop.status == ExperimentalStatus::Complete
                    && partialThreeLoop.record.proof_disproof.is_loop_detection()
                    && partialThreeLoop.record.node_count > 0
                    && partialThreeLoop.defense_loop_saves > 0
                    && partialThreeLoopResult.status == EngineResultStatus::Unknown
                    && pos.key() == partialNoMateKey && pos.sfen() == partialNoMateSfen);
        auto oslLoopConfig = partialThreeConfig;
        oslLoopConfig.osl_fixed_depth_estimate = true;
        const auto oslLoop = experimental.search(pos, 50000, 50, 0, nullptr, {}, {}, {}, oslLoopConfig);
        tester.test("GPS OSL loop does not save parent position record",
                    oslLoop.status == ExperimentalStatus::Complete
                    && oslLoop.record.proof_disproof.is_loop_detection()
                    && oslLoop.defense_loop_saves == 0
                    && make_engine_result(pos, oslLoop).status == EngineResultStatus::Unknown
                    && pos.key() == partialNoMateKey && pos.sfen() == partialNoMateSfen);
        pos_init(noMateSfen);
#if defined(USE_MATE_DFPN)
        ExperimentalEngineSolver noMateInterface;
        noMateInterface.alloc_by_nodes_limit(1024);
        const auto interfaceNoMate = noMateInterface.mate_dfpn(pos, 10000);
        tester.test("GPS experimental engine solver returns proven no-mate",
                    interfaceNoMate == Move::null() && noMateInterface.get_pv().empty()
                    && !noMateInterface.is_out_of_memory() && noMateInterface.get_nodes_searched() > 0
                    && pos.key() == noMateKey && pos.sfen() == noMateSfen);
#endif // defined(USE_MATE_DFPN)
        {
            auto cyclePos = std::make_unique<Position>();
            const bool positionSet = !cyclePos->set("9/9/k8/9/9/K1b6/9/b8/9 w P 7").has_value();
            const auto cycleSfen = cyclePos->sfen();
            const auto cycleKey = cyclePos->key();
            RecordTable cycleRecords(WHITE);
            const char* tokens[] = {"7f8g", "9f8e", "8g7f", "8e9f"};
            std::vector<Move> played;
            bool stored = positionSet;
            for (const char* token : tokens)
            {
                const Move move = USIEngine::to_move(*cyclePos, token);
                if (!move.is_ok() || !cyclePos->pseudo_legal(move, true) || !cyclePos->legal(move))
                {
                    stored = false;
                    break;
                }
                Record record(cyclePos->hand_of(BLACK), cyclePos->hand_of(WHITE));
                record.proof_disproof = ProofDisproof::checkmate();
                record.set_proof_pieces(HAND_ZERO);
                if (cyclePos->side_to_move() == WHITE) record.best_move = move;
                stored = cycleRecords.store(cyclePos->board_key(), record) && stored;
                cyclePos->do_move(move);
                played.push_back(move);
            }
            while (!played.empty()) { cyclePos->undo_move(played.back()); played.pop_back(); }
            const auto root = cycleRecords.probe(cyclePos->board_key(), cyclePos->hand_of(BLACK),
                                                 cyclePos->hand_of(WHITE));
            const auto line = reconstruct_proof_line(*cyclePos, cycleRecords, root, 50);
            const auto limited = reconstruct_proof_line(*cyclePos, cycleRecords, root, 4);
            tester.test("GPS simple proof line detects repeated records",
                        stored && line.status == ProofLineStatus::Cycle && line.moves.size() == 4
                        && limited.status == ProofLineStatus::PlyLimit && limited.moves.size() == 4
                        && cyclePos->key() == cycleKey && cyclePos->sfen() == cycleSfen);
        }
        {
            auto rootPos = std::make_unique<Position>();
            const bool positionSet = !rootPos->set("6k1G/4+R3+L/9/6K2/8B/9/9/9/9 b P 5").has_value();
            const auto original = rootPos->sfen();
            const auto originalKey = rootPos->key();
            RecordTable table(BLACK);
            BoundedArena sharedProofArena(8 * 1024 * 1024);
            ConcurrentPositionRecordTable sharedProofTable(sharedProofArena, true);
            SharedPositionRecordView sharedProofView(sharedProofTable, BLACK);
            Record root(rootPos->hand_of(BLACK), rootPos->hand_of(WHITE));
            root.proof_disproof = ProofDisproof::checkmate();
            root.set_proof_pieces(HAND_ZERO);
            root.best_move = USIEngine::to_move(*rootPos, "1e4b");
            Record storedRoot = root;
            storedRoot.best_move = USIEngine::to_move(*rootPos, "1e4b+");
            bool stored = positionSet && table.store(rootPos->board_key(), storedRoot)
                        && sharedProofView.store(rootPos->board_key(), storedRoot);
            std::vector<Move> played;
            for (const char* token : {"1e4b", "3a3b", "4b1e", "3b3a"})
            {
                Move move = USIEngine::to_move(*rootPos, token);
                if (!move.is_ok() || !rootPos->pseudo_legal(move, true) || !rootPos->legal(move))
                {
                    stored = false;
                    break;
                }
                if (!played.empty())
                {
                    Record child(rootPos->hand_of(BLACK), rootPos->hand_of(WHITE));
                    child.proof_disproof = ProofDisproof::checkmate();
                    child.set_proof_pieces(HAND_ZERO);
                    if (rootPos->side_to_move() == BLACK) child.best_move = move;
                    stored = table.store(rootPos->board_key(), child) && stored;
                    stored = sharedProofView.store(rootPos->board_key(), child) && stored;
                }
                rootPos->do_move(move);
                played.push_back(move);
            }
            while (!played.empty()) { rootPos->undo_move(played.back()); played.pop_back(); }
            const auto simple = reconstruct_proof_line(*rootPos, table, root, 20);
            ProofTreeTraversal tree;
            const auto full = tree.run(*rootPos, table, root, 20, 1000);
            const auto sharedSimple = reconstruct_proof_line(*rootPos, sharedProofView, root, 20);
            BasicProofTreeTraversal<SharedPositionRecordView> sharedTree;
            const auto sharedFull = sharedTree.run(*rootPos, sharedProofView, root, 20, 1000);
            ExperimentalResult result;
            result.status = ExperimentalStatus::Complete;
            result.record = root;
            result.line = full;
            const auto engineResult = make_engine_result(*rootPos, result);
            tester.test("GPS proof reconstruction distinguishes a changed root move",
                        stored && simple.status == ProofLineStatus::Complete && simple.moves.size() == 5
                        && full.status == ProofLineStatus::Complete && full.moves == simple.moves
                        && sharedSimple.status == simple.status && sharedSimple.moves == simple.moves
                        && sharedFull.status == full.status && sharedFull.moves == full.moves
                        && sharedTree.nodes_searched() == tree.nodes_searched()
                        && engineResult.status == EngineResultStatus::Mate && engineResult.line == full.moves
                        && rootPos->key() == originalKey && rootPos->sfen() == original);
            const auto shallow = tree.run(*rootPos, table, root, 3, 1000);
            const auto retried = tree.run(*rootPos, table, root, 3, 1000, nullptr, {false, false, true});
            const auto retryAttempts = tree.oracle_attempts();
            const auto retryMoves = tree.oracle_moves();
            const auto retryNodes = tree.nodes_searched();
            const auto retryLimited = tree.run(*rootPos, table, root, 3, retryNodes - 1,
                                                nullptr, {false, false, true});
            tester.test("GPS proof tree retries a different same-board oracle",
                        shallow.status == ProofLineStatus::PlyLimit && retried.status == ProofLineStatus::Complete
                        && retried.moves.size() == 1 && retried.moves.front() == storedRoot.best_move
                        && retryAttempts > 0 && retryMoves > 0 && retryNodes > 0
                        && retryLimited.status == ProofLineStatus::NodeLimit
                        && rootPos->key() == originalKey && rootPos->sfen() == original);
            const bool cycleStored = table.store(rootPos->board_key(), root);
            const auto simpleCycle = reconstruct_proof_line(*rootPos, table, root, 20);
            const auto fullCycle = tree.run(*rootPos, table, root, 20, 1000);
            result.line = fullCycle;
            const auto unknownResult = make_engine_result(*rootPos, result);
            tester.test("GPS proof reconstruction rejects an unchanged repeated record",
                        cycleStored && simpleCycle.status == ProofLineStatus::Cycle
                        && fullCycle.status == ProofLineStatus::Cycle
                        && unknownResult.status == EngineResultStatus::Unknown
                        && rootPos->key() == originalKey && rootPos->sfen() == original);
        }
        const Move sentinelDestination(u32(SQ_NB) + (u32(SQ_55) << 7) + (u32(B_ROOK) << 16));
        const Move sentinelOrigin(u32(SQ_55) + (u32(SQ_NB) << 7) + (u32(B_ROOK) << 16));
        bool rejectedSentinels = true;
        for (Move invalid : {sentinelDestination, sentinelOrigin})
        {
            Record invalidProof(pos.hand_of(BLACK), pos.hand_of(WHITE));
            invalidProof.proof_disproof = ProofDisproof::checkmate();
            invalidProof.set_proof_pieces(HAND_ZERO);
            invalidProof.best_move = invalid;
            RecordTable emptyTable(BLACK);
            const auto invalidLine = reconstruct_proof_line(pos, emptyTable, invalidProof, 3);
            ProofTreeTraversal tree;
            const auto invalidTree = tree.run(pos, emptyTable, invalidProof, 3, 1000);
            RecordTable oracleTable(BLACK);
            oracleTable.store(pos.board_key(), invalidProof);
            OracleProofVerifier verifier;
            const auto invalidOracle = verifier.verify(pos, oracleTable, 1000, 3);
            ExperimentalResult invalidResult;
            invalidResult.status = ExperimentalStatus::Complete;
            invalidResult.record = invalidProof;
            invalidResult.line.status = ProofLineStatus::Complete;
            invalidResult.line.moves = {invalid};
            rejectedSentinels &= !well_formed_oracle_move(invalid)
                              && invalidLine.status == ProofLineStatus::InvalidMove
                              && invalidTree.status == ProofLineStatus::InvalidMove
                              && invalidOracle.status == OracleVerifyStatus::Incomplete
                              && !adjust_oracle_check(pos, invalid).is_ok()
                              && make_engine_result(pos, invalidResult).status == EngineResultStatus::Unknown;
        }
        tester.test("GPS proof validation rejects sentinel squares in stored moves",
                    rejectedSentinels && pos.key() == noMateKey && pos.sfen() == noMateSfen);
        const auto noMateEngineResult = make_engine_result(pos, experimentalNoMate);
        auto loopResult = experimentalNoMate;
        loopResult.record.proof_disproof = ProofDisproof::loop_detection();
        const auto loopEngineResult = make_engine_result(pos, loopResult);
        loopResult.record.proof_disproof = ProofDisproof::attack_back();
        const auto attackBackResult = make_engine_result(pos, loopResult);
        loopResult.record.proof_disproof = ProofDisproof::pawn_checkmate();
        const auto pawnFoulResult = make_engine_result(pos, loopResult);
        tester.test("GPS engine result distinguishes no-mate and uncertain outcomes",
                    noMateEngineResult.status == EngineResultStatus::NoMate
                    && loopEngineResult.status == EngineResultStatus::Unknown
                    && attackBackResult.status == EngineResultStatus::Unknown
                    && pawnFoulResult.status == EngineResultStatus::NoMate
                    && pos.key() == noMateKey && pos.sfen() == noMateSfen);
        pos_init("4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1");
        const auto mateSfen = pos.sfen();
        const auto mateKey = pos.key();
        const auto verifiedImmediate = proof_line_mate_in_one(pos);
        tester.test("GPS proof-line mate probe restores position",
                    verifiedImmediate.is_ok() && pos.pseudo_legal(verifiedImmediate, true)
                    && pos.legal(verifiedImmediate) && pos.gives_check(verifiedImmediate)
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        Record proofWithoutMove(pos.hand_of(BLACK), pos.hand_of(WHITE));
        proofWithoutMove.proof_disproof = ProofDisproof::checkmate();
        RecordTable emptyMateTable(BLACK);
        const auto directRecovered = reconstruct_proof_line(pos, emptyMateTable, proofWithoutMove, 1);
        ProofTreeTraversal immediateTree;
        const auto treeRecovered = immediateTree.run(pos, emptyMateTable, proofWithoutMove, 1, 10);
        const auto treeRecoveredNodes = immediateTree.nodes_searched();
        const auto treeLimited = immediateTree.run(pos, emptyMateTable, proofWithoutMove, 1, 1);
        const auto treeLimitedNodes = immediateTree.nodes_searched();
        Record noTreeProof(pos.hand_of(BLACK), pos.hand_of(WHITE));
        immediateTree.run(pos, emptyMateTable, noTreeProof, 1, 10);
        const auto treeResetNodes = immediateTree.nodes_searched();
        tester.test("GPS proof lines recover verified mate when stored move is missing",
                    directRecovered.status == ProofLineStatus::Complete
                    && directRecovered.moves.size() == 1 && directRecovered.moves[0] == verifiedImmediate
                    && treeRecovered.status == ProofLineStatus::Complete
                    && treeRecoveredNodes > 0 && treeRecoveredNodes <= 10
                    && treeLimitedNodes == 1 && treeResetNodes == 0
                    && treeRecovered.moves.size() == 1 && treeRecovered.moves[0] == verifiedImmediate
                    && treeLimited.status == ProofLineStatus::NodeLimit
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        const auto quickMate = find_one_ply_mate_quick(pos, 10000);
        const auto quickLimit = find_one_ply_mate_quick(pos, 0);
        std::atomic<bool> quickStop{true};
        const auto quickStopped = find_one_ply_mate_quick(pos, 10000, &quickStop);
        tester.test("GPS quick one-ply proof is verified and bounded",
                    quickMate.status == ShortMateStatus::Found && quickMate.nodes == 1 && quickMate.proof_plies == 1
                    && quickMate.record.proof_disproof.is_checkmate_success()
                    && quickMate.record.pieces_type == RecordBase::PiecesType::Proof
                    && quickLimit.status == ShortMateStatus::NodeLimit && quickLimit.nodes == 0
                    && quickStopped.status == ShortMateStatus::Stopped && quickStopped.nodes == 0
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        Move alternateCheck = Move::none();
        for (Move check : generate_check_moves(pos).moves)
        {
            pos.do_move(check);
            const bool hasEscape = MoveList<LEGAL_ALL>(pos).size() != 0;
            pos.undo_move(check);
            if (hasEscape)
            {
                alternateCheck = check;
                break;
            }
        }
        Record proofWithLongerMove = proofWithoutMove;
        proofWithLongerMove.best_move = alternateCheck;
        const auto shortened = immediateTree.run(pos, emptyMateTable, proofWithLongerMove, 1, 1000,
                                                  nullptr, {true});
        const auto shortenedLimited = immediateTree.run(pos, emptyMateTable, proofWithLongerMove, 1, 1,
                                                         nullptr, {true});
        const auto withoutShortening = immediateTree.run(pos, emptyMateTable, proofWithLongerMove, 1, 1000);
        tester.test("GPS proof tree optionally prefers a shorter mate",
                    alternateCheck.is_ok() && shortened.status == ProofLineStatus::Complete
                    && shortened.moves.size() == 1 && shortened.moves[0] == verifiedImmediate
                    && shortenedLimited.status == ProofLineStatus::NodeLimit
                    && withoutShortening.status == ProofLineStatus::PlyLimit
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        const auto shortMate = find_one_ply_mate(pos, 10000);
        CheckMoves shortChecks;
        std::vector<EscapeMoves> shortEscapes;
        const auto cachedShortMate = find_one_ply_mate(pos, 10000, nullptr, {}, nullptr, &shortChecks, &shortEscapes);
        tester.test("GPS one-ply existence check agrees with full escape generation",
                    cachedShortMate.status == shortMate.status && cachedShortMate.nodes == shortMate.nodes
                    && cachedShortMate.record.proof_disproof == shortMate.record.proof_disproof
                    && cachedShortMate.record.best_move == shortMate.record.best_move
                    && cachedShortMate.record.proof_pieces() == shortMate.record.proof_pieces()
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        const auto shortLimited = find_one_ply_mate(pos, 0);
        std::atomic<bool> shortStop{true};
        const auto shortStopped = find_one_ply_mate(pos, 10000, &shortStop);
        tester.test("GPS exhaustive one-ply search returns proof pieces",
                    shortMate.status == ShortMateStatus::Found && shortMate.nodes > 0 && shortMate.proof_plies == 1
                    && shortMate.record.proof_disproof.is_checkmate_success()
                    && shortMate.record.pieces_type == RecordBase::PiecesType::Proof
                    && shortMate.record.best_move.is_ok()
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        tester.test("GPS exhaustive one-ply search honors limits and stop",
                    shortLimited.status == ShortMateStatus::NodeLimit && shortLimited.nodes == 0
                    && shortStopped.status == ShortMateStatus::Stopped && shortStopped.nodes == 0
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        const auto shortExact = find_one_ply_mate(pos, shortMate.nodes);
        const auto shortBefore = find_one_ply_mate(pos, shortMate.nodes - 1);
        tester.test("GPS one-ply search honors the exact node boundary",
                    shortMate.nodes > 0 && shortExact.status == ShortMateStatus::Found
                    && shortExact.nodes == shortMate.nodes
                    && shortBefore.status == ShortMateStatus::NodeLimit
                    && shortBefore.nodes == shortMate.nodes - 1
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        RecordTable transferableProof(BLACK);
        const auto transferableBoard = pos.board_key();
        const bool transferableStored = transferableProof.store(transferableBoard, shortMate.record);
        pos_init("4k4/9/3LGL3/9/9/9/9/9/4K4 b g 1");
        const auto transferredProbe = transferableProof.probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
        const auto transferredMate = find_one_ply_mate(pos, 10000);
        tester.test("GPS one-ply proof reuses mate without unnecessary hand piece",
                    transferableStored && pos.board_key() == transferableBoard
                    && shortMate.record.proof_pieces() == HAND_ZERO
                    && transferredProbe.proof_disproof.is_checkmate_success()
                    && transferredMate.status == ShortMateStatus::Found);
        OracleProofVerifier oracleVerifier;
        const auto transferredSfen = pos.sfen();
        const auto transferredKey = pos.key();
        const auto verifiedOracle = oracleVerifier.verify(pos, transferableProof, 100, 1);
        BoundedArena sharedOracleArena(8 * 1024 * 1024);
        ConcurrentPositionRecordTable sharedOracleTable(sharedOracleArena, true);
        SharedPositionRecordView sharedOracleView(sharedOracleTable, BLACK);
        const bool sharedOracleStored = sharedOracleView.store(transferableBoard, shortMate.record);
        BasicOracleProofVerifier<SharedPositionRecordView> sharedOracleVerifier;
        const auto sharedVerifiedOracle = sharedOracleVerifier.verify(pos, sharedOracleView, 100, 1);
        const auto sharedOracleNodes = sharedOracleVerifier.verify(pos, sharedOracleView, 1, 1);
        const auto sharedOracleDepth = sharedOracleVerifier.verify(pos, sharedOracleView, 100, 0);
        const auto oracleNodes = oracleVerifier.verify(pos, transferableProof, 1, 1);
        const auto oracleDepth = oracleVerifier.verify(pos, transferableProof, 100, 0);
        std::atomic<bool> oracleStop{true};
        const auto oracleStopped = oracleVerifier.verify(pos, transferableProof, 100, 1, &oracleStop);
        tester.test("GPS oracle verifier rechecks one-ply proof and limits",
                    verifiedOracle.status == OracleVerifyStatus::Proven && verifiedOracle.nodes == 2
                    && sharedOracleStored && sharedVerifiedOracle.status == verifiedOracle.status
                    && sharedVerifiedOracle.nodes == verifiedOracle.nodes
                    && sharedVerifiedOracle.record.proof_disproof == verifiedOracle.record.proof_disproof
                    && sharedVerifiedOracle.line == verifiedOracle.line
                    && sharedOracleNodes.status == OracleVerifyStatus::NodeLimit
                    && sharedOracleDepth.status == OracleVerifyStatus::DepthLimit
                    && verifiedOracle.record.proof_disproof.is_checkmate_success()
                    && verifiedOracle.record.pieces_type == RecordBase::PiecesType::Proof
                    && verifiedOracle.line.size() == 1
                    && verifiedOracle.line[0] == verifiedOracle.record.best_move
                    && oracleNodes.status == OracleVerifyStatus::NodeLimit
                    && oracleDepth.status == OracleVerifyStatus::DepthLimit
                    && oracleStopped.status == OracleVerifyStatus::Stopped
                    && pos.key() == transferredKey && pos.sfen() == transferredSfen);
        PathTable ancestorPaths(BLACK);
        OracleVerifyResult rootAncestor;
        {
            NodeVisit visiting(ancestorPaths, pos.board_key(), pos.hand_of(BLACK), 0);
            rootAncestor = oracleVerifier.verify(pos, transferableProof, 100, 1, nullptr, {false, &ancestorPaths});
        }
        const auto noAncestor = oracleVerifier.verify(pos, transferableProof, 100, 1, nullptr, {false, &ancestorPaths});
        OracleVerifyResult leafAncestor, fallbackAncestor;
        {
            const Move mate = verifiedOracle.record.best_move;
            pos.do_move(mate);
            NodeVisit visiting(ancestorPaths, pos.board_key(), pos.hand_of(BLACK), 1);
            pos.undo_move(mate);
            leafAncestor = oracleVerifier.verify(pos, transferableProof, 100, 1, nullptr, {false, &ancestorPaths});
            RecordTable emptyOracle(BLACK);
            fallbackAncestor = oracleVerifier.verify(pos, emptyOracle, 100, 1, nullptr, {true, &ancestorPaths});
        }
        PathTable wrongAttackPaths(WHITE);
        const auto wrongAncestor = oracleVerifier.verify(pos, transferableProof, 100, 1, nullptr,
                                                          {false, &wrongAttackPaths});
        tester.test("GPS oracle verifier respects external search-path loops",
                    rootAncestor.status == OracleVerifyStatus::Incomplete
                    && noAncestor.status == OracleVerifyStatus::Proven
                    && leafAncestor.status == OracleVerifyStatus::Incomplete
                    && fallbackAncestor.status == OracleVerifyStatus::Incomplete
                    && wrongAncestor.status == OracleVerifyStatus::Unsupported
                    && pos.key() == transferredKey && pos.sfen() == transferredSfen);
        pos_init("4k4/9/3LGL3/9/9/9/9/9/4K4 b P 1");
        const auto pawnOracleSfen = pos.sfen();
        const auto pawnOracleKey = pos.key();
        Record pawnFoulOracle(pos.hand_of(BLACK), pos.hand_of(WHITE));
        pawnFoulOracle.proof_disproof = ProofDisproof::checkmate();
        pawnFoulOracle.set_proof_pieces(pos.hand_of(BLACK));
        pawnFoulOracle.best_move = make_move_drop(PAWN, SQ_52, BLACK);
        RecordTable pawnOracleTable(BLACK);
        pawnOracleTable.store(pos.board_key(), pawnFoulOracle);
        const auto pawnOracleResult = oracleVerifier.verify(pos, pawnOracleTable, 100, 1);
        tester.test("GPS oracle verifier does not prove pawn-drop mate",
                    pawnOracleResult.status == OracleVerifyStatus::Incomplete
                    && !pawnOracleResult.record.proof_disproof.is_final()
                    && pos.key() == pawnOracleKey && pos.sfen() == pawnOracleSfen);
#if defined(GPS_DFPN_TRACE_COMPARE)
        OracleVerifierConfig pawnCompareConfig;
        pawnCompareConfig.osl_follow_pawn_foul = true;
        const auto pawnCompare = oracleVerifier.verify(pos, pawnOracleTable, 100, 1, nullptr, pawnCompareConfig);
        tester.test("GPS comparison visits pawn-drop foul but does not prove it",
                    pawnOracleResult.nodes == 1 && pawnCompare.nodes == 2
                    && pawnCompare.status == OracleVerifyStatus::Incomplete
                    && !pawnCompare.record.proof_disproof.is_final()
                    && pos.key() == pawnOracleKey && pos.sfen() == pawnOracleSfen);
#endif
        pos_init(transferredSfen);
        Record invalidOracle = shortMate.record;
        invalidOracle.best_move = Move::none();
        RecordTable invalidOracleTable(BLACK);
        invalidOracleTable.store(transferableBoard, invalidOracle);
        const auto missingOracleMove = oracleVerifier.verify(pos, invalidOracleTable, 100, 3);
        tester.test("GPS oracle verifier rejects a missing candidate move",
                    missingOracleMove.status == OracleVerifyStatus::Incomplete
                    && !missingOracleMove.record.proof_disproof.is_final()
                    && pos.key() == transferredKey && pos.sfen() == transferredSfen);
        pos_init("4k4/9/4P4/9/9/9/9/9/4K4 b G 1");
        const auto requiredGoldBoard = pos.board_key();
        const auto requiredGold = find_one_ply_mate(pos, 10000);
        RecordTable requiredGoldTable(BLACK);
        const bool requiredStored = requiredGoldTable.store(requiredGoldBoard, requiredGold.record);
        pos_init("4k4/9/4P4/9/9/9/9/9/4K4 b g 1");
        const auto withoutGold = requiredGoldTable.probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
        const auto withoutGoldSearch = find_one_ply_mate(pos, 10000);
        tester.test("GPS one-ply proof requires the dropped gold",
                    requiredStored && pos.board_key() == requiredGoldBoard
                    && requiredGold.status == ShortMateStatus::Found
                    && hand_exists(requiredGold.record.proof_pieces(), GOLD)
                    && !withoutGold.proof_disproof.is_checkmate_success()
                    && withoutGoldSearch.status == ShortMateStatus::NotFound);
        pos_init(mateSfen);
        pos_init("4k4/4R4/9/9/9/9/9/9/4K4 b - 1");
        const auto kingCaptureSfen = pos.sfen();
        const auto kingCaptureKey = pos.key();
        ExperimentalResult kingCaptureResult;
        kingCaptureResult.status = ExperimentalStatus::Complete;
        kingCaptureResult.record.proof_disproof = ProofDisproof::checkmate();
        kingCaptureResult.line.status = ProofLineStatus::Complete;
        kingCaptureResult.line.moves = {make_move(SQ_52, SQ_51, B_ROOK)};
        const auto kingCaptureOutput = make_engine_result(pos, kingCaptureResult);
        tester.test("GPS engine result rejects a king capture in a proof line",
                    kingCaptureOutput.status == EngineResultStatus::Unknown
                    && pos.key() == kingCaptureKey && pos.sfen() == kingCaptureSfen);
        pos_init("9/9/9/9/9/9/9/9/4K4 b - 1");
        const auto missingKingResult = make_engine_result(pos, experimentalNoMate);
        Record missingKingProof(pos.hand_of(BLACK), pos.hand_of(WHITE));
        missingKingProof.proof_disproof = ProofDisproof::checkmate();
        RecordTable missingKingTable(BLACK);
        const auto missingKingLine = reconstruct_proof_line(pos, missingKingTable, missingKingProof, 3);
        ProofTreeTraversal missingKingTree;
        const auto missingKingTreeResult = missingKingTree.run(pos, missingKingTable, missingKingProof, 3, 100);
        tester.test("GPS proof validation rejects a missing defending king",
                    missingKingResult.status == EngineResultStatus::Unknown
                    && missingKingLine.status == ProofLineStatus::InvalidMove
                    && missingKingTreeResult.status == ProofLineStatus::InvalidMove);
        pos_init(mateSfen);
        const auto experimentalMate = experimental.search(pos, 10000, 20);
        tester.test("GPS experimental solver finds one-move mate",
                    experimentalMate.status == ExperimentalStatus::Complete
                    && experimentalMate.record.proof_disproof.is_checkmate_success()
                    && experimentalMate.record.best_move.is_ok()
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        std::atomic<std::uint64_t> engineProgress{99};
        const auto engineUnlimited = run_engine_search(pos, experimental, {}, nullptr, &engineProgress);
        const auto engineLimited = run_engine_search(pos, experimental, {1, 20}, nullptr, &engineProgress);
        const auto engineLimitedProgress = engineProgress.load(std::memory_order_relaxed);
        std::atomic<bool> engineStop{true};
        const auto engineStopped = run_engine_search(pos, experimental, {}, &engineStop, &engineProgress);
        const auto engineInvalid = run_engine_search(pos, experimental, {0, -1}, nullptr, &engineProgress);
        tester.test("GPS engine search adapts limits, stop and progress",
                    engineUnlimited.result.status == EngineResultStatus::Mate
                    && engineUnlimited.search.nodes == experimentalMate.nodes
                    && engineLimited.search.status == ExperimentalStatus::NodeLimit
                    && engineLimited.result.status == EngineResultStatus::Unknown
                    && engineLimited.search.nodes == 1 && engineLimitedProgress == 1
                    && engineStopped.search.status == ExperimentalStatus::Stopped
                    && engineStopped.result.status == EngineResultStatus::Stopped
                    && engineInvalid.search.status == ExperimentalStatus::Unsupported
                    && engineInvalid.result.status == EngineResultStatus::Unknown
                    && engineProgress.load(std::memory_order_relaxed) == 0
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
#if defined(USE_MATE_DFPN)
        ExperimentalEngineSolver engineSolver;
        const auto engineNoAllocation = engineSolver.mate_dfpn(pos, 10000);
        const bool engineNoMemory = engineSolver.is_out_of_memory();
        engineSolver.alloc(1);
        const auto interfaceMate = engineSolver.mate_dfpn(pos, 0);
        const auto interfacePv = engineSolver.get_pv();
        const auto interfaceMateNodes = engineSolver.get_nodes_searched();
        const auto interfaceMatePly = engineSolver.get_mate_ply();
        const auto interfaceCurrentPv = engineSolver.get_current_pv();
        const auto interfaceLimited = engineSolver.mate_dfpn(pos, 1);
        const auto interfaceLimitedNodes = engineSolver.get_nodes_searched();
        engineSolver.dfpn_stop(true);
        const auto interfaceStopped = engineSolver.mate_dfpn(pos, 10000);
        engineSolver.dfpn_stop(false);
        tester.test("GPS experimental engine solver adapts mate, limits and stop",
                    engineNoAllocation == Move::none() && engineNoMemory
                    && interfaceMate.is_ok() && !interfacePv.empty() && interfacePv.front() == interfaceMate
                    && interfaceMateNodes > 0 && interfaceMatePly == int(interfacePv.size())
                    && interfaceCurrentPv == interfacePv
                    && interfaceLimited == Move::none() && interfaceLimitedNodes == 1
                    && interfaceStopped == Move::none() && engineSolver.get_nodes_searched() == 0
                    && engineSolver.get_pv().empty() && engineSolver.get_current_pv().empty()
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        std::atomic<bool> sharedStop{true};
        const auto sharedStopped = engineSolver.mate_dfpn_with_stop(pos, 10000, sharedStop);
        const auto stoppedNodes = engineSolver.get_nodes_searched();
        sharedStop.store(false, std::memory_order_relaxed);
        const auto sharedMate = engineSolver.mate_dfpn_with_stop(pos, 10000, sharedStop);
        tester.test("GPS engine solver accepts shared stop and can resume",
                    sharedStopped == Move::none() && stoppedNodes == 0
                    && sharedMate == interfaceMate && engineSolver.get_nodes_searched() > 0
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        Mate::Dfpn::MateConfig preferConfig;
        preferConfig.max_nodes = interfaceMateNodes;
        preferConfig.goal = Mate::Dfpn::MateGoal::PreferShort;
        engineSolver.set_config(preferConfig);
        const auto preferLimited = engineSolver.mate_dfpn(pos);
        const auto preferLimitedNodes = engineSolver.get_nodes_searched();
        preferConfig.max_nodes = 10000;
        engineSolver.set_config(preferConfig);
        const auto preferComplete = engineSolver.mate_dfpn(pos);
        const auto preferNodes = engineSolver.get_nodes_searched();
        tester.test("GPS prefer-short keeps proven move and shares the node limit",
                    preferLimited.is_ok() && preferLimitedNodes <= interfaceMateNodes
                    && preferComplete.is_ok() && engineSolver.get_pv().size() == 1
                    && preferNodes > interfaceMateNodes && preferNodes <= preferConfig.max_nodes
                    && !engineSolver.config_error() && pos.key() == mateKey && pos.sfen() == mateSfen);
        {
            // 独立した全応手の検証で最短5手と確認した問題。
            const std::string fiveSfen = "6+Rnl/4pg3/p4S1kp/1pP1S1pp1/9/4L4/PPN1gPP1P/2K1S+r2L/L8 w 2BG2N2Pgs4p 110";
            auto five = std::make_unique<Position>();
            const bool valid = !five->set(fiveSfen).has_value();
            ExperimentalEngineSolver preferFive;
            preferFive.alloc(8);
            preferConfig.max_depth = 5;
            preferConfig.max_nodes = 1000000;
            preferFive.set_config(preferConfig);
            const auto move = preferFive.mate_dfpn(*five);
            tester.test("GPS prefer-short verifies a five-ply optimal line",
                        valid && move.is_ok() && preferFive.get_pv().size() == 5
                        && preferFive.get_pv().front() == move && preferFive.get_nodes_searched() <= preferConfig.max_nodes
                        && five->sfen() == fiveSfen);
        }
        HistoryGuidedProof guidedHistory;
        guidedHistory.alloc(1);
        std::atomic<bool> guidedHistoryStop{true};
        const auto guidedHistoryStopped = guidedHistory.run(false, mateSfen, {}, pos, 3, 10000, 16, guidedHistoryStop, true);
        const auto guidedStoppedNodes = guidedHistory.nodes_searched();
        guidedHistoryStop.store(false, std::memory_order_relaxed);
        const auto guidedLimited = guidedHistory.run(false, mateSfen, {}, pos, 3, 1, 16, guidedHistoryStop, true);
        const auto guidedLimitedNodes = guidedHistory.nodes_searched();
        const auto guidedNoNodes = guidedHistory.run(false, mateSfen, {}, pos, 3, 0, 16, guidedHistoryStop, true);
        const auto guidedNoNodesProgress = guidedHistory.nodes_searched();
        const auto guidedBadOrigin = guidedHistory.run(false, mateSfen, {}, pos, 3, 10000, 16, guidedHistoryStop);
        const auto guidedBadOriginProgress = guidedHistory.nodes_searched();
        const auto guidedMate = guidedHistory.run(false, mateSfen, {}, pos, 3, 10000, 16, guidedHistoryStop, true);
        tester.test("GPS guided history proof honors stop, node limit and restart",
                    guidedHistoryStopped.proof.history == ReplayHistoryStatus::Stopped && guidedStoppedNodes == 0
                    && guidedLimited.proof.line.status == ProofLineStatus::NodeLimit && guidedLimitedNodes <= 1
                    && guidedNoNodes.proof.line.status == ProofLineStatus::NodeLimit && guidedNoNodesProgress == 0
                    && guidedBadOrigin.proof.history == ReplayHistoryStatus::UnsupportedOrigin && guidedBadOriginProgress == 0
                    && guidedMate.proof.line.status == ProofLineStatus::Complete && guidedMate.proof.line.moves.size() == 1
                    && guidedHistory.nodes_searched() == guidedMate.gps_nodes + guidedMate.proof.nodes
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
#if !defined(__EMSCRIPTEN__)
        struct GuidedGate {
            HistoryGuidedProof::Stage target;
            std::atomic<bool> reached{false}, release{false};
        };
        const auto guidedObserver = [](void* context, HistoryGuidedProof::Stage stage) {
            auto& gate = *static_cast<GuidedGate*>(context);
            if (stage != gate.target) return;
            gate.reached.store(true, std::memory_order_release);
            while (!gate.release.load(std::memory_order_acquire)) std::this_thread::yield();
        };
        for (auto stage : {HistoryGuidedProof::Stage::Gps, HistoryGuidedProof::Stage::Proof})
        {
            GuidedGate gate{stage};
            std::atomic<bool> stopAtBoundary{false}, doneAtBoundary{false};
            HistoryGuidedResult boundaryResult;
            std::thread boundaryWorker([&] {
                boundaryResult = guidedHistory.run(false, mateSfen, {}, pos, 3, 10000, 16, stopAtBoundary,
                                                   true, guidedObserver, &gate);
                doneAtBoundary.store(true, std::memory_order_release);
            });
            while (!gate.reached.load(std::memory_order_acquire) && !doneAtBoundary.load(std::memory_order_acquire))
                std::this_thread::yield();
            const auto boundaryNodes = guidedHistory.nodes_searched();
            stopAtBoundary.store(true, std::memory_order_relaxed);
            gate.release.store(true, std::memory_order_release);
            boundaryWorker.join();
            tester.test(stage == HistoryGuidedProof::Stage::Gps ? "GPS guided proof stops before GPS stage"
                                                                : "GPS guided proof stops before history stage",
                        gate.reached.load(std::memory_order_acquire)
                        && boundaryResult.proof.line.status == ProofLineStatus::Stopped
                        && boundaryResult.proof.nodes == 0 && boundaryResult.proof.line.moves.empty()
                        && boundaryNodes == boundaryResult.gps_nodes
                        && guidedHistory.nodes_searched() == boundaryResult.gps_nodes
                        && pos.key() == mateKey && pos.sfen() == mateSfen);
        }
        {
            const std::string liveSfen = "3gk2n1/3pg4/2+B2sSpp/2pPp4/p8/1PP1P+b1P1/PSN5P/1K2s1+R2/L1G2+rL1L b NL4Pgnp 101";
            auto livePosition = std::make_unique<Position>();
            const bool liveSet = !livePosition->set(liveSfen).has_value();
            GuidedGate gate{HistoryGuidedProof::Stage::Proof};
            std::atomic<bool> liveGuidedStop{false}, liveGuidedDone{false};
            HistoryGuidedResult liveGuidedResult;
            std::thread guidedWorker([&] {
                liveGuidedResult = guidedHistory.run(false, liveSfen, {}, *livePosition, 13, 10000000, 128,
                                                      liveGuidedStop, true, guidedObserver, &gate);
                liveGuidedDone.store(true, std::memory_order_release);
            });
            while (!gate.reached.load(std::memory_order_acquire) && !liveGuidedDone.load(std::memory_order_acquire))
                std::this_thread::yield();
            const auto gpsProgress = guidedHistory.nodes_searched();
            gate.release.store(true, std::memory_order_release);
            while (guidedHistory.nodes_searched() < gpsProgress + 100 && !liveGuidedDone.load(std::memory_order_acquire))
                std::this_thread::yield();
            const auto observed = guidedHistory.nodes_searched();
            liveGuidedStop.store(true, std::memory_order_relaxed);
            guidedWorker.join();
            tester.test("GPS guided proof publishes history-stage progress and handles live stop",
                        liveSet && gate.reached.load(std::memory_order_acquire) && gpsProgress > 0
                        && observed >= gpsProgress + 100 && observed <= guidedHistory.nodes_searched()
                        && guidedHistory.nodes_searched() == liveGuidedResult.gps_nodes + liveGuidedResult.proof.nodes
                        && (liveGuidedResult.proof.line.status == ProofLineStatus::Stopped
                            || liveGuidedResult.proof.line.status == ProofLineStatus::Complete)
                        && livePosition->sfen() == liveSfen);
        }
#endif // !defined(__EMSCRIPTEN__)
#endif // defined(USE_MATE_DFPN)
        const auto mateEngineResult = make_engine_result(pos, experimentalMate);
        std::atomic<bool> resultStop{true};
        const auto interruptedEngineResult = make_engine_result(pos, experimentalMate, &resultStop);
        resultStop.store(false, std::memory_order_relaxed);
        const auto resumedEngineResult = make_engine_result(pos, experimentalMate, &resultStop);
        auto missingEngineLine = experimentalMate;
        missingEngineLine.line.status = ProofLineStatus::NodeLimit;
        const auto missingEngineResult = make_engine_result(pos, missingEngineLine);
        auto invalidEngineLine = experimentalMate;
        invalidEngineLine.line.moves = {Move::null()};
        const auto invalidEngineResult = make_engine_result(pos, invalidEngineLine);
        auto nonterminalEngineLine = experimentalMate;
        nonterminalEngineLine.line.moves = {alternateCheck};
        const auto nonterminalEngineResult = make_engine_result(pos, nonterminalEngineLine);
        auto stoppedEngineLine = experimentalMate;
        stoppedEngineLine.line.status = ProofLineStatus::Stopped;
        const auto stoppedEngineResult = make_engine_result(pos, stoppedEngineLine);
        auto unprovenEngineLine = experimentalMate;
        unprovenEngineLine.status = ExperimentalStatus::NodeLimit;
        const auto unprovenEngineResult = make_engine_result(pos, unprovenEngineLine);
        tester.test("GPS engine result validates proof line and restores position",
                    mateEngineResult.status == EngineResultStatus::Mate && !mateEngineResult.line.empty()
                    && interruptedEngineResult.status == EngineResultStatus::Stopped
                    && resumedEngineResult.status == EngineResultStatus::Mate
                    && missingEngineResult.status == EngineResultStatus::Unknown
                    && invalidEngineResult.status == EngineResultStatus::Unknown
                    && nonterminalEngineResult.status == EngineResultStatus::Unknown
                    && stoppedEngineResult.status == EngineResultStatus::Stopped
                    && unprovenEngineResult.status == EngineResultStatus::Unknown
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        std::atomic<bool> stopRequested{true};
        const auto stoppedSearch = experimental.search(pos, 10000, 20, 0, &stopRequested);
        tester.test("GPS experimental solver honors external stop",
                    stoppedSearch.status == ExperimentalStatus::Stopped && stoppedSearch.nodes == 0
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        stopRequested.store(false);
        const auto resumedSearch = experimental.search(pos, 10000, 20, 0, &stopRequested);
        tester.test("GPS experimental solver can search after stop is cleared",
                    resumedSearch.status == ExperimentalStatus::Complete
                    && resumedSearch.record.proof_disproof.is_checkmate_success()
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        const auto immediateSearch = experimental.search(pos, 2, 20);
        tester.test("GPS experimental solver verifies immediate mate within two nodes",
                    immediateSearch.status == ExperimentalStatus::Complete
                    && immediateSearch.record.proof_disproof.is_checkmate_success() && immediateSearch.nodes == 2
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        const auto limitedSearch = experimental.search(pos, 0, 20);
        tester.test("GPS experimental solver honors node limit",
                    limitedSearch.status == ExperimentalStatus::NodeLimit && limitedSearch.nodes == 0
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        const auto depthSearch = experimental.search(pos, 10000, 0);
        tester.test("GPS experimental solver honors depth limit and restores position",
                    depthSearch.status == ExperimentalStatus::DepthLimit
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        const auto shallowNodeSearch = experimental.search(pos, 1, 20);
        tester.test("GPS experimental solver restores position after node stop",
                    shallowNodeSearch.status == ExperimentalStatus::NodeLimit && shallowNodeSearch.nodes == 1
                    && pos.key() == mateKey && pos.sfen() == mateSfen);
        pos_init("3sks3/9/4+P4/9/9/+B8/9/9/9 b S2rb4gs4n4l17p 1");
        tester.test("GPS proof-line mate probe skips absent attacker king",
                    !proof_line_mate_in_one(pos).is_ok());
        const auto multiMateSfen = pos.sfen();
        const auto multiMateKey = pos.key();
        const auto multiMate = experimental.search(pos, 10000, 20);
        ShortSearchConfig historyOrderConfig;
        historyOrderConfig.osl_history_order = true;
        const auto historyMate = experimental.search(pos, 10000, 20, 0, nullptr, {}, {}, {}, historyOrderConfig);
        const auto historyIterated = experimental.search(pos, 10000, 20, 0, nullptr, {}, {}, {}, historyOrderConfig,
                                                         nullptr, nullptr, nullptr, {8});
        tester.test("GPS history order solves and restores a multi-move mate",
                    historyMate.status == ExperimentalStatus::Complete
                    && historyMate.record.proof_disproof.is_checkmate_success()
                    && historyIterated.status == ExperimentalStatus::Complete
                    && historyIterated.record.proof_disproof.is_checkmate_success()
                    && historyIterated.root_iterations > 1
                    && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
        const auto afterHistoryMate = experimental.search(pos, 10000, 20);
        tester.test("GPS history order resets when disabled",
                    afterHistoryMate.status == multiMate.status && afterHistoryMate.nodes == multiMate.nodes
                    && afterHistoryMate.record.proof_disproof == multiMate.record.proof_disproof
                    && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
        tester.test("GPS experimental solver finds multi-move mate",
                    multiMate.status == ExperimentalStatus::Complete
                    && multiMate.record.proof_disproof.is_checkmate_success()
                    && multiMate.record.best_move.is_ok()
                    && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
#if defined(USE_MATE_DFPN)
        engineSolver.set_max_game_ply(pos.game_ply());
        const auto interfaceShallow = engineSolver.mate_dfpn(pos, 10000);
        tester.test("GPS experimental engine solver treats depth limit as unknown",
                    interfaceShallow == Move::none() && !engineSolver.is_out_of_memory()
                    && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
        engineSolver.set_max_game_ply(0);
#endif // defined(USE_MATE_DFPN)
        const auto shallowEngine = run_engine_search(pos, experimental, {10000, 1});
        tester.test("GPS engine search treats depth limit as unknown",
                    shallowEngine.search.status == ExperimentalStatus::DepthLimit
                    && shallowEngine.result.status == EngineResultStatus::Unknown
                    && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
        PvProgress sampledPv(1);
        const auto sampledSearch = experimental.search(pos, 10000, 20, 0, nullptr, {}, {}, {}, {},
                                                       nullptr, nullptr, &sampledPv);
        const auto sampledLine = sampledPv.snapshot();
        const Color sampledAttacker = pos.side_to_move();
        bool sampledLegal = !sampledLine.empty();
        std::size_t sampledApplied = 0;
        for (Move move : sampledLine)
        {
            if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                || (pos.side_to_move() == sampledAttacker && !pos.gives_check(move)))
            {
                sampledLegal = false;
                break;
            }
            pos.do_move(move);
            ++sampledApplied;
        }
        while (sampledApplied)
            pos.undo_move(sampledLine[--sampledApplied]);
        tester.test("GPS sampled search path is legal and preserves search",
                    sampledLegal && sampledSearch.status == multiMate.status && sampledSearch.nodes == multiMate.nodes
                    && sampledSearch.record.proof_disproof == multiMate.record.proof_disproof
                    && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
        const auto limitedPaths = experimental.search(pos, 10000, 20, 0, nullptr, {}, {}, {1, 0});
        tester.test("GPS solver reports path table limit and restores position",
                    limitedPaths.status == ExperimentalStatus::TableLimit && limitedPaths.nodes > 0
                    && limitedPaths.peak_path_records == 1
                    && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
        const auto limitedRecords = experimental.search(pos, 10000, 20, 0, nullptr, {}, {}, {0, 1});
        tester.test("GPS solver reports position table limit and restores position",
                    limitedRecords.status == ExperimentalStatus::TableLimit && limitedRecords.nodes > 0
                    && limitedRecords.peak_position_records == 1
                    && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
        const auto generousLimits = experimental.search(pos, 10000, 20, 0, nullptr, {}, {}, {10000, 10000});
        tester.test("GPS solver retains result and nodes below table limits",
                    generousLimits.status == multiMate.status && generousLimits.nodes == multiMate.nodes
                    && generousLimits.peak_path_records == multiMate.peak_path_records
                    && generousLimits.peak_position_records == multiMate.peak_position_records
                    && generousLimits.peak_path_records > 1 && generousLimits.peak_position_records > 1
                    && generousLimits.record.proof_disproof == multiMate.record.proof_disproof
                    && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
        const auto afterTableLimit = experimental.search(pos, 10000, 20);
        tester.test("GPS solver resets table limits between searches",
                    afterTableLimit.status == ExperimentalStatus::Complete
                    && afterTableLimit.record.proof_disproof.is_checkmate_success()
                    && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
        bool validLine = multiMate.line.status == ProofLineStatus::Complete && !multiMate.line.moves.empty();
        std::size_t appliedLineMoves = 0;
        for (Move move : multiMate.line.moves)
        {
            if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move))
            {
                validLine = false;
                break;
            }
            if (pos.side_to_move() == BLACK && !pos.gives_check(move))
                validLine = false;
            pos.do_move(move);
            ++appliedLineMoves;
        }
        validLine &= pos.checkers() && MoveList<LEGAL_ALL>(pos).size() == 0;
        while (appliedLineMoves)
            pos.undo_move(multiMate.line.moves[--appliedLineMoves]);
        tester.test("GPS experimental proof line is legal and ends in mate",
                    validLine && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
        const auto longestMate = experimental.search(pos, 10000, 20, 10000);
        tester.test("GPS proof tree checks all defenses",
                    longestMate.status == ExperimentalStatus::Complete
                    && longestMate.line.status == ProofLineStatus::Complete
                    && longestMate.proof_tree_nodes > 0 && longestMate.proof_tree_nodes <= 10000
                    && multiMate.proof_tree_nodes == 0
                    && longestMate.line.moves.size() >= multiMate.line.moves.size()
                    && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
        bool longestLegal = longestMate.line.status == ProofLineStatus::Complete;
        std::size_t longestApplied = 0;
        for (Move move : longestMate.line.moves)
        {
            if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                || (pos.side_to_move() == BLACK && !pos.gives_check(move)))
            {
                longestLegal = false;
                break;
            }
            pos.do_move(move);
            ++longestApplied;
        }
        longestLegal &= pos.side_to_move() == WHITE && pos.checkers() && MoveList<LEGAL_ALL>(pos).size() == 0;
        while (longestApplied)
            pos.undo_move(longestMate.line.moves[--longestApplied]);
        tester.test("GPS longest proof line is legal and ends in mate",
                    longestLegal && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
        const auto limitedTree = experimental.search(pos, 10000, 20, 1);
        tester.test("GPS proof tree reports node limit separately",
                    limitedTree.status == ExperimentalStatus::Complete
                    && limitedTree.line.status == ProofLineStatus::NodeLimit
                    && limitedTree.proof_tree_nodes == 1
                    && limitedTree.line.moves.empty()
                    && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
        RecordTable noProofRecords(BLACK);
        stopRequested.store(true);
        const auto stoppedLine = reconstruct_proof_line(pos, noProofRecords, multiMate.record, 20, &stopRequested);
        ProofTreeTraversal stoppedTraversal;
        const auto stoppedTree = stoppedTraversal.run(pos, noProofRecords, multiMate.record, 20, 10000, &stopRequested);
        tester.test("GPS proof reconstruction honors external stop",
                    stoppedLine.status == ProofLineStatus::Stopped && stoppedLine.moves.empty()
                    && stoppedTree.status == ProofLineStatus::Stopped && stoppedTree.moves.empty()
                    && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
        const auto limitedLine = reconstruct_proof_line(pos, noProofRecords, multiMate.record, 0);
        const auto recoveredSingleKingLine = reconstruct_proof_line(pos, noProofRecords, multiMate.record, 20);
        tester.test("GPS proof line honors ply limit and recovers single-king mate",
                    limitedLine.status == ProofLineStatus::PlyLimit && limitedLine.moves.empty()
                    && recoveredSingleKingLine.status == ProofLineStatus::Complete
                    && recoveredSingleKingLine.moves.size() == 3
                    && pos.key() == multiMateKey && pos.sfen() == multiMateSfen);
        for (const auto& sfen : {"4k4/9/3LGL3/9/9/9/9/9/9 b G 1",
                                 "8k/4K3r/7G1/8R/9/9/9/9/9 b - 1",
                                 "5RB1k/9/7Kr/9/9/8L/9/9/4G4 b G 1"})
        {
            pos_init(sfen);
            const auto original = pos.sfen();
            const auto key = pos.key();
            const Color attack = pos.side_to_move();
            const auto shortResult = find_one_ply_mate(pos, 10000);
            const auto quickResult = find_one_ply_mate_quick(pos, 10000);
            const bool quickSkipped = (!pos.checkers() && pos.square<KING>(attack) != SQ_NB)
                                    || (quickResult.status == ShortMateStatus::NotFound && quickResult.nodes == 0);
            bool valid = quickSkipped && shortResult.status == ShortMateStatus::Found
                      && shortResult.record.pieces_type == RecordBase::PiecesType::Proof
                      && hand_is_equal_or_superior(pos.hand_of(attack), shortResult.record.proof_pieces());
            const Move move = shortResult.record.best_move;
            valid &= move.is_ok() && pos.pseudo_legal(move, true) && pos.legal(move) && pos.gives_check(move);
            if (valid)
            {
                pos.do_move(move);
                valid &= pos.checkers() && MoveList<LEGAL_ALL>(pos).size() == 0;
                pos.undo_move(move);
            }
            tester.test(std::string("GPS one-ply proof supports single king and check: ") + sfen,
                        valid && pos.key() == key && pos.sfen() == original);
            const auto integrated = experimental.search(pos, 10000, 20, 0, nullptr, {}, {}, {}, {true});
            const auto exact = experimental.search(pos, shortResult.nodes + 1, 20, 0, nullptr, {}, {}, {}, {true});
            const auto limited = experimental.search(pos, shortResult.nodes, 20, 0, nullptr, {}, {}, {}, {true});
            tester.test(std::string("GPS root short search integrates proof and node limits: ") + sfen,
                        integrated.status == ExperimentalStatus::Complete
                        && integrated.record.proof_disproof.is_checkmate_success()
                        && integrated.short_search_nodes == shortResult.nodes
                        && integrated.line.status == ProofLineStatus::Complete
                        && exact.status == ExperimentalStatus::Complete && exact.nodes == shortResult.nodes + 1
                        && limited.status == ExperimentalStatus::NodeLimit
                        && pos.key() == key && pos.sfen() == original);
        }
        pos_init("9/9/9/9/4k4/9/9/9/K8 b P 1");
        const auto checksNoMateSfen = pos.sfen();
        const auto checksNoMateKey = pos.key();
        const auto noShortMateResult = find_one_ply_mate(pos, 10000);
        tester.test("GPS exhaustive one-ply search does not claim general no-mate",
                    noShortMateResult.status == ShortMateStatus::NotFound
                    && !noShortMateResult.record.proof_disproof.is_final()
                    && pos.key() == checksNoMateKey && pos.sfen() == checksNoMateSfen);
        const auto shortNoMateRoot = experimental.search(pos, 10000, 20, 0, nullptr, {}, {}, {}, {true});
        tester.test("GPS root short search falls back to df-pn when no immediate mate exists",
                    shortNoMateRoot.status == ExperimentalStatus::Complete
                    && shortNoMateRoot.record.proof_disproof.is_checkmate_fail()
                    && shortNoMateRoot.short_search_nodes > 0
                    && pos.key() == checksNoMateKey && pos.sfen() == checksNoMateSfen);
        const auto checksNoMate = experimental.search(pos, 10000, 20);
        tester.test("GPS experimental solver rejects nonmating check",
                    checksNoMate.status == ExperimentalStatus::Complete
                    && checksNoMate.record.proof_disproof.is_checkmate_fail()
                    && !checksNoMate.record.proof_disproof.is_loop_detection()
                    && pos.key() == checksNoMateKey && pos.sfen() == checksNoMateSfen);
        // 複数の異なる循環手順が同じ局面に到達する実局面。
        pos_init("ln2g3l/2+Rskg3/p2sppL2/2pp1sP1p/2P2n3/B2P1N1p1/P1NKPP2P/1G1S1+p1P1/7+rL b B2Pg 98");
        const auto twinLimitSfen = pos.sfen();
        const auto twinLimitKey = pos.key();
        const auto unlimitedTwins = experimental.search(pos, 5000, 50);
        const auto limitedTwins = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {0, 0, 1});
        const auto limitedTwinsResult = make_engine_result(pos, limitedTwins);
        const auto totalLimitedTwins = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {0, 0, 0, 1});
        const auto totalLimitedResult = make_engine_result(pos, totalLimitedTwins);
        const auto noTwinBytes = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {0, 0, 0, 0, 1});
        const auto enoughTwinBytes = experimental.search(pos, 5000, 50, 0, nullptr, {}, {},
                                                          {0, 0, 0, 0, 65536});
        const auto noPathBytes = experimental.search(pos, 5000, 50, 0, nullptr, {}, {},
                                                       {0, 0, 0, 0, 0, 1});
        const auto enoughPathBytes = experimental.search(pos, 5000, 50, 0, nullptr, {}, {},
                                                         {0, 0, 0, 0, 65536, 1048576});
        const auto noPositionBytes = experimental.search(pos, 5000, 50, 0, nullptr, {}, {},
                                                           {0, 0, 0, 0, 0, 0, 1});
        const auto enoughPositionBytes = experimental.search(pos, 5000, 50, 0, nullptr, {}, {},
                                                               {0, 0, 0, 0, 65536, 1048576, 1048576});
        const auto collectedTwins = experimental.search(pos, 5000, 50, 0, nullptr,
                                                         {8, 8}, {8, 8, 10}, {128, 128, 1});
        tester.test("GPS solver stops safely at a real loop-path limit",
                    unlimitedTwins.status == ExperimentalStatus::Complete
                    && limitedTwins.status == ExperimentalStatus::TableLimit
                    && limitedTwinsResult.status == EngineResultStatus::Unknown
                    && totalLimitedTwins.status == ExperimentalStatus::TableLimit
                    && totalLimitedResult.status == EngineResultStatus::Unknown
                    && noTwinBytes.status == ExperimentalStatus::TableLimit
                    && make_engine_result(pos, noTwinBytes).status == EngineResultStatus::Unknown
                    && enoughTwinBytes.status == unlimitedTwins.status && enoughTwinBytes.nodes == unlimitedTwins.nodes
                    && enoughTwinBytes.record.proof_disproof == unlimitedTwins.record.proof_disproof
                    && noPathBytes.status == ExperimentalStatus::TableLimit
                    && make_engine_result(pos, noPathBytes).status == EngineResultStatus::Unknown
                    && enoughPathBytes.status == unlimitedTwins.status && enoughPathBytes.nodes == unlimitedTwins.nodes
                    && enoughPathBytes.record.proof_disproof == unlimitedTwins.record.proof_disproof
                    && noPositionBytes.status == ExperimentalStatus::TableLimit
                    && make_engine_result(pos, noPositionBytes).status == EngineResultStatus::Unknown
                    && enoughPositionBytes.status == unlimitedTwins.status
                    && enoughPositionBytes.nodes == unlimitedTwins.nodes
                    && enoughPositionBytes.record.proof_disproof == unlimitedTwins.record.proof_disproof
                    && limitedTwins.nodes > 0 && limitedTwins.nodes < unlimitedTwins.nodes
                    && collectedTwins.status == ExperimentalStatus::TableLimit
                    && collectedTwins.peak_path_records <= 128 && collectedTwins.peak_position_records <= 128
                    && collectedTwins.path_records_collected > 0 && collectedTwins.records_collected > 0
                    && pos.key() == twinLimitKey && pos.sfen() == twinLimitSfen);
        // 手順表の回収で循環手順の空きができる実局面。
        pos_init("4k4/9/6+R2/9/8B/9/9/9/K8 b - 1");
        const auto forcedTwinSfen = pos.sfen();
        const auto forcedTwinKey = pos.key();
        const auto unrestrictedTwin = experimental.search(pos, 5000, 50);
        const auto noTwinCollection = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {0, 0, 0, 1});
        const auto forcedTwinCollection = experimental.search(pos, 5000, 50, 0, nullptr,
                                                               {1, 100000}, {}, {0, 0, 0, 1});
        tester.test("GPS loop limit forces collection before stopping",
                    noTwinCollection.status == ExperimentalStatus::TableLimit
                    && noTwinCollection.path_collections == 0
                    && forcedTwinCollection.status == ExperimentalStatus::Complete
                    && forcedTwinCollection.record.proof_disproof == unrestrictedTwin.record.proof_disproof
                    && forcedTwinCollection.nodes == unrestrictedTwin.nodes
                    && forcedTwinCollection.path_collections > 0 && forcedTwinCollection.path_records_collected > 0
                    && pos.key() == forcedTwinKey && pos.sfen() == forcedTwinSfen);
        // cshogiのGPS将棋移植版を各局面5000ノード・深さ50で実行した結果。
        struct SolverCase { const char* sfen; bool mate; };
        const SolverCase solverCases[] = {
            {"4k4/9/4P4/9/9/9/9/9/4K4 b G 1", true},
            {"4k4/9/9/9/9/9/9/9/4K4 b 2R2B4G4S4N4L18P 1", true},
            {"4k4/9/9/9/9/9/9/9/4K4 b RBGSNLP 1", true},
            {"4k4/9/9/9/9/9/9/9/4K4 b - 1", false},
            {"4k4/9/9/9/9/9/9/9/4K4 b P 1", false},
            {"8k/9/9/6g+RG/9/9/9/9/K8 b - 1", false},
            {"4k4/9/9/5B3/9/9/9/9/4K4 b - 1", false},
            {"9/4k4/9/5R3/9/9/9/9/4K4 b - 1", false},
            {"4k4/9/4K4/9/9/9/9/9/4R4 b - 1", false},
            {"+B+R5n1/5gk2/p1pps1gp1/4ppnsK/6pP1/1PPSP3L/PR1P1PP2/6S2/L2G1G3 w B2N2LP2p 1", true},
            {"ln1g3+Rl/2sk1s+P2/2ppppb1p/p1b3p2/8P/P4P3/2PPP1P2/1+r2GS3/LN+p2KGNL w GN2Ps 36", true},
            {"ln6l/4g1G2/2s1pk3/3p1s2p/p1P4b1/2pPPbp1P/PP1S3K1/3g2RP1/4+r2NL w N2Pgsnl3p 98", true},
            {"ln5kl/2r6/p1ps2+N1p/4p1pg1/3l3p1/P1P1PPP1P/1P1P1G3/2GS2+n2/+b2K1s2L b RGS2Pbn2p 101", true},
            {"l2+R4l/2S2sk2/n1p1p1gp1/p1s5b/1p1P1NP1p/2P1S4/PP2P3P/2GK1G3/LN5RL b GN5Pb 79", true},
            {"3sks3/9/4+P4/9/9/+B8/9/9/9 b S2rb4gs4n4l17p 1", true},
            {"4k4/9/3P1P3/9/9/9/9/9/9 b GS 1", true},
            {"8k/4K3r/7G1/8R/9/9/9/9/9 b - 1", true},
            {"5RB1k/9/7Kr/9/9/8L/9/9/4G4 b G 1", true},
        };
        std::size_t collectedRecords = 0, collectedPositionRecords = 0;
        for (const auto& c : solverCases)
        {
            pos_init(c.sfen);
            const auto original = pos.sfen();
            const auto key = pos.key();
            const auto result = experimental.search(pos, 5000, 50);
            // cshogiの公開結果はルートのLoopDetectionを不詰として扱う。
            const bool matching = c.mate ? result.record.proof_disproof.is_checkmate_success()
                                         : result.record.proof_disproof.is_checkmate_fail();
            tester.test(std::string("GPS experimental solver matches cshogi: ") + c.sfen,
                        result.status == ExperimentalStatus::Complete && matching
                        && pos.key() == key && pos.sfen() == original);
            const auto collected = experimental.search(pos, 5000, 50, 0, nullptr, {8, 1});
            collectedRecords += collected.path_records_collected;
            const bool collectedMatching = c.mate ? collected.record.proof_disproof.is_checkmate_success()
                                                   : collected.record.proof_disproof.is_checkmate_fail();
            tester.test(std::string("GPS solver with path collection matches cshogi: ") + c.sfen,
                        collected.status == ExperimentalStatus::Complete && collectedMatching
                        && pos.key() == key && pos.sfen() == original);
            const auto combined = experimental.search(pos, 20000, 50, 0, nullptr, {8, 1}, {8, 1, 10});
            collectedPositionRecords += combined.records_collected;
            const bool combinedMatching = c.mate ? combined.record.proof_disproof.is_checkmate_success()
                                                : combined.record.proof_disproof.is_checkmate_fail();
            tester.test(std::string("GPS solver with both collections matches cshogi: ") + c.sfen,
                        combined.status == ExperimentalStatus::Complete && combinedMatching
                        && (!c.mate || combined.line.status == ProofLineStatus::Complete)
                        && pos.key() == key && pos.sfen() == original);
            if (c.mate)
            {
                const Color attacker = pos.side_to_move();
                bool valid = collected.line.status == ProofLineStatus::Complete && !collected.line.moves.empty();
                std::size_t applied = 0;
                for (Move move : collected.line.moves)
                {
                    if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                        || (pos.side_to_move() == attacker && !pos.gives_check(move)))
                    {
                        valid = false;
                        break;
                    }
                    pos.do_move(move);
                    ++applied;
                }
                valid &= pos.side_to_move() != attacker && pos.checkers()
                      && MoveList<LEGAL_ALL>(pos).size() == 0;
                while (applied)
                    pos.undo_move(collected.line.moves[--applied]);
                tester.test(std::string("GPS collected proof line reaches mate: ") + c.sfen,
                            valid && pos.key() == key && pos.sfen() == original);
            }
            if (c.mate)
            {
                const Color attacker = pos.side_to_move();
                bool valid = combined.line.status == ProofLineStatus::Complete && !combined.line.moves.empty();
                std::size_t applied = 0;
                for (Move move : combined.line.moves)
                {
                    if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                        || (pos.side_to_move() == attacker && !pos.gives_check(move)))
                    {
                        valid = false;
                        break;
                    }
                    pos.do_move(move);
                    ++applied;
                }
                valid &= pos.side_to_move() != attacker && pos.checkers()
                      && MoveList<LEGAL_ALL>(pos).size() == 0;
                while (applied)
                    pos.undo_move(combined.line.moves[--applied]);
                tester.test(std::string("GPS both collections proof line reaches mate: ") + c.sfen,
                            valid && pos.key() == key && pos.sfen() == original);
            }
            if (c.mate)
            {
                const Color attacker = pos.side_to_move();
                bool valid = result.line.status == ProofLineStatus::Complete && !result.line.moves.empty();
                std::size_t applied = 0;
                for (Move move : result.line.moves)
                {
                    if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                        || (pos.side_to_move() == attacker && !pos.gives_check(move)))
                    {
                        valid = false;
                        break;
                    }
                    pos.do_move(move);
                    ++applied;
                }
                valid &= pos.side_to_move() != attacker && pos.checkers()
                      && MoveList<LEGAL_ALL>(pos).size() == 0;
                while (applied)
                    pos.undo_move(result.line.moves[--applied]);
                tester.test(std::string("GPS proof line reaches mate: ") + c.sfen,
                            valid && pos.key() == key && pos.sfen() == original);
            }
        }
        pos_init("ln5kl/2r6/p1ps2+N1p/4p1pg1/3l3p1/P1P1PPP1P/1P1P1G3/2GS2+n2/+b2K1s2L b RGS2Pbn2p 101");
        const auto blockingSearchSfen = pos.sfen();
        const auto blockingSearchKey = pos.key();
        {
            // 未使用のStateInfoがゼロでなくても、copy_from/set後の着手に影響しない。
            void* storage = ::operator new(sizeof(Position), std::align_val_t{alignof(Position)});
            std::memset(storage, 0xa5, sizeof(Position));
            Position* dirty = ::new (storage) Position;
            const auto moves = MoveList<LEGAL_ALL>(pos);
            bool valid = moves.size() > 0;
            if (valid)
            {
                const Move first = *moves.begin();
                pos.do_move(first);
                dirty->copy_from(pos);
                valid &= dirty->sfen() == pos.sfen() && dirty->key() == pos.key()
                      && dirty->rep_window() == pos.rep_window();
                const auto replies = MoveList<LEGAL_ALL>(pos);
                if (replies.size() > 0)
                {
                    const Move reply = *replies.begin();
                    valid &= dirty->pseudo_legal(reply, true) && dirty->legal(reply);
                    if (valid)
                    {
                        dirty->do_move(reply);
                        pos.do_move(reply);
                        valid &= dirty->sfen() == pos.sfen() && dirty->key() == pos.key();
                        pos.undo_move(reply);
                        dirty->undo_move(reply);
                    }
                }
                const auto resetPoison = [&] {
                    dirty->~Position();
                    std::memset(storage, 0xa5, sizeof(Position));
                    dirty = ::new (storage) Position;
                };
                resetPoison();
                const bool copiedHistory = dirty->copy_mate_history_from(pos, Position::MAX_HIST, 3);
                valid &= copiedHistory;
                if (copiedHistory)
                    valid &= dirty->sfen() == pos.sfen() && dirty->key() == pos.key()
                          && dirty->rep_window() == pos.rep_window();
                resetPoison();
                const bool copiedRoot = dirty->copy_mate_root_from(pos, 3);
                valid &= copiedRoot;
                if (copiedRoot)
                    valid &= dirty->sfen() == pos.sfen() && dirty->key() == pos.key()
                          && dirty->rep_window() == 0;
                pos.undo_move(first);
                resetPoison();
                valid &= !dirty->set(blockingSearchSfen).has_value()
                      && dirty->sfen() == blockingSearchSfen && dirty->key() == blockingSearchKey;
            }
            dirty->~Position();
            ::operator delete(storage, std::align_val_t{alignof(Position)});
            tester.test("GPS Position initialization does not require zeroed history storage",
                        valid && pos.key() == blockingSearchKey && pos.sfen() == blockingSearchSfen);
        }
        const auto blockingBaseline = experimental.search(pos, 5000, 50);
        const ShortSearchConfig blockingConfig{false, false, true, true, true, false, 64};
        std::atomic<std::uint64_t> progress{123};
        const auto blockingSearch = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, blockingConfig);
        const auto blockingProgress = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {},
                                                          blockingConfig, &progress);
        ShortSearchConfig blockingWithPaths = blockingConfig;
        blockingWithPaths.oracle_record_paths = true;
        const auto blockingPaths = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, blockingWithPaths);
        auto blockingOslEstimate = blockingWithPaths;
        blockingOslEstimate.osl_fixed_depth_estimate = true;
        const auto blockingOsl = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, blockingOslEstimate);
        tester.test("GPS OSL blocking estimates preserve the proven result",
                    blockingOsl.status == ExperimentalStatus::Complete
                    && blockingOsl.record.proof_disproof.is_checkmate_success()
                    && blockingOsl.blocking_oracle_attempts > 0
                    && pos.key() == blockingSearchKey && pos.sfen() == blockingSearchSfen);
        ShortSearchConfig blockingWithoutShortStore = blockingWithPaths;
        blockingWithoutShortStore.oracle_osl_attack_three_ply_precheck = true;
        blockingWithoutShortStore.oracle_osl_skip_store_short_proof = true;
        const auto blockingNoShortStore = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {},
                                                               blockingWithoutShortStore);
        bool noStoreLineValid = blockingNoShortStore.line.status == ProofLineStatus::Complete
                             && !blockingNoShortStore.line.moves.empty();
        const Color noStoreAttacker = pos.side_to_move();
        std::size_t noStoreApplied = 0;
        for (Move move : blockingNoShortStore.line.moves)
        {
            if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                || (pos.side_to_move() == noStoreAttacker && !pos.gives_check(move)))
            {
                noStoreLineValid = false;
                break;
            }
            pos.do_move(move);
            ++noStoreApplied;
        }
        noStoreLineValid &= pos.side_to_move() != noStoreAttacker && pos.checkers()
                         && MoveList<LEGAL_ALL>(pos).size() == 0;
        while (noStoreApplied) pos.undo_move(blockingNoShortStore.line.moves[--noStoreApplied]);
        tester.test("GPS blocking oracle can avoid storing direct short proofs",
                    blockingNoShortStore.status == ExperimentalStatus::Complete
                    && blockingNoShortStore.record.proof_disproof.is_checkmate_success()
                    && noStoreLineValid && blockingNoShortStore.blocking_oracle_attempts > 0
                    && blockingNoShortStore.oracle_direct_short_not_stored > 0
                    && pos.key() == blockingSearchKey && pos.sfen() == blockingSearchSfen);
        tester.test("GPS blocking oracle can record paths during search",
                    blockingPaths.status == ExperimentalStatus::Complete
                    && blockingPaths.record.proof_disproof.is_checkmate_success()
                    && blockingPaths.blocking_oracle_attempts > 0
                    && blockingPaths.blocking_oracle_nodes > 0
                    && pos.key() == blockingSearchKey && pos.sfen() == blockingSearchSfen);
        tester.test("GPS search progress includes blocking oracle nodes",
                    blockingProgress.nodes == blockingSearch.nodes
                    && blockingProgress.blocking_oracle_nodes > 0
                    && progress.load(std::memory_order_relaxed) == blockingProgress.nodes);
        const auto blockingLimited = experimental.search(pos, 1, 50, 0, nullptr, {}, {}, {}, blockingConfig);
        ShortSearchConfig oneNodeBlocking = blockingConfig;
        oneNodeBlocking.blocking_oracle_node_limit = 1;
        const auto boundedBlocking = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, oneNodeBlocking);
        const auto collectedBlocking = experimental.search(pos, 5000, 50, 0, nullptr,
                                                            {8, 8}, {8, 8, 10}, {128, 128}, blockingConfig);
        tester.test("GPS blocking oracle respects per-attempt and table limits",
                    boundedBlocking.status == ExperimentalStatus::Complete
                    && boundedBlocking.record.proof_disproof.is_checkmate_success()
                    && boundedBlocking.blocking_oracle_attempts > 0
                    && boundedBlocking.blocking_oracle_proven == 0
                    && boundedBlocking.blocking_oracle_nodes <= boundedBlocking.blocking_oracle_attempts
                    && collectedBlocking.status == ExperimentalStatus::TableLimit
                    && collectedBlocking.blocking_oracle_proven > 0
                    && collectedBlocking.path_records_collected > 0 && collectedBlocking.records_collected > 0
                    && collectedBlocking.peak_path_records <= 128 && collectedBlocking.peak_position_records <= 128
                    && pos.key() == blockingSearchKey && pos.sfen() == blockingSearchSfen);
        const ShortSearchConfig grandparentConfig{false, false, true, true, true, false, 0, 64};
        const auto grandparentSearch = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, grandparentConfig);
        const auto grandparentProgress = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {},
                                                             grandparentConfig, &progress);
        ShortSearchConfig orderedGrandparent = grandparentConfig;
        orderedGrandparent.osl_fixed_depth_estimate = true;
        const auto orderedGrandparentSearch = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {},
                                                                  orderedGrandparent);
        tester.test("GPS grandparent simulation after fixed-depth estimate",
                    orderedGrandparentSearch.status == ExperimentalStatus::Complete
                    && orderedGrandparentSearch.record.proof_disproof.is_checkmate_success()
                    && orderedGrandparentSearch.line.status == ProofLineStatus::Complete
                    && grandparentSearch.grandparent_oracle_attempts > 0
                    && grandparentSearch.grandparent_frames > 0 && grandparentSearch.grandparent_frames_skipped > 0
                    && grandparentSearch.grandparent_position_loads > 0
                    && grandparentSearch.grandparent_position_loads <= grandparentSearch.grandparent_oracle_attempts
                    && orderedGrandparentSearch.grandparent_oracle_attempts == 0
                    && pos.key() == blockingSearchKey && pos.sfen() == blockingSearchSfen);
        tester.test("GPS search progress includes grandparent oracle nodes",
                    grandparentProgress.nodes == grandparentSearch.nodes
                    && grandparentProgress.grandparent_oracle_nodes > 0
                    && progress.load(std::memory_order_relaxed) == grandparentProgress.nodes);
        std::atomic<bool> progressStop{true};
        const auto stoppedProgress = experimental.search(pos, 5000, 50, 0, &progressStop, {}, {}, {},
                                                         {}, &progress);
        tester.test("GPS search resets progress when already stopped",
                    stoppedProgress.status == ExperimentalStatus::Stopped
                    && stoppedProgress.nodes == 0 && progress.load(std::memory_order_relaxed) == 0);
        ShortSearchConfig oneNodeGrandparent = grandparentConfig;
        oneNodeGrandparent.grandparent_oracle_node_limit = 1;
        const auto boundedGrandparent = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {},
                                                             oneNodeGrandparent);
        const auto collectedGrandparent = experimental.search(pos, 5000, 50, 0, nullptr,
                                                               {8, 8}, {8, 8, 10}, {128, 128}, grandparentConfig);
        const auto grandparentSearchLimited = experimental.search(pos, 1, 50, 0, nullptr, {}, {}, {},
                                                                   grandparentConfig);
        bool grandparentLine = grandparentSearch.status == ExperimentalStatus::Complete
                            && grandparentSearch.line.status == ProofLineStatus::Complete;
        const Color grandparentAttacker = pos.side_to_move();
        std::size_t grandparentApplied = 0;
        for (Move move : grandparentSearch.line.moves)
        {
            if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                || (pos.side_to_move() == grandparentAttacker && !pos.gives_check(move)))
            {
                grandparentLine = false;
                break;
            }
            pos.do_move(move);
            ++grandparentApplied;
        }
        grandparentLine &= pos.side_to_move() != grandparentAttacker && pos.checkers()
                        && MoveList<LEGAL_ALL>(pos).size() == 0;
        while (grandparentApplied)
            pos.undo_move(grandparentSearch.line.moves[--grandparentApplied]);
        tester.test("GPS search integrates bounded grandparent oracle proofs",
                    blockingBaseline.grandparent_oracle_attempts == 0
                    && grandparentSearch.status == ExperimentalStatus::Complete
                    && grandparentSearch.record.proof_disproof.is_checkmate_success()
                    && grandparentSearch.grandparent_oracle_attempts > 0
                    && grandparentSearch.grandparent_oracle_proven > 0
                    && grandparentSearch.grandparent_oracle_nodes <= grandparentSearch.nodes
                    && grandparentLine && grandparentSearchLimited.status == ExperimentalStatus::NodeLimit
                    && boundedGrandparent.status == ExperimentalStatus::Complete
                    && boundedGrandparent.grandparent_oracle_attempts > 0
                    && boundedGrandparent.grandparent_oracle_proven == 0
                    && boundedGrandparent.grandparent_oracle_nodes <= boundedGrandparent.grandparent_oracle_attempts
                    && collectedGrandparent.status == ExperimentalStatus::TableLimit
                    && collectedGrandparent.grandparent_oracle_proven > 0
                    && collectedGrandparent.path_records_collected > 0
                    && collectedGrandparent.records_collected > 0
                    && pos.key() == blockingSearchKey && pos.sfen() == blockingSearchSfen);
        bool blockingSearchLine = blockingSearch.status == ExperimentalStatus::Complete
                               && blockingSearch.line.status == ProofLineStatus::Complete;
        const Color blockingAttacker = pos.side_to_move();
        std::size_t blockingApplied = 0;
        for (Move move : blockingSearch.line.moves)
        {
            if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                || (pos.side_to_move() == blockingAttacker && !pos.gives_check(move)))
            {
                blockingSearchLine = false;
                break;
            }
            pos.do_move(move);
            ++blockingApplied;
        }
        blockingSearchLine &= pos.side_to_move() != blockingAttacker && pos.checkers()
                           && MoveList<LEGAL_ALL>(pos).size() == 0;
        while (blockingApplied)
            pos.undo_move(blockingSearch.line.moves[--blockingApplied]);
        tester.test("GPS search integrates bounded blocking oracle proofs",
                    blockingBaseline.status == ExperimentalStatus::Complete
                    && blockingBaseline.record.proof_disproof.is_checkmate_success()
                    && blockingBaseline.blocking_oracle_attempts == 0
                    && blockingSearch.status == ExperimentalStatus::Complete
                    && blockingSearch.record.proof_disproof.is_checkmate_success()
                    && blockingSearch.blocking_oracle_attempts > 0
                    && blockingSearch.blocking_source_positions > 0
                    && blockingSearch.blocking_source_positions < blockingSearch.blocking_oracle_attempts
                    && blockingSearch.blocking_oracle_proven > 0
                    && blockingSearch.blocking_oracle_nodes <= blockingSearch.nodes
                    && blockingSearchLine && blockingLimited.status == ExperimentalStatus::NodeLimit
                    && pos.key() == blockingSearchKey && pos.sfen() == blockingSearchSfen);
        tester.test("GPS path collection removes records during search", collectedRecords > 0);
        tester.test("GPS position collection removes records during search", collectedPositionRecords > 0);
        pos_init("+B+R5n1/5gk2/p1pps1gp1/4ppnsK/6pP1/1PPSP3L/PR1P1PP2/6S2/L2G1G3 w B2N2LP2p 1");
        const auto fallbackSfen = pos.sfen();
        const auto fallbackKey = pos.key();
        const auto fallbackRoot = experimental.search(pos, 5000, 50);
        RecordTable emptyProofTable(pos.side_to_move());
        const auto preferShortTree = experimental.search(pos, 5000, 50, 10000, nullptr, {}, {}, {},
                                                         {false, false, false, false, false, true});
        const auto preferShortLimited = experimental.search(pos, 5000, 50, 1, nullptr, {}, {}, {},
                                                            {false, false, false, false, false, true});
        tester.test("GPS solver can prioritize short proof-tree lines",
                    preferShortTree.status == ExperimentalStatus::Complete
                    && preferShortTree.record.proof_disproof.is_checkmate_success()
                    && preferShortTree.line.status == ProofLineStatus::Complete
                    && preferShortTree.line.moves.size() == 3
                    && preferShortLimited.status == ExperimentalStatus::Complete
                    && preferShortLimited.line.status == ProofLineStatus::NodeLimit
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        const auto defenseShort = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, {false, false, true});
        const auto defenseShortLimited = experimental.search(pos, 2, 50, 0, nullptr, {}, {}, {}, {false, false, true});
        const auto defenseShortShallow = experimental.search(pos, 5000, 2, 0, nullptr, {}, {}, {}, {false, false, true});
        tester.test("GPS defense child one-ply search honors proof and limits",
                    defenseShort.status == ExperimentalStatus::Complete
                    && defenseShort.record.proof_disproof.is_checkmate_success()
                    && defenseShort.short_search_nodes > 0
                    && defenseShort.line.status == ProofLineStatus::Complete
                    && defenseShortLimited.status == ExperimentalStatus::NodeLimit
                    && defenseShortShallow.short_search_nodes == 0
                    && defenseShortShallow.status != ExperimentalStatus::Complete
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        ShortSearchConfig defenseThreeConfig;
        defenseThreeConfig.defense_children = true;
        defenseThreeConfig.cache_defense_children = true;
        defenseThreeConfig.defense_three_ply = true;
        const auto defenseThree = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, defenseThreeConfig);
        const auto defenseThreeShallow = experimental.search(pos, 5000, 2, 0, nullptr, {}, {}, {}, defenseThreeConfig);
        const auto defenseThreeLimited = experimental.search(pos, 2, 50, 0, nullptr, {}, {}, {}, defenseThreeConfig);
        tester.test("GPS defense child three-ply search honors proof and limits",
                    defenseThree.status == ExperimentalStatus::Complete
                    && defenseThree.record.proof_disproof.is_checkmate_success()
                    && defenseThree.defense_three_ply_calls > 0
                    && defenseThree.line.status == ProofLineStatus::Complete
                    && defenseThreeShallow.defense_three_ply_calls == 0
                    && defenseThreeShallow.status != ExperimentalStatus::Complete
                    && defenseThreeLimited.status == ExperimentalStatus::NodeLimit
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        pos_init("7K1/9/NB2r4/L8/Bk7/r8/G1L6/9/9 b P 1");
        const auto threeChildSfen = pos.sfen();
        const auto threeChildKey = pos.key();
        const auto threeChild = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, defenseThreeConfig);
        tester.test("GPS defense child three-ply search proves a non-immediate mate",
                    threeChild.status == ExperimentalStatus::Complete
                    && threeChild.record.proof_disproof.is_checkmate_success()
                    && threeChild.defense_three_ply_proven > 0
                    && threeChild.line.status == ProofLineStatus::Complete
                    && pos.key() == threeChildKey && pos.sfen() == threeChildSfen);
        // 先読みで詰みを見つけない子の推定値を変えても、証明・局面復元を保つ。
        auto estimatedDefenseConfig = defenseThreeConfig;
        estimatedDefenseConfig.defense_three_ply = false;
        estimatedDefenseConfig.osl_fixed_depth_estimate = true;
        const auto estimatedDefense = experimental.search(pos, 100000, 50, 0, nullptr, {}, {}, {}, estimatedDefenseConfig);
        tester.test("GPS OSL fixed-depth estimate preserves mate search",
                    estimatedDefense.status == ExperimentalStatus::Complete
                    && estimatedDefense.record.proof_disproof.is_checkmate_success()
                    && estimatedDefense.short_search_nodes > 0 && estimatedDefense.defense_children_cached == 0
                    && estimatedDefense.line.status == ProofLineStatus::Complete
                    && pos.key() == threeChildKey && pos.sfen() == threeChildSfen);
        // 受方の応手後に得た片玉局面。OSLの生成順では歩打ちから3手詰めを証明する。
        pos_init("l2s5/2p1l+R3/sk1p5/2NBp4/Ll+B3+r2/9/1pP6/9/9 b GN2P3g2s2n11p 13");
        const auto fixedOrderSfen = pos.sfen();
        const auto fixedOrderNumbers = OslPieceNumbers::from_position(pos);
        const auto fixedOrderMate = fixedOrderNumbers
            ? find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, &*fixedOrderNumbers)
            : ShortMateResult{};
        tester.test("GPS OSL fixed-depth check order finds reference mate",
                    fixedOrderNumbers && fixedOrderMate.status == ShortMateStatus::Found
                    && fixedOrderMate.record.best_move == USIEngine::to_move(pos, "P*8d")
                    && pos.sfen() == fixedOrderSfen);
        // 本家は王手のない末端を返すが、その局面を表には保存しない。
        pos_init("l1ks5/2p6/sl1pl4/4p+R3/L5+r2/9/1pP6/9/9 b 3NP2b4g2sn12p 7");
        ShortSearchConfig noStoreLeafConfig;
        noStoreLeafConfig.osl_no_store_attack_leaf = true;
        const auto noStoreLeaf = experimental.search(pos, 10000, 50, 0, nullptr, {}, {}, {}, noStoreLeafConfig);
        const auto storedLeaf = experimental.search(pos, 10000, 50, 0, nullptr, {}, {}, {}, {});
        tester.test("GPS OSL attack leaf can skip transposition table storage",
                    noStoreLeaf.status == ExperimentalStatus::Complete
                    && noStoreLeaf.record.proof_disproof.is_checkmate_fail()
                    && noStoreLeaf.peak_position_records == 0
                    && storedLeaf.status == ExperimentalStatus::Complete
                    && storedLeaf.record.proof_disproof.is_checkmate_fail()
                    && storedLeaf.peak_position_records > 0);
        // muso006: 3f2fの受方末端は応手がなく、本家はその末端を表に保存しない。
        pos_init("l5S+P1/g8/1p1+B5/1P5p1/8+R/1S4+Rsp/8k/9/9 b L3Pb3g2s4n2l10p 1");
        const auto noStoreDefenseSfen = pos.sfen();
        ShortSearchConfig noStoreDefenseConfig;
        noStoreDefenseConfig.osl_no_store_defense_leaf = true;
        const auto noStoreDefense = experimental.search(pos, 10000, 50, 0, nullptr, {}, {}, {}, noStoreDefenseConfig);
        const auto storedDefenseLeaf = experimental.search(pos, 10000, 50, 0, nullptr, {}, {}, {}, {});
        tester.test("GPS OSL defense leaf can skip transposition table storage",
                    noStoreDefense.status == ExperimentalStatus::Complete
                    && noStoreDefense.record.proof_disproof.is_checkmate_success()
                    && storedDefenseLeaf.status == ExperimentalStatus::Complete
                    && storedDefenseLeaf.record.proof_disproof.is_checkmate_success()
                    && noStoreDefense.peak_position_records < storedDefenseLeaf.peak_position_records
                    && pos.sfen() == noStoreDefenseSfen);
        // 馬を動かすと角の利きが開くが、OSLの高速検出はその新しい利きを数えない。
        pos_init("l2s5/2pkl+R3/sl7/3+Bp4/L3B1+r2/9/1pP6/9/9 b 3N2P4g2sn12p 9");
        const auto discoveredSfen = pos.sfen();
        const Move discoveredMate = USIEngine::to_move(pos, "6d5c");
        const auto fullImmediate = find_one_ply_mate(pos, 10000);
        const auto oslFiltered = find_one_ply_mate(pos, 10000, nullptr, {}, nullptr, nullptr, nullptr, nullptr, true);
        tester.test("GPS OSL immediate filter rejects newly uncovered protection",
                    discoveredMate.is_ok() && !osl_immediate_matches_static_effects(pos, discoveredMate)
                    && fullImmediate.status == ShortMateStatus::Found
                    && fullImmediate.record.best_move == discoveredMate
                    && oslFiltered.status == ShortMateStatus::NotFound && pos.sfen() == discoveredSfen);
#if defined(GPS_DFPN_TRACE_COMPARE)
        {
            // muso012: 証明元の王手は対象局面では香に遮られる。
            auto target = std::make_unique<Position>();
            auto source = std::make_unique<Position>();
            target->set("2+r1l1R2/4p4/9/7Lk/1ln1+p1n2/p2s1sNng/9/4s4/2+p4+p1 b P2b3gsl12p 1");
            source->set("2+r1l1R2/4p4/9/8k/1ln1+p1n2/p2s1sNng/9/4s4/2+p4+p1 b LP2b3gsl12p 1");
            const auto targetBefore = target->sfen();
            const auto sourceBefore = source->sfen();
            const Move sourceMove = USIEngine::to_move(*source, "3a3d+");
            const Move targetMove = USIEngine::to_move(*target, "3a3d+");
            RecordTable table(BLACK);
            Record sourceProof(source->hand_of(BLACK), source->hand_of(WHITE));
            sourceProof.proof_disproof = ProofDisproof::checkmate();
            sourceProof.set_proof_pieces(HAND_ZERO);
            sourceProof.best_move = sourceMove;
            bool ready = sourceMove.is_ok() && source->pseudo_legal(sourceMove, true)
                      && source->legal(sourceMove) && source->gives_check(sourceMove)
                      && targetMove.is_ok() && target->pseudo_legal(targetMove, true)
                      && target->legal(targetMove) && !target->gives_check(targetMove)
                      && table.store(source->board_key(), sourceProof);
            if (ready) {
                target->do_move(targetMove);
                Record fakeProof(target->hand_of(BLACK), target->hand_of(WHITE));
                fakeProof.proof_disproof = ProofDisproof::checkmate();
                fakeProof.set_proof_pieces(HAND_ZERO);
                ready = table.store(target->board_key(), fakeProof);
                target->undo_move(targetMove);
            }
            OracleProofVerifier verifier;
            OracleVerifierConfig config;
            config.osl_native_path_visits = true;
            config.osl_reuse_unbounded_defense = true;
            const auto result = verifier.verify_guided(*target, *source, table, 1000, 3, nullptr, config);
            tester.test("GPS oracle counts and rejects a nonchecking source move",
                        ready && result.status == OracleVerifyStatus::Incomplete && result.nodes == 2
                        && target->sfen() == targetBefore && source->sfen() == sourceBefore);
        }
#endif
        // muso012: 香が移動元を利かすため、本家は釘付けを考慮せず2c2d+を見送る。
        pos_init("2+r1l2l1/4p1B2/7R1/8k/1ln1+p1n2/p2s1sNng/9/4s4/2+p4+p1 b Pb3gsl12p 1");
        const auto pinnedLanceSfen = pos.sfen();
        const Move pinnedLanceMove = USIEngine::to_move(pos, "2c2d+");
        const auto pinnedLanceFull = find_one_ply_mate(pos, 10000);
        const auto pinnedLanceOsl = find_one_ply_mate(pos, 10000, nullptr, {}, nullptr, nullptr, nullptr,
                                                      nullptr, true, nullptr, true);
        tester.test("GPS OSL immediate filter excludes enemy sliding attack behind mover",
                    pinnedLanceMove.is_ok() && !osl_immediate_matches_static_effects(pos, pinnedLanceMove)
                    && pinnedLanceFull.status == ShortMateStatus::Found
                    && pinnedLanceFull.record.best_move == pinnedLanceMove
                    && pinnedLanceOsl.status == ShortMateStatus::NotFound && pos.sfen() == pinnedLanceSfen);
        // muso001: 6b5cは詰みだが、本家の龍の高速検査は着手前の7cの利きで見送る。
        pos_init("4+B2l1/G1g+Rb4/3p4S/3kpS3/NG1+p5/7N1/9/9/9 b 2NPrg2s3l14p 1");
        const auto dragonOppositeSfen = pos.sfen();
        const Move dragonOppositeMove = USIEngine::to_move(pos, "6b5c");
        const auto dragonOppositeFull = find_one_ply_mate(pos, 10000);
        const auto dragonOppositeOsl = find_one_ply_mate(pos, 10000, nullptr, {}, nullptr, nullptr, nullptr,
                                                        nullptr, true, nullptr, true);
        tester.test("GPS OSL dragon immediate filter uses prior opposite-square effects",
                    dragonOppositeMove.is_ok() && !osl_immediate_matches_static_effects(pos, dragonOppositeMove)
                    && dragonOppositeFull.status == ShortMateStatus::Found
                    && dragonOppositeFull.record.best_move == dragonOppositeMove
                    && dragonOppositeOsl.status == ShortMateStatus::NotFound && pos.sfen() == dragonOppositeSfen);
        // muso002: 角を遠方へ動かし、背後の飛車も開く１手詰めはOSLの近接候補にない。
        pos_init("5g1l1/3+P4p/1R1B3k1/3np+BL2/6Sp1/5L2P/5rN2/6N2/8L b 3P3g3sn10p 13");
        const auto remoteDoubleSfen = pos.sfen();
        const Move remoteDouble = USIEngine::to_move(pos, "6c4a+");
        const auto fullRemoteDouble = find_one_ply_mate(pos, 10000);
        const auto oslRemoteDouble = find_one_ply_mate(pos, 10000, nullptr, {}, nullptr, nullptr, nullptr,
                                                       nullptr, true);
        tester.test("GPS OSL immediate filter excludes remote discovered check",
                    remoteDouble.is_ok() && !osl_immediate_matches_static_effects(pos, remoteDouble)
                    && fullRemoteDouble.status == ShortMateStatus::Found
                    && fullRemoteDouble.record.best_move == remoteDouble
                    && oslRemoteDouble.status == ShortMateStatus::NotFound && pos.sfen() == remoteDoubleSfen);
        // muso002: 4eへの角移動で4fの香を遮るが、6cを空けると8cの飛車が4cを守る。
        pos_init("5g3/3+P4p/1R1B2S2/3n2kSP/4p2p1/3+B1L3/5rN2/6N2/8L b 3P3g2sn2l10p 21");
        const auto blockedLanceSfen = pos.sfen();
        const Move blockedLanceMate = USIEngine::to_move(pos, "6c4e+");
        const auto fullBlockedLance = find_one_ply_mate(pos, 10000);
        const auto oslBlockedLance = find_one_ply_mate(pos, 10000, nullptr, {}, nullptr, nullptr, nullptr,
                                                       nullptr, true);
        tester.test("GPS OSL immediate filter excludes blocked static lance effect",
                    blockedLanceMate.is_ok() && !osl_immediate_matches_static_effects(pos, blockedLanceMate)
                    && fullBlockedLance.status == ShortMateStatus::Found
                    && fullBlockedLance.record.best_move == blockedLanceMate
                    && oslBlockedLance.status == ShortMateStatus::NotFound && pos.sfen() == blockedLanceSfen);
        // muso008: 角が移動すると香の利きが逃げ道5a・5bに通る。
        pos_init("1p3k1nn/7G+L/4B4/4L1l2/6p1R/6g2/4+p2N1/9/9 b Prb2g4snl14p 21");
        const auto openedLanceSfen = pos.sfen();
        const Move openedLanceMate = USIEngine::to_move(pos, "5c3a+");
        const auto fullOpenedLance = find_one_ply_mate(pos, 10000);
        const auto oslOpenedLance = find_one_ply_mate(pos, 10000, nullptr, {}, nullptr, nullptr, nullptr,
                                                      nullptr, true);
        tester.test("GPS OSL immediate filter matches pre-move escape effects",
                    openedLanceMate.is_ok() && !osl_immediate_matches_static_effects(pos, openedLanceMate)
                    && fullOpenedLance.status == ShortMateStatus::Found
                    && fullOpenedLance.record.best_move == openedLanceMate
                    && oslOpenedLance.status == ShortMateStatus::NotFound && pos.sfen() == openedLanceSfen);
        // muso002: 馬が香の前を空けると、玉が4bに逃げた後も香が利く。
        pos_init("5g1l1/3+P2s2/5k2p/3n5/4+B+BSp1/5L3/5rN2/6N2/8L b 6Pr3g2snl9p 1");
        const auto behindKingSfen = pos.sfen();
        const Move behindKingMate = USIEngine::to_move(pos, "4e5d");
        const auto fullBehindKing = find_one_ply_mate(pos, 10000);
        const auto oslBehindKing = find_one_ply_mate(pos, 10000, nullptr, {}, nullptr, nullptr, nullptr,
                                                     nullptr, true);
        tester.test("GPS OSL immediate filter accounts for vacated king square",
                    behindKingMate.is_ok() && !osl_immediate_matches_static_effects(pos, behindKingMate)
                    && fullBehindKing.status == ShortMateStatus::Found
                    && fullBehindKing.record.best_move == behindKingMate
                    && oslBehindKing.status == ShortMateStatus::NotFound && pos.sfen() == behindKingSfen);
        // muso003: 高速１手検査が見逃しても、３手探索は応手なしの終端を発見する。
        pos_init("nn3R3/1LS1p4/1p1+R5/k4g3/2G2l3/+nP7/3n5/2P2+B3/9 b B2g3s2l14p 1");
        const auto missedImmediateSfen = pos.sfen();
        const Move missedImmediateMove = USIEngine::to_move(pos, "7e8e");
        const auto missedImmediate = find_one_ply_mate(pos, 100000, nullptr, {}, nullptr, nullptr,
                                                        nullptr, nullptr, true);
        const auto recoveredImmediate = find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, nullptr,
                                                             nullptr, true, true);
        tester.test("GPS fixed-depth search finds mate missed by immediate filter",
                    missedImmediateMove.is_ok() && !osl_immediate_matches_static_effects(pos, missedImmediateMove)
                    && missedImmediate.status == ShortMateStatus::NotFound
                    && recoveredImmediate.status == ShortMateStatus::Found
                    && recoveredImmediate.record.best_move == missedImmediateMove
                    && recoveredImmediate.proof_plies == 1 && pos.sfen() == missedImmediateSfen);
        // muso003: 本家の高速検査は龍の移動 7b8a を候補から外す。
        pos_init("nn7/kS+R6/1p1+S5/9/2s2l3/+nP7/3n5/2P2+B3/9 b BG2Pr3gs3l13p 1");
        const auto dragonFilterSfen = pos.sfen();
        const Move dragonMate = USIEngine::to_move(pos, "7b8a");
        const auto dragonFull = find_one_ply_mate(pos, 100000);
        const auto dragonFiltered = find_one_ply_mate(pos, 100000, nullptr, {}, nullptr, nullptr,
                                                      nullptr, nullptr, true);
        tester.test("GPS OSL immediate filter rejects diagonal dragon case",
                    dragonMate.is_ok() && !osl_immediate_matches_static_effects(pos, dragonMate)
                    && dragonFull.status == ShortMateStatus::Found && dragonFull.record.best_move == dragonMate
                    && dragonFiltered.status == ShortMateStatus::NotFound && pos.sfen() == dragonFilterSfen);
        pos_init("nn7/2+R6/kp1+S5/9/2s2l3/+nP7/3n5/2P2+B3/9 b BGS2Pr3gs3l13p 1");
        const auto dragonNumbers = OslPieceNumbers::from_position(pos);
        const auto dragonThree = dragonNumbers
          ? find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, &*dragonNumbers, nullptr, true, true)
          : ShortMateResult{};
        tester.test("GPS OSL three-ply leaves muso003 dragon response unresolved",
                    dragonNumbers && dragonThree.status == ShortMateStatus::NotFound);
        // muso003: 桂に守られた歩を取る手は、開き王手でも本家の高速検査は見送る。
        pos_init("nnB6/1RS1p4/kp1G5/2g6/1G3+R3/+nP7/3n5/2P6/9 b Bg3s4l14p 1");
        const auto defendedCaptureSfen = pos.sfen();
        const Move defendedCapture = USIEngine::to_move(pos, "8b8c+");
        const auto captureFull = find_one_ply_mate(pos, 100000);
        const auto captureFiltered = find_one_ply_mate(pos, 100000, nullptr, {}, nullptr, nullptr,
                                                       nullptr, nullptr, true);
        tester.test("GPS OSL immediate filter rejects defended capture opening check",
                    defendedCapture.is_ok() && !osl_immediate_matches_static_effects(pos, defendedCapture)
                    && captureFull.status == ShortMateStatus::Found && captureFull.record.best_move == defendedCapture
                    && captureFiltered.status == ShortMateStatus::NotFound && pos.sfen() == defendedCaptureSfen);
        // muso040h: 桂が敵の利く駒を取る王手は、本家の高速１手検査が見つける。
        pos_init("7n1/4+B2P1/3S2l2/2l2k2P/4pp3/4sLpSr/4l2s1/3N5/+B8 b 2Pr4g2n11p 15");
        const Move defendedKnightCapture = USIEngine::to_move(pos, "6h5f");
        const auto knightCaptureFiltered = find_one_ply_mate(pos, 100000, nullptr, {}, nullptr, nullptr,
                                                             nullptr, nullptr, true);
        tester.test("GPS OSL immediate filter permits a defended knight capture",
                    defendedKnightCapture.is_ok() && osl_immediate_matches_static_effects(pos, defendedKnightCapture)
                    && knightCaptureFiltered.status == ShortMateStatus::Found
                    && knightCaptureFiltered.record.best_move == defendedKnightCapture);
        // muso003: 空の8eにも受方の金が利くため、本家は 8d8e を見送る。
        pos_init("1n7/1L1Bp4/1n7/1Gp2+R3/k1g2l3/+nP7/3n5/2P2+B3/9 b Pr2g4s2l13p 1");
        const auto defendedEmptySfen = pos.sfen();
        const Move defendedEmpty = USIEngine::to_move(pos, "8d8e");
        const auto emptyFull = find_one_ply_mate(pos, 100000);
        const auto emptyFiltered = find_one_ply_mate(pos, 100000, nullptr, {}, nullptr, nullptr,
                                                     nullptr, nullptr, true);
        tester.test("GPS OSL immediate filter rejects defended empty square",
                    defendedEmpty.is_ok() && !osl_immediate_matches_static_effects(pos, defendedEmpty)
                    && emptyFull.status == ShortMateStatus::Found && emptyFull.record.best_move == defendedEmpty
                    && emptyFiltered.status == ShortMateStatus::NotFound && pos.sfen() == defendedEmptySfen);
        // muso002: D2では金と香のどちらでも詰むが、本家は金打ちを先に見つける。
        pos_init("5s3/3+P2k2/9/3np2+RP/9/5L1p1/5rN2/9/8L b GNL5P2b3g3snl9p 1");
        const auto d2OrderSfen = pos.sfen();
        const auto orderedD2Mate = find_one_ply_mate(pos, 10000, nullptr, {}, nullptr, nullptr, nullptr,
                                                    nullptr, true, nullptr, true);
        tester.test("GPS OSL immediate order prefers gold mate in D2",
                    orderedD2Mate.status == ShortMateStatus::Found
                    && orderedD2Mate.record.best_move == USIEngine::to_move(pos, "G*2b")
                    && hand_count(orderedD2Mate.record.proof_pieces(), GOLD) == 1
                    && !hand_exists(orderedD2Mate.record.proof_pieces(), LANCE) && pos.sfen() == d2OrderSfen);
        // 一方、別の合駒を検証するA3では、本家は香打ちを使う３手詰めを先に見つける。
        pos_init("5s3/3+P2k2/7g+P/3np2+R1/9/5L3/5rN2/6N2/8L b GL8P2b2g3snl7p 1");
        const auto a3OrderSfen = pos.sfen();
        const auto a3Numbers = OslPieceNumbers::from_position(pos);
        const auto orderedA3Mate = a3Numbers
          ? find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, &*a3Numbers, nullptr, true, true)
          : ShortMateResult{};
        tester.test("GPS OSL A3 check order retains required lance",
                    a3Numbers && orderedA3Mate.status == ShortMateStatus::Found
                    && orderedA3Mate.record.best_move == USIEngine::to_move(pos, "L*3c")
                    && hand_count(orderedA3Mate.record.proof_pieces(), LANCE) == 1 && pos.sfen() == a3OrderSfen);
        // muso006: 飛車打ちは同じ方向では玉から遠い升を先に生成する。
        // 本家の固定深さ探索は R*9f を返し、証明駒は飛と金になる。
        pos_init("l3+N2+P1/6S2/5p3/kP7/5+R3/9/2L6/9/9 b RG2b3g3s3n2l15p 35");
        const auto longDropNumbers = OslPieceNumbers::from_position(pos);
        auto longDropChecks = generate_check_moves(pos).moves;
        const bool longDropOrdered = longDropNumbers
          && order_osl_generated_checks(pos, *longDropNumbers, longDropChecks);
        const auto longDropMate = longDropNumbers
          ? find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, &*longDropNumbers, nullptr, true, true)
          : ShortMateResult{};
        const auto rookFar = std::find(longDropChecks.begin(), longDropChecks.end(), USIEngine::to_move(pos, "R*9f"));
        const auto rookNear = std::find(longDropChecks.begin(), longDropChecks.end(), USIEngine::to_move(pos, "R*9e"));
        tester.test("GPS OSL A3 orders distant rook drops before near drops",
                    longDropOrdered && rookFar != longDropChecks.end() && rookNear != longDropChecks.end()
                    && rookFar < rookNear && longDropMate.status == ShortMateStatus::Found
                    && longDropMate.record.best_move == USIEngine::to_move(pos, "R*9f")
                    && hand_count(longDropMate.record.proof_pieces(), ROOK) == 1
                    && hand_count(longDropMate.record.proof_pieces(), GOLD) == 1);
        // muso002: 角の利きを遮る成桂は、移動先の升順ではなく駒の移動方向順。
        pos_init("7l1/3+P2+B2/7+Np/3np2sk/8s/5L1p1/5rN1L/9/9 b 2GNL4Prb2g2s10p 1");
        const auto bishopBlockNumbers = OslPieceNumbers::from_position(pos);
        auto bishopBlockChecks = generate_check_moves(pos).moves;
        const bool bishopBlockOrdered = bishopBlockNumbers
          && order_osl_generated_checks(pos, *bishopBlockNumbers, bishopBlockChecks);
        const auto bishopBlockMate = bishopBlockNumbers
          ? find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, &*bishopBlockNumbers, nullptr, true, true)
          : ShortMateResult{};
        tester.test("GPS OSL orders discovered checks by gold-like move direction",
                    bishopBlockOrdered && USIEngine::move(bishopBlockChecks)
                      == " 1g1e 2c1b 2c2b 2c2d 2c3c 2c1c G*2e"
                    && bishopBlockMate.status == ShortMateStatus::Found
                    && bishopBlockMate.record.best_move == USIEngine::to_move(pos, "2c2b")
                    && hand_count(bishopBlockMate.record.proof_pieces(), LANCE) == 1
                    && hand_count(bishopBlockMate.record.proof_pieces(), KNIGHT) == 1);
        // muso031h: 角の開き王手を作る龍は、移動方向と距離の順に生成する。
        pos_init("6g1k/9/P2n2+R1p/7N1/3p2p1P/3B1Pl2/p7N/2N4PG/3G1+p3 b LPrbg4s2l8p 57");
        const auto dragonOpenNumbers = OslPieceNumbers::from_position(pos);
        auto dragonOpenChecks = generate_check_moves(pos).moves;
        const bool dragonOpenOrdered = dragonOpenNumbers
          && order_osl_generated_checks(pos, *dragonOpenNumbers, dragonOpenChecks);
        const auto dragonOpenMate = dragonOpenNumbers
          ? find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, &*dragonOpenNumbers, nullptr, true, true)
          : ShortMateResult{};
        tester.test("GPS OSL orders dragon discovered checks by direction and distance",
                    dragonOpenOrdered && USIEngine::move(dragonOpenChecks)
                      == " 2d1b+ L*1b 3c4b 3c3b 3c3a 3c3d 3c3e 3c4c 3c5c 3c6c 3c2c 3c1c 3c2b"
                    && dragonOpenMate.status == ShortMateStatus::Found
                    && dragonOpenMate.record.best_move == USIEngine::to_move(pos, "3c3b")
                    && hand_count(dragonOpenMate.record.proof_pieces(), LANCE) == 1);
        // muso041: 龍の利きを開く馬は移動方向・距離の順で固定深さ探索する。
        pos_init("4n4/lk1+B1+R1+P1/s8/2Pp2Pb1/s2N3sN/N1+l1Pp3/9/9/6L2 b GPr3gsl11p 5");
        const auto horseOpenNumbers = OslPieceNumbers::from_position(pos);
        auto horseOpenChecks = generate_check_moves(pos).moves;
        const bool horseOpenOrdered = horseOpenNumbers
          && order_osl_generated_checks(pos, *horseOpenNumbers, horseOpenChecks);
        const auto horseOpenMate = horseOpenNumbers
          ? find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, &*horseOpenNumbers, nullptr, true, true)
          : ShortMateResult{};
        const auto horseOpenFirst = std::find(horseOpenChecks.begin(), horseOpenChecks.end(), USIEngine::to_move(pos, "6b7c"));
        const auto horseOpenSecond = std::find(horseOpenChecks.begin(), horseOpenChecks.end(), USIEngine::to_move(pos, "6b7b"));
        tester.test("GPS OSL orders discovered checks by horse move direction",
                    horseOpenOrdered && horseOpenFirst != horseOpenChecks.end()
                    && horseOpenSecond != horseOpenChecks.end() && horseOpenFirst < horseOpenSecond
                    && horseOpenMate.status == ShortMateStatus::Found
                    && horseOpenMate.record.best_move == USIEngine::to_move(pos, "6b7c")
                    && hand_count(horseOpenMate.record.proof_pieces(), GOLD) == 0);
        // muso047: 玉から筋・段ともに離れた龍は縦移動の王手を先に調べる。
        pos_init("3l5/9/3l2S2/9/+p8/1+p3B+R2/1NN6/2G1p1g1k/3+p5 b GSL2Prbg2s2nl12p 23");
        const auto dragonCrossNumbers = OslPieceNumbers::from_position(pos);
        auto dragonCrossChecks = generate_check_moves(pos).moves;
        const bool dragonCrossOrdered = dragonCrossNumbers
          && order_osl_generated_checks(pos, *dragonCrossNumbers, dragonCrossChecks);
        const auto dragonCrossMate = dragonCrossNumbers
          ? find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, &*dragonCrossNumbers, nullptr, true, true)
          : ShortMateResult{};
        const auto dragonVertical = std::find(dragonCrossChecks.begin(), dragonCrossChecks.end(), USIEngine::to_move(pos, "3f3h"));
        const auto dragonHorizontal = std::find(dragonCrossChecks.begin(), dragonCrossChecks.end(), USIEngine::to_move(pos, "3f1f"));
        tester.test("GPS OSL orders vertical long rook checks before horizontal checks",
                    dragonCrossOrdered && dragonVertical != dragonCrossChecks.end()
                    && dragonHorizontal != dragonCrossChecks.end() && dragonVertical < dragonHorizontal
                    && dragonCrossMate.status == ShortMateStatus::Found
                    && dragonCrossMate.record.best_move == USIEngine::to_move(pos, "3f3h")
                    && hand_count(dragonCrossMate.record.proof_pieces(), GOLD) == 0);
        // muso051: 桂による香の開きと直接王手が、同じ２手を重複して生成する。
        pos_init("9/2p6/2sk5/+Pp2RPp2/1l5s1/p1l1R4/P1lN5/+B+p1L+b4/2+p6 b 4g2s3n9p 15");
        const auto duplicateNumbers = OslPieceNumbers::from_position(pos);
        auto duplicateChecks = generate_check_moves(pos).moves;
        append_osl_duplicate_lance_knight_checks(pos, duplicateChecks);
        auto duplicateOrdered = duplicateChecks;
        const bool duplicatesOrdered = duplicateNumbers
          && order_osl_generated_checks(pos, *duplicateNumbers, duplicateOrdered);
        const auto duplicateOrder = RecordMoveOrder::make(duplicateChecks, duplicateOrdered, true);
        const auto duplicateLeft = USIEngine::to_move(pos, "6g5e");
        const auto duplicateRight = USIEngine::to_move(pos, "6g7e");
        tester.test("GPS OSL preserves duplicate lance-opening knight checks",
                    duplicatesOrdered && duplicateOrder
                    && std::count(duplicateOrdered.begin(), duplicateOrdered.end(), duplicateLeft) == 2
                    && std::count(duplicateOrdered.begin(), duplicateOrdered.end(), duplicateRight) == 2
                    && !RecordMoveOrder::make(duplicateChecks, duplicateOrdered));
        // muso028: 飛車の成・不成の取りを２手に数えると本家より早く打ち切る。
        pos_init("4+R2+Pl/3gp4/1+P2Nk2S/6p2/8B/3l1SP1N/9/3r1L3/5N1Sg b GNbgsl13p 7");
        const auto capturePromotionNumbers = OslPieceNumbers::from_position(pos);
        const auto capturePromotionMate = capturePromotionNumbers
          ? find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, &*capturePromotionNumbers, nullptr, true, true)
          : ShortMateResult{};
        tester.test("GPS OSL A3 defers unpromoted capture when counting escapes",
                    capturePromotionMate.status == ShortMateStatus::Found
                    && capturePromotionMate.record.best_move == USIEngine::to_move(pos, "4f5e"));
        // muso002: 金打ちに４応手あり、本家の固定深さ探索は未確定にする。
        pos_init("5k1l1/3+P1r3/4+Bsp1+L/3np4/9/5L1p1/5rN2/9/9 b 2G4Pb2g3s2nl10p 1");
        const auto a3CutSfen = pos.sfen();
        const auto a3CutNumbers = OslPieceNumbers::from_position(pos);
        const auto a3Full = find_three_ply_mate(pos, 100000);
        const auto a3Cut = a3CutNumbers
          ? find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, &*a3CutNumbers, nullptr, true, true)
          : ShortMateResult{};
        tester.test("GPS OSL A3 leaves many capture and king escapes unresolved",
                    a3CutNumbers && a3Full.status == ShortMateStatus::Found
                    && a3Full.record.best_move == USIEngine::to_move(pos, "G*5b")
                    && a3Cut.status == ShortMateStatus::NotFound && pos.sfen() == a3CutSfen);
        // muso002: 最後の4c2aを本家の高速１手検査は見送る。
        pos_init("5g1l1/3+P2k2/5pps+L/3n+B+B3/9/5L1p1/5rN2/9/9 b GN5Pr2g3snl9p 1");
        const auto a3FilterSfen = pos.sfen();
        const auto a3FilterNumbers = OslPieceNumbers::from_position(pos);
        const auto a3WithoutFilter = a3FilterNumbers
          ? find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, &*a3FilterNumbers, nullptr, true)
          : ShortMateResult{};
        const auto a3WithFilter = a3FilterNumbers
          ? find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, &*a3FilterNumbers, nullptr, true, true)
          : ShortMateResult{};
        tester.test("GPS OSL A3 applies immediate filter to final check",
                    a3FilterNumbers && a3WithoutFilter.status == ShortMateStatus::Found
                    && a3WithoutFilter.record.best_move == USIEngine::to_move(pos, "4d4c")
                    && a3WithFilter.status == ShortMateStatus::NotFound && pos.sfen() == a3FilterSfen);
        // muso008: 龍が3cへの利きを失う代わりに、5aの馬の利きが開く。
        pos_init("1p2+B2nn/5+R2p/7k1/5Ll1L/6p1R/6g2/4+p2N1/9/9 b BGL2g4sn14p 9");
        const auto openedBishopSfen = pos.sfen();
        const Move openedBishopMate = USIEngine::to_move(pos, "4b1b");
        const bool filteredBishopMate = openedBishopMate.is_ok()
            && !osl_immediate_matches_static_effects(pos, openedBishopMate);
        bool openedBishopIsMate = false;
        if (openedBishopMate.is_ok() && pos.pseudo_legal(openedBishopMate, true)
            && pos.legal(openedBishopMate) && pos.gives_check(openedBishopMate))
        {
            pos.do_move(openedBishopMate);
            const auto replies = generate_escape_moves(pos);
            openedBishopIsMate = replies.in_check && replies.moves.empty();
            pos.undo_move(openedBishopMate);
        }
        tester.test("GPS OSL immediate filter rejects replaced escape protection",
                    filteredBishopMate && openedBishopIsMate && pos.sfen() == openedBishopSfen);
        CheckMoves bishopChecks;
        std::vector<EscapeMoves> bishopEscapes;
        const auto bishopFiltered = find_one_ply_mate(pos, 10000, nullptr, {}, nullptr, &bishopChecks,
                                                       &bishopEscapes, nullptr, true);
        const auto bishopCheckIt = std::find(bishopChecks.moves.begin(), bishopChecks.moves.end(), openedBishopMate);
        const auto bishopCheckIndex = std::size_t(bishopCheckIt - bishopChecks.moves.begin());
        tester.test("GPS OSL filtered check still generates escapes for deeper search",
                    bishopCheckIt != bishopChecks.moves.end() && bishopCheckIndex < bishopEscapes.size()
                    && bishopEscapes[bishopCheckIndex].in_check && bishopEscapes[bishopCheckIndex].moves.empty()
                    && bishopFiltered.status != ShortMateStatus::NodeLimit && pos.sfen() == openedBishopSfen);
        const auto filteredBishopThree = find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, nullptr, nullptr, false, true);
        tester.test("GPS three-ply search checks terminal positions after immediate filter",
                    filteredBishopThree.status == ShortMateStatus::Found
                    && filteredBishopThree.proof_plies == 1
                    && filteredBishopThree.record.best_move == openedBishopMate
                    && pos.sfen() == openedBishopSfen);
        // 同じ升の銀打ちと金打ちがともに詰み。本家は金打ちを先に選ぶ。
        pos_init("2ks5/2p6/ll1pl4/2N1p4/L8/9/1pP6/9/9 b RGS2NPr2b3g2sn12p 15");
        const auto orderedImmediateSfen = pos.sfen();
        const auto ordinaryImmediate = find_one_ply_mate(pos, 10000);
        const auto orderedImmediate = find_one_ply_mate(pos, 10000, nullptr, {}, nullptr, nullptr, nullptr,
                                                        nullptr, false, nullptr, true);
        tester.test("GPS OSL immediate order prioritizes gold drop",
                    ordinaryImmediate.status == ShortMateStatus::Found
                    && ordinaryImmediate.record.best_move == USIEngine::to_move(pos, "S*8b")
                    && orderedImmediate.status == ShortMateStatus::Found
                    && orderedImmediate.record.best_move == USIEngine::to_move(pos, "G*8b")
                    && pos.sfen() == orderedImmediateSfen);
        // 本家は7e9cに対する9a9cの応手にG*8bを選び、金を証明駒に含める。
        pos_init("l1ks5/2p6/sl1pl4/2N1p4/L1+B6/9/1pP6/9/9 b RG2NPrb3g2sn12p 13");
        const auto proofOrderSfen = pos.sfen();
        const auto proofOrderNumbers = OslPieceNumbers::from_position(pos);
        const auto proofOrder = proofOrderNumbers
          ? find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, &*proofOrderNumbers, nullptr, true)
          : ShortMateResult{};
        const auto proofOrderFiltered = proofOrderNumbers
          ? find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, &*proofOrderNumbers, nullptr, true, true)
          : ShortMateResult{};
        tester.test("GPS OSL immediate order preserves gold in three-ply proof",
                    proofOrder.status == ShortMateStatus::Found
                    && proofOrder.record.best_move == USIEngine::to_move(pos, "7e9c")
                    && hand_count(proofOrder.record.proof_pieces(), GOLD) == 1
                    && proofOrderFiltered.status == ShortMateStatus::Found
                    && proofOrderFiltered.record.best_move == proofOrder.record.best_move
                    && hand_count(proofOrderFiltered.record.proof_pieces(), GOLD) == 1
                    && pos.sfen() == proofOrderSfen);
        // muso006: 桂打ちと龍移動がいずれも即詰み。本家は龍移動を先に選ぶ。
        pos_init("l4+S1+P1/g1+LP5/1p1+B5/1k7/1N2N4/1S7/+R8/2p2+r3/9 b SNb3gsn2l14p 1");
        const auto immediateRootSfen = pos.sfen();
        const auto immediateRootNumbers = OslPieceNumbers::from_position(pos);
        const auto immediateRoot = immediateRootNumbers
          ? find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, &*immediateRootNumbers, nullptr, true, true)
          : ShortMateResult{};
        tester.test("GPS three-ply immediate check uses OSL ordering at root",
                    immediateRoot.status == ShortMateStatus::Found && immediateRoot.proof_plies == 1
                    && immediateRoot.record.best_move == USIEngine::to_move(pos, "9g9e")
                    && !hand_exists(immediateRoot.record.proof_pieces(), KNIGHT)
                    && pos.sfen() == immediateRootSfen);
        // 本家が合駒のシミュレーション中に3手探索で証明した局面。
        pos_init("l2sk4/2p1lr3/sl1pn1+B2/2N1p4/L1+B6/9/1pP6/9/9 b R2N2P4g2s11p 1");
        const auto oracleThreeSfen = pos.sfen();
        RecordTable emptyOracle(BLACK);
        OracleProofVerifier shortOracle;
        OracleVerifierConfig shortOracleConfig;
        shortOracleConfig.three_ply_fallback = true;
        const auto oracleThree = shortOracle.verify(pos, emptyOracle, 100000, 3, nullptr, shortOracleConfig);
        const auto oracleThreeLimited = shortOracle.verify(pos, emptyOracle, 1, 3, nullptr, shortOracleConfig);
        bool oracleThreeLine = oracleThree.status == OracleVerifyStatus::Proven && !oracleThree.line.empty();
        std::size_t oracleThreeApplied = 0;
        for (const Move move : oracleThree.line)
        {
            if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                || (pos.side_to_move() == BLACK && !pos.gives_check(move)))
            {
                oracleThreeLine = false;
                break;
            }
            pos.do_move(move);
            ++oracleThreeApplied;
        }
        if (oracleThreeLine)
        {
            const auto escapes = generate_escape_moves(pos);
            oracleThreeLine = escapes.in_check && escapes.moves.empty();
        }
        while (oracleThreeApplied)
            pos.undo_move(oracleThree.line[--oracleThreeApplied]);
        tester.test("GPS oracle verifier three-ply fallback returns a legal mate line",
                    oracleThreeLine && oracleThree.record.proof_disproof.is_checkmate_success()
                    && oracleThreeLimited.status == OracleVerifyStatus::NodeLimit
                    && pos.sfen() == oracleThreeSfen);
        PathTable forbiddenOraclePaths(BLACK);
        for (const Move check : generate_check_moves(pos).moves)
        {
            pos.do_move(check);
            LoopToDominance loop;
            forbiddenOraclePaths.allocate(pos.board_key(), pos.hand_of(BLACK), 1, loop).visiting = true;
            pos.undo_move(check);
        }
        auto repeatingOracleConfig = shortOracleConfig;
        repeatingOracleConfig.ancestor_paths = &forbiddenOraclePaths;
        const auto repeatingOracle = shortOracle.verify(pos, emptyOracle, 100000, 3, nullptr, repeatingOracleConfig);
        const auto localRepetition = find_three_ply_mate(pos, 100000, nullptr, {}, nullptr, nullptr,
                                                         &forbiddenOraclePaths);
        tester.test("GPS oracle three-ply fallback rejects ancestor repetitions",
                    repeatingOracle.status == OracleVerifyStatus::Incomplete
                    && localRepetition.status == ShortMateStatus::NotFound && pos.sfen() == oracleThreeSfen);
        bool otherBlocksProven = true;
        for (const char* sfen : {
               "l2sk4/2p1ls3/sl1pn1+B2/2N1p4/L1+B6/9/1pP6/9/9 b R2N2Pr4gs11p 1",
               "l2sk4/2p1lg3/sl1pn1+B2/2N1p4/L1+B6/9/1pP6/9/9 b R2N2Pr3g2s11p 1"})
        {
            pos_init(sfen);
            const auto result = shortOracle.verify(pos, emptyOracle, 100000, 3, nullptr, shortOracleConfig);
            bool valid = result.status == OracleVerifyStatus::Proven && !result.line.empty();
            std::size_t applied = 0;
            for (const Move move : result.line)
            {
                if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                    || (pos.side_to_move() == BLACK && !pos.gives_check(move)))
                {
                    valid = false;
                    break;
                }
                pos.do_move(move);
                ++applied;
            }
            if (valid)
            {
                const auto escapes = generate_escape_moves(pos);
                valid = escapes.in_check && escapes.moves.empty();
            }
            while (applied)
                pos.undo_move(result.line[--applied]);
            otherBlocksProven &= valid && pos.sfen() == sfen;
        }
        tester.test("GPS oracle three-ply fallback verifies other blocking pieces", otherBlocksProven);
        auto capturePawn = std::make_unique<Position>();
        auto captureSilver = std::make_unique<Position>();
        capturePawn->set("4k4/9/9/9/9/9/4p4/4G4/4K4 b - 1");
        captureSilver->set("4k4/9/9/9/9/9/4s4/4G4/4K4 b - 1");
        const Move sharedCapture = USIEngine::to_move(*capturePawn, "5h5g");
        tester.test("GPS grandparent matching distinguishes captured pieces",
                    sharedCapture.is_ok() && capturePawn->pseudo_legal(sharedCapture, true)
                    && captureSilver->pseudo_legal(sharedCapture, true)
                    && same_grandparent_capture(*capturePawn, *capturePawn, sharedCapture)
                    && !same_grandparent_capture(*capturePawn, *captureSilver, sharedCapture));
        // 後続の既存検査は直前に用意した局面を使用する。
        pos_init(threeChildSfen);
        ShortSearchConfig oslOrderConfig;
        oslOrderConfig.osl_move_order = true;
        const auto orderedChecks = generate_check_moves(pos, true).moves;
        const auto orderedChecksAgain = generate_check_moves(pos, true).moves;
        const auto orderedSearch = experimental.search(pos, 5000, 50, 100000, nullptr, {}, {}, {}, oslOrderConfig);
        tester.test("GPS OSL segment order is stable during search",
                    orderedChecks == orderedChecksAgain
                    && orderedSearch.status == ExperimentalStatus::Complete
                    && orderedSearch.record.proof_disproof.is_checkmate_success()
                    && orderedSearch.line.status == ProofLineStatus::Complete
                    && pos.key() == threeChildKey && pos.sfen() == threeChildSfen);
        auto cappedDefenseConfig = defenseThreeConfig;
        cappedDefenseConfig.defense_three_ply_node_limit = 1;
        const auto cappedDefense = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, cappedDefenseConfig);
        const auto cappedGlobal = experimental.search(pos, 2, 50, 0, nullptr, {}, {}, {}, cappedDefenseConfig);
        tester.test("GPS capped defense search continues and honors global limit",
                    cappedDefense.defense_three_ply_capped > 0
                    && cappedDefense.status == ExperimentalStatus::Complete
                    && cappedDefense.record.proof_disproof.is_checkmate_success()
                    && cappedDefense.line.status == ProofLineStatus::Complete
                    && cappedDefense.nodes <= 5000
                    && cappedGlobal.status == ExperimentalStatus::NodeLimit && cappedGlobal.nodes <= 2
                    && pos.key() == threeChildKey && pos.sfen() == threeChildSfen);
        auto totalDefenseConfig = defenseThreeConfig;
        totalDefenseConfig.defense_three_ply_total_limit = 1;
        const auto totalDefense = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, totalDefenseConfig);
        const auto totalGlobal = experimental.search(pos, 2, 50, 0, nullptr, {}, {}, {}, totalDefenseConfig);
        tester.test("GPS defense total short-search limit continues search",
                    totalDefense.defense_three_ply_total_capped > 0
                    && totalDefense.defense_three_ply_calls == 0
                    && totalDefense.status == ExperimentalStatus::Complete
                    && totalDefense.record.proof_disproof.is_checkmate_success()
                    && totalDefense.line.status == ProofLineStatus::Complete && totalDefense.nodes <= 5000
                    && totalGlobal.status == ExperimentalStatus::NodeLimit && totalGlobal.nodes <= 2
                    && pos.key() == threeChildKey && pos.sfen() == threeChildSfen);
        auto treeDefenseConfig = defenseThreeConfig;
        treeDefenseConfig.defense_three_ply_node_limit = 64;
        const auto treeDefense = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {}, treeDefenseConfig);
        const auto cappedTree = experimental.search(pos, 5000, 50, 100000, nullptr, {}, {}, {}, treeDefenseConfig);
        tester.test("GPS defense three-ply proof supports all-defense traversal",
                    cappedTree.status == ExperimentalStatus::Complete
                    && cappedTree.record.proof_disproof.is_checkmate_success()
                    && cappedTree.defense_three_ply_proven > 0
                    && cappedTree.line.status == ProofLineStatus::Complete
                    && cappedTree.proof_tree_nodes > 0 && cappedTree.nodes == treeDefense.nodes
                    && pos.key() == threeChildKey && pos.sfen() == threeChildSfen);
        // cshogiのOSL版が不詰と判定した、表回収と3手証明の両方を伴う局面。
        pos_init("9/9/9/6K2/5R3/7k1/4S4/5g3/4S3N b P 1");
        const auto gcThreeSfen = pos.sfen();
        const auto gcThreeKey = pos.key();
        auto gcThreeConfig = defenseThreeConfig;
        gcThreeConfig.defense_three_ply_node_limit = 64;
        gcThreeConfig.defense_three_ply_total_limit = 256;
        TableLimits gcThreeLimits;
        gcThreeLimits.position_record_bytes = gcThreeLimits.path_record_bytes = gcThreeLimits.path_twin_bytes = 65536;
        const auto gcThree = experimental.search(pos, 5000, 50, 0, nullptr, {128, 64}, {128, 64, 10},
                                                  gcThreeLimits, gcThreeConfig);
        tester.test("GPS defense three-ply search survives table collection",
                    gcThree.defense_three_ply_proven > 0
                    && gcThree.path_records_collected > 0 && gcThree.records_collected > 0
                    && make_engine_result(pos, gcThree).status != EngineResultStatus::Mate
                    && pos.key() == gcThreeKey && pos.sfen() == gcThreeSfen);
        pos_init(fallbackSfen);
        const auto quickDefense = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {},
                                                       {false, false, true, true, true});
        tester.test("GPS quick defense-child search produces mate proof",
                    quickDefense.status == ExperimentalStatus::Complete
                    && quickDefense.record.proof_disproof.is_checkmate_success()
                    && quickDefense.short_search_nodes > 0
                    && quickDefense.line.status == ProofLineStatus::Complete
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        const auto cachedDefense = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {},
                                                        {false, false, true, true});
        const auto limitedCache = experimental.search(pos, 5000, 50, 0, nullptr, {}, {}, {0, 1},
                                                       {false, false, true, true});
        tester.test("GPS caches proven defense children and respects table limit",
                    cachedDefense.status == ExperimentalStatus::Complete
                    && cachedDefense.record.proof_disproof.is_checkmate_success()
                    && cachedDefense.defense_children_cached > 0
                    && cachedDefense.line.status == ProofLineStatus::Complete
                    && limitedCache.status == ExperimentalStatus::TableLimit
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        bool defenseShortLegal = defenseShort.line.status == ProofLineStatus::Complete;
        const Color defenseShortAttack = pos.side_to_move();
        std::size_t defenseShortApplied = 0;
        for (Move move : defenseShort.line.moves)
        {
            if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                || (pos.side_to_move() == defenseShortAttack && !pos.gives_check(move)))
            {
                defenseShortLegal = false;
                break;
            }
            pos.do_move(move);
            ++defenseShortApplied;
        }
        defenseShortLegal &= pos.side_to_move() != defenseShortAttack && pos.checkers()
                          && MoveList<LEGAL_ALL>(pos).size() == 0;
        while (defenseShortApplied)
            pos.undo_move(defenseShort.line.moves[--defenseShortApplied]);
        tester.test("GPS defense child search returns a legal proof line",
                    defenseShortLegal && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        CheckMoves reusedChecks;
        std::vector<EscapeMoves> reusedEscapes;
        const auto expectedChecks = generate_check_moves(pos);
        const auto oneBeforeThree = find_one_ply_mate(pos, 100000, nullptr, {}, nullptr, &reusedChecks, &reusedEscapes);
        const bool reusedChecksMatch = reusedChecks.moves == expectedChecks.moves
                                    && reusedChecks.has_pawn_checkmate == expectedChecks.has_pawn_checkmate;
        bool reusedEscapesMatch = reusedEscapes.size() == expectedChecks.moves.size();
        for (std::size_t i = 0; reusedEscapesMatch && i < expectedChecks.moves.size(); ++i)
        {
            pos.do_move(expectedChecks.moves[i]);
            const auto actual = generate_escape_moves(pos);
            pos.undo_move(expectedChecks.moves[i]);
            reusedEscapesMatch = reusedEscapes[i].in_check == actual.in_check
                              && reusedEscapes[i].moves == actual.moves;
        }
        std::atomic<bool> stoppedBeforeChecks{true};
        const auto stoppedWithChecks = find_one_ply_mate(pos, 100000, &stoppedBeforeChecks, {}, nullptr,
                                                         &reusedChecks, &reusedEscapes);
        tester.test("GPS three-ply search reuses generated checks from one-ply search",
                    oneBeforeThree.status == ShortMateStatus::NotFound && reusedChecksMatch && reusedEscapesMatch
                    && stoppedWithChecks.status == ShortMateStatus::Stopped && reusedChecks.moves.empty() && reusedEscapes.empty()
                    && !reusedChecks.has_pawn_checkmate && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        const auto threeProof = find_three_ply_mate(pos, 100000);
        std::atomic<std::uint64_t> shortProgress{42};
        const auto threeWithProgress = find_three_ply_mate(pos, 100000, nullptr, {&shortProgress, 42});
        tester.test("GPS three-ply progress includes nested one-ply search",
                    threeWithProgress.status == threeProof.status && threeWithProgress.nodes == threeProof.nodes
                    && shortProgress.load(std::memory_order_relaxed) == 42 + threeWithProgress.nodes);
        const auto threeProofExact = find_three_ply_mate(pos, threeProof.nodes);
        const auto threeProofLimited = find_three_ply_mate(pos, threeProof.nodes ? threeProof.nodes - 1 : 0);
        std::atomic<bool> threeProofStop{true};
        const auto threeProofStopped = find_three_ply_mate(pos, 100000, &threeProofStop);
        tester.test("GPS fixed-depth three-ply search returns bounded proof pieces",
                    threeProof.status == ShortMateStatus::Found && threeProof.nodes > 0 && threeProof.proof_plies == 3
                    && threeProof.record.proof_disproof.is_checkmate_success()
                    && threeProof.record.pieces_type == RecordBase::PiecesType::Proof
                    && hand_is_equal_or_superior(pos.hand_of(pos.side_to_move()), threeProof.record.proof_pieces())
                    && threeProofExact.status == ShortMateStatus::Found && threeProofExact.nodes == threeProof.nodes
                    && threeProofLimited.status == ShortMateStatus::NodeLimit
                    && threeProofStopped.status == ShortMateStatus::Stopped
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        {
            // ３手詰めをオラクルに登録し、応手後の攻方局面の証明だけを通知する。
            // 通知先は局面表を変更せず、通知された各手を独立に検査する。
            RecordTable hints(pos.side_to_move());
            bool ready = threeProof.status == ShortMateStatus::Found
                      && hints.store(pos.board_key(), threeProof.record);
            std::size_t escapeCount = 0;
            std::vector<std::pair<std::string, Move>> expectedMoves;
            const Move check = threeProof.record.best_move;
            if (ready)
            {
                pos.do_move(check);
                const auto escapes = generate_escape_moves(pos);
                escapeCount = escapes.moves.size();
                for (Move escape : escapes.moves)
                {
                    pos.do_move(escape);
                    const auto one = find_one_ply_mate(pos, 100000);
                    ready &= one.status == ShortMateStatus::Found && hints.store(pos.board_key(), one.record);
                    expectedMoves.emplace_back(pos.sfen(), escape);
                    pos.undo_move(escape);
                }
                pos.undo_move(check);
            }
            using ObservedProof = std::tuple<std::string, Record, int, std::uint64_t>;
            std::vector<ObservedProof> observed;
            OracleVerifierConfig config;
            config.proven_context = &observed;
            config.on_proven = [](void* context, const Position& p, const Record& r, int maxPlies, std::uint64_t nodes) {
                static_cast<std::vector<ObservedProof>*>(context)->emplace_back(p.sfen(), r, maxPlies, nodes);
            };
            OracleProofVerifier verifier;
            const auto verified = verifier.verify(pos, hints, 100000, 3, nullptr, config);
            bool valid = ready && escapeCount && verified.status == OracleVerifyStatus::Proven
                      && observed.size() == escapeCount;
            for (const auto& [sfen, record, maxPlies, nodes] : observed)
            {
                auto child = std::make_unique<Position>();
                child->set(sfen);
                const Move mate = record.best_move;
                const bool legal = maxPlies == 1 && nodes > 0 && record.proof_disproof.is_checkmate_success() && mate.is_ok()
                                && child->pseudo_legal(mate, true) && child->legal(mate) && child->gives_check(mate);
                valid &= legal;
                valid &= std::find(expectedMoves.begin(), expectedMoves.end(), std::pair{sfen, record.last_move})
                      != expectedMoves.end();
                if (legal)
                {
                    child->do_move(mate);
                    valid &= generate_escape_moves(*child).moves.empty();
                }
            }
            observed.clear();
            const auto depthLimited = verifier.verify(pos, hints, 100000, 2, nullptr, config);
            valid &= depthLimited.status == OracleVerifyStatus::DepthLimit && observed.empty();
            const auto nodeLimited = verifier.verify(pos, hints, 1, 3, nullptr, config);
            valid &= nodeLimited.status == OracleVerifyStatus::NodeLimit && observed.empty();
            std::atomic<bool> stopped{true};
            const auto stoppedResult = verifier.verify(pos, hints, 100000, 3, &stopped, config);
            valid &= stoppedResult.status == OracleVerifyStatus::Stopped && observed.empty();
            RecordTable empty(pos.side_to_move());
            auto directConfig = config;
            directConfig.three_ply_fallback = true;
            const auto direct = verifier.verify(pos, empty, 100000, 3, nullptr, directConfig);
            valid &= direct.status == OracleVerifyStatus::Proven && direct.direct_short_proof && observed.empty();
            PathTable repetitions(pos.side_to_move());
            pos.do_move(check);
            LoopToDominance loop;
            repetitions.allocate(pos.board_key(), pos.hand_of(BLACK), 1, loop).visiting = true;
            pos.undo_move(check);
            auto repeatConfig = config;
            repeatConfig.ancestor_paths = &repetitions;
            const auto repeated = verifier.verify(pos, hints, 100000, 3, nullptr, repeatConfig);
            valid &= repeated.status == OracleVerifyStatus::Incomplete && observed.empty();
            auto partialPos = std::make_unique<Position>();
            partialPos->set("l1ks5/2p6/sl1pl4/2N1p4/L1+B6/9/1pP6/9/9 b RG2NPrb3g2sn12p 13");
            const auto partialBefore = partialPos->sfen();
            const auto partialProof = find_three_ply_mate(*partialPos, 100000);
            RecordTable partialHints(partialPos->side_to_move());
            bool partialReady = partialProof.status == ShortMateStatus::Found
                             && partialHints.store(partialPos->board_key(), partialProof.record);
            if (partialReady)
            {
                partialPos->do_move(partialProof.record.best_move);
                const auto escapes = generate_escape_moves(*partialPos);
                partialReady &= escapes.moves.size() > 1;
                if (!escapes.moves.empty())
                {
                    partialPos->do_move(escapes.moves.front());
                    const auto first = find_one_ply_mate(*partialPos, 100000);
                    partialReady &= first.status == ShortMateStatus::Found
                                 && partialHints.store(partialPos->board_key(), first.record);
                    partialPos->undo_move(escapes.moves.front());
                }
                partialPos->undo_move(partialProof.record.best_move);
            }
            const auto partial = verifier.verify(*partialPos, partialHints, 100000, 3, nullptr, config);
            bool partialValid = partialReady && partial.status == OracleVerifyStatus::Incomplete
                             && observed.size() == 1 && partialPos->sfen() == partialBefore;
            for (const auto& [sfen, record, maxPlies, nodes] : observed)
            {
                auto child = std::make_unique<Position>();
                child->set(sfen);
                const Move mate = record.best_move;
                const bool legal = maxPlies == 1 && nodes > 0 && mate.is_ok() && child->pseudo_legal(mate, true)
                                && child->legal(mate) && child->gives_check(mate);
                partialValid &= legal;
                if (legal)
                {
                    child->do_move(mate);
                    partialValid &= generate_escape_moves(*child).moves.empty();
                }
            }
            observed.clear();
            tester.test("GPS oracle reports proven child when parent remains unresolved", partialValid);
            tester.test("GPS oracle reports only independently verified internal attack proofs",
                        valid && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        }
        PathTable shortAncestors(pos.side_to_move());
        const auto threeWithoutAncestors = find_three_ply_mate(pos, 100000, nullptr, {}, &shortAncestors);
        for (Move check : generate_check_moves(pos).moves)
        {
            pos.do_move(check);
            LoopToDominance loop;
            auto& prior = shortAncestors.allocate(pos.board_key(), pos.hand_of(BLACK), 1, loop);
            shortAncestors.add_twin(prior, PathEncoding(pos.side_to_move()));
            pos.undo_move(check);
        }
        const auto threeWithAncestors = find_three_ply_mate(pos, 100000, nullptr, {}, &shortAncestors);
        tester.test("GPS three-ply search avoids ancestor paths",
                    threeWithoutAncestors.status == threeProof.status && threeWithoutAncestors.nodes == threeProof.nodes
                    && threeWithAncestors.status == ShortMateStatus::NotFound
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        bool threeProofValid = threeProof.status == ShortMateStatus::Found;
        const Move proofCheck = threeProof.record.best_move;
        threeProofValid &= proofCheck.is_ok() && pos.pseudo_legal(proofCheck, true)
                        && pos.legal(proofCheck) && pos.gives_check(proofCheck);
        if (threeProofValid)
        {
            pos.do_move(proofCheck);
            const auto proofEscapes = MoveList<LEGAL_ALL>(pos);
            threeProofValid &= proofEscapes.size() != 0;
            if (proofEscapes.size())
            {
                const Move escape = *proofEscapes.begin();
                pos.do_move(escape);
                PathTable escapeAncestors(pos.side_to_move());
                LoopToDominance loop;
                auto& prior = escapeAncestors.allocate(pos.board_key(), pos.hand_of(BLACK), 2, loop);
                escapeAncestors.add_twin(prior, PathEncoding(pos.side_to_move()));
                pos.undo_move(escape);
                pos.undo_move(proofCheck);
                const auto checkedEscape = find_three_ply_mate(pos, 100000, nullptr, {}, &escapeAncestors);
                tester.test("GPS three-ply search rejects a repeating defense",
                            (checkedEscape.status == ShortMateStatus::NotFound
                             || (checkedEscape.status == ShortMateStatus::Found
                                 && checkedEscape.record.best_move != proofCheck))
                            && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
                pos.do_move(proofCheck);
            }
            for (Move escape : proofEscapes)
            {
                pos.do_move(escape);
                const auto reply = experimental.search(pos, 1000, 2);
                threeProofValid &= reply.status == ExperimentalStatus::Complete
                                && reply.record.proof_disproof.is_checkmate_success();
                pos.undo_move(escape);
            }
            pos.undo_move(proofCheck);
        }
        tester.test("GPS fixed-depth proof covers every legal defense",
                    threeProofValid && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        RecordTable oracleTree(WHITE);
        RecordTable incompleteOracleTree(WHITE);
        const auto oracleRootBoard = pos.board_key();
        oracleTree.store(oracleRootBoard, threeProof.record);
        incompleteOracleTree.store(oracleRootBoard, threeProof.record);
        bool oracleChildrenStored = threeProof.status == ShortMateStatus::Found;
        if (oracleChildrenStored)
        {
            const Move check = threeProof.record.best_move;
            pos.do_move(check);
            const auto escapes = MoveList<LEGAL_ALL>(pos);
            oracleChildrenStored &= escapes.size() > 0;
            for (Move escape : escapes)
            {
                pos.do_move(escape);
                const auto child = find_one_ply_mate(pos, 10000);
                oracleChildrenStored &= child.status == ShortMateStatus::Found;
                if (child.status == ShortMateStatus::Found)
                    oracleChildrenStored &= oracleTree.store(pos.board_key(), child.record);
                pos.undo_move(escape);
            }
            pos.undo_move(check);
        }
        // オラクル検証の経路記録は探索後も残るが、訪問中フラグは必ず解除される。
        PathTable oracleVisitPaths(WHITE);
        OracleVerifierConfig oracleVisitConfig;
        oracleVisitConfig.ancestor_paths = &oracleVisitPaths;
        oracleVisitConfig.visit_paths = &oracleVisitPaths;
        oracleVisitConfig.initial_distance = 7;
        OracleProofVerifier visitVerifier;
        const auto visitProof = visitVerifier.verify(pos, oracleTree, 1000, 3, nullptr, oracleVisitConfig);
        const auto* visitRoot = oracleVisitPaths.probe(pos.board_key(), pos.hand_of(BLACK));
        bool visitRecordsOK = visitRoot && !visitRoot->visiting && visitRoot->distance == 7;
        if (threeProof.record.best_move.is_ok())
        {
            pos.do_move(threeProof.record.best_move);
            const auto* visitChild = oracleVisitPaths.probe(pos.board_key(), pos.hand_of(BLACK));
            visitRecordsOK &= visitChild && !visitChild->visiting && visitChild->distance == 8;
            pos.undo_move(threeProof.record.best_move);
        }
        // 既存の子記録が短い距離を持つ場合、その次の距離も短い値から算出する。
        PathTable shorterVisitPaths(WHITE);
        auto shorterVisitConfig = oracleVisitConfig;
        shorterVisitConfig.ancestor_paths = &shorterVisitPaths;
        shorterVisitConfig.visit_paths = &shorterVisitPaths;
        bool shorterVisitReady = threeProof.record.best_move.is_ok();
        Move shorterEscape = Move::none();
        if (shorterVisitReady)
        {
            pos.do_move(threeProof.record.best_move);
            LoopToDominance loop;
            shorterVisitPaths.allocate(pos.board_key(), pos.hand_of(BLACK), 2, loop);
            const auto escapes = generate_escape_moves(pos);
            shorterVisitReady = !escapes.moves.empty();
            if (shorterVisitReady) shorterEscape = escapes.moves.front();
            pos.undo_move(threeProof.record.best_move);
        }
        const auto shorterVisit = visitVerifier.verify(pos, oracleTree, 1000, 3, nullptr, shorterVisitConfig);
        if (shorterVisitReady)
        {
            pos.do_move(threeProof.record.best_move);
            pos.do_move(shorterEscape);
            const auto* grandchild = shorterVisitPaths.probe(pos.board_key(), pos.hand_of(BLACK));
            shorterVisitReady = grandchild && !grandchild->visiting && grandchild->distance == 3;
            pos.undo_move(shorterEscape);
            pos.undo_move(threeProof.record.best_move);
        }
        tester.test("GPS oracle path distance follows the existing parent record",
                    shorterVisitReady && shorterVisit.status == OracleVerifyStatus::Proven
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        PathTable limitedVisitPaths(WHITE);
        auto limitedVisitConfig = oracleVisitConfig;
        limitedVisitConfig.ancestor_paths = &limitedVisitPaths;
        limitedVisitConfig.visit_paths = &limitedVisitPaths;
        limitedVisitConfig.max_path_records = 1;
        const auto limitedVisit = visitVerifier.verify(pos, oracleTree, 1000, 3, nullptr, limitedVisitConfig);
        const auto* limitedRoot = limitedVisitPaths.probe(pos.board_key(), pos.hand_of(BLACK));
        PathTable stoppedVisitPaths(WHITE);
        auto stoppedVisitConfig = oracleVisitConfig;
        stoppedVisitConfig.ancestor_paths = &stoppedVisitPaths;
        stoppedVisitConfig.visit_paths = &stoppedVisitPaths;
        std::atomic<bool> visitStop{true};
        const auto stoppedVisit = visitVerifier.verify(pos, oracleTree, 1000, 3, &visitStop, stoppedVisitConfig);
        auto mismatchedVisitConfig = oracleVisitConfig;
        mismatchedVisitConfig.ancestor_paths = &stoppedVisitPaths;
        const auto mismatchedVisit = visitVerifier.verify(pos, oracleTree, 1000, 3, nullptr, mismatchedVisitConfig);
        LoopToDominance activeLoop;
        auto& activeRoot = stoppedVisitPaths.allocate(pos.board_key(), pos.hand_of(BLACK), 2, activeLoop);
        activeRoot.visiting = true;
        const auto repeatedVisit = visitVerifier.verify(pos, oracleTree, 1000, 3, nullptr, stoppedVisitConfig);
        const bool ancestorPreserved = activeRoot.visiting;
        activeRoot.visiting = false;
        tester.test("GPS oracle shared path records release visits and honor bounds",
                    oracleChildrenStored && visitProof.status == OracleVerifyStatus::Proven && visitRecordsOK
                    && limitedVisit.status == OracleVerifyStatus::Incomplete && limitedRoot && !limitedRoot->visiting
                    && limitedVisitPaths.size() == 1 && stoppedVisit.status == OracleVerifyStatus::Stopped
                    && mismatchedVisit.status == OracleVerifyStatus::Unsupported
                    && repeatedVisit.status == OracleVerifyStatus::Incomplete && ancestorPreserved
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        // 手数のない受方局面の証明は、指定手数内の詰みとして再利用できない。
        RecordTable cachedDefenseTree(WHITE);
        bool cachedDefenseReady = oracleChildrenStored && cachedDefenseTree.store(oracleRootBoard, threeProof.record);
        PathTable cachedDefenseAncestors(WHITE);
        if (cachedDefenseReady)
        {
            pos.do_move(threeProof.record.best_move);
            Record defenseProof(pos.hand_of(BLACK), pos.hand_of(WHITE));
            const auto escapes = generate_escape_moves(pos);
            for (std::size_t i = 0; i < escapes.moves.size(); ++i)
            {
                pos.do_move(escapes.moves[i]);
                const auto child = find_one_ply_mate(pos, 10000);
                pos.undo_move(escapes.moves[i]);
                cachedDefenseReady &= child.status == ShortMateStatus::Found
                                   && add_checkmate_child_in_defense(defenseProof, child.record, i);
            }
            if (cachedDefenseReady)
            {
                defenseProof.proof_disproof = ProofDisproof::checkmate();
                set_checkmate_defense(defenseProof, WHITE, unblockable_check(pos));
                cachedDefenseReady &= cachedDefenseTree.store(pos.board_key(), defenseProof);
            }
            LoopToDominance loop;
            cachedDefenseAncestors.allocate(pos.board_key(), pos.hand_of(BLACK), 1, loop).visiting = true;
            pos.undo_move(threeProof.record.best_move);
        }
        OracleProofVerifier cachedDefenseVerifier;
        OracleVerifierConfig reuseDefenseConfig;
        reuseDefenseConfig.reuse_defense_proof = true;
        const auto reusedDefense = cachedDefenseVerifier.verify(pos, cachedDefenseTree, 1000, 3, nullptr,
                                                                 reuseDefenseConfig);
        const auto shallowCachedDefense = cachedDefenseVerifier.verify(pos, cachedDefenseTree, 1000, 1, nullptr,
                                                                        reuseDefenseConfig);
        const auto boundedDefense = cachedDefenseVerifier.verify(pos, oracleTree, 1000, 3, nullptr,
                                                                  reuseDefenseConfig);
        const auto shallowBoundedDefense = cachedDefenseVerifier.verify(pos, oracleTree, 1000, 1, nullptr,
                                                                         reuseDefenseConfig);
        RecordTable falseTerminalTree(WHITE);
        bool falseTerminalReady = falseTerminalTree.store(oracleRootBoard, threeProof.record);
        if (falseTerminalReady)
        {
            pos.do_move(threeProof.record.best_move);
            Record falseTerminal(pos.hand_of(BLACK), pos.hand_of(WHITE));
            falseTerminal.proof_disproof = ProofDisproof::no_escape();
            falseTerminal.set_proof_pieces(HAND_ZERO);
            falseTerminalReady = !generate_escape_moves(pos).moves.empty()
                              && falseTerminalTree.store(pos.board_key(), falseTerminal);
            pos.undo_move(threeProof.record.best_move);
        }
        const auto falseTerminalReuse = cachedDefenseVerifier.verify(pos, falseTerminalTree, 1000, 1, nullptr,
                                                                       reuseDefenseConfig);
        auto repeatDefenseConfig = reuseDefenseConfig;
        repeatDefenseConfig.ancestor_paths = &cachedDefenseAncestors;
        const auto repeatingDefense = cachedDefenseVerifier.verify(pos, cachedDefenseTree, 1000, 3, nullptr,
                                                                    repeatDefenseConfig);
        tester.test("GPS oracle does not reuse unbounded defense proof as depth-limited mate",
                    cachedDefenseReady && oneBeforeThree.status == ShortMateStatus::NotFound
                    && reusedDefense.status != OracleVerifyStatus::Proven
                    && shallowCachedDefense.status != OracleVerifyStatus::Proven
                    && boundedDefense.status == OracleVerifyStatus::Proven && boundedDefense.line_complete
                    && shallowBoundedDefense.status != OracleVerifyStatus::Proven
                    && falseTerminalReady && falseTerminalReuse.status != OracleVerifyStatus::Proven
                    && repeatingDefense.status == OracleVerifyStatus::Incomplete
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
#if defined(GPS_DFPN_TRACE_COMPARE)
        {
            auto source = std::make_unique<Position>();
            auto target = std::make_unique<Position>();
            source->set("1p2k2nn/R4sg1p/4s4/5Ll1L/4L1p1R/6g2/4+p2N1/9/9 b Bb2g2sn14p 9");
            target->set("1p2k2nn/R4sg1p/4g4/5Ll1L/4L1p1R/6g2/4+p2N1/9/9 b Bbg3sn14p 9");
            SyntheticOracleBoard shadow;
            shadow.reset(*source);
            const Move check = USIEngine::to_move(*target, "5e5c");
            const Piece captured = target->piece_on(check.to_sq());
            bool valid = check.is_ok() && shadow.representable();
            shadow.apply(check, captured, 1);
            valid &= !shadow.representable();
            target->do_move(check);
            const Move escape = USIEngine::to_move(*target, "4b5c");
            const Piece recaptured = target->piece_on(escape.to_sq());
            valid &= escape.is_ok();
            shadow.apply(escape, recaptured, 1);
            valid &= !shadow.representable();
            shadow.apply(escape, recaptured, -1);
            valid &= !shadow.representable();
            shadow.apply(check, captured, -1);
            valid &= shadow.representable();
            tester.test("GPS synthetic oracle detects and reverses phantom captures", valid);
        }
        // 本家比較専用の設定は手数を検証しないため、一般の設定との差を明示する。
        auto diagnosticReuseConfig = reuseDefenseConfig;
        diagnosticReuseConfig.osl_reuse_unbounded_defense = true;
        const auto diagnosticShallow = cachedDefenseVerifier.verify(pos, cachedDefenseTree, 1000, 1, nullptr,
                                                                      diagnosticReuseConfig);
        tester.test("GPS unbounded oracle reuse is limited to trace comparison",
                    shallowCachedDefense.status != OracleVerifyStatus::Proven
                    && diagnosticShallow.status == OracleVerifyStatus::Proven && !diagnosticShallow.line_complete
                    && diagnosticShallow.nodes == 1
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        auto diagnosticNativePathConfig = diagnosticReuseConfig;
        diagnosticNativePathConfig.ancestor_paths = &cachedDefenseAncestors;
        diagnosticNativePathConfig.visit_paths = &cachedDefenseAncestors;
        diagnosticNativePathConfig.osl_native_path_visits = true;
        const auto diagnosticNativePath = cachedDefenseVerifier.verify(pos, cachedDefenseTree, 1000, 1, nullptr,
                                                                        diagnosticNativePathConfig);
        tester.test("GPS native comparison prioritizes a final child over a path visit",
                    repeatingDefense.status == OracleVerifyStatus::Incomplete
                    && diagnosticNativePath.status == OracleVerifyStatus::Proven
                    && diagnosticNativePath.nodes == 1 && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        // 本家は候補手の先が不詰と確定している場合も、受方を再検証しない。
        RecordTable failedDefenseTree(WHITE);
        bool failedDefenseReady = failedDefenseTree.store(oracleRootBoard, threeProof.record);
        pos.do_move(threeProof.record.best_move);
        Record failedDefense(pos.hand_of(BLACK), pos.hand_of(WHITE));
        failedDefense.proof_disproof = ProofDisproof::no_checkmate();
        failedDefense.set_disproof_pieces(HAND_ZERO);
        failedDefenseReady &= failedDefenseTree.store(pos.board_key(), failedDefense);
        pos.undo_move(threeProof.record.best_move);
        const auto diagnosticFailure = cachedDefenseVerifier.verify(pos, failedDefenseTree, 1000, 3, nullptr,
                                                                      diagnosticReuseConfig);
        tester.test("GPS oracle skips a cached final disproof in comparison mode",
                    failedDefenseReady && diagnosticFailure.status == OracleVerifyStatus::Incomplete
                    && diagnosticFailure.nodes == 1 && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        PathTable failedDefensePaths(WHITE);
        pos.do_move(threeProof.record.best_move);
        LoopToDominance failedDefenseLoop;
        auto& failedDefensePath = failedDefensePaths.allocate(pos.board_key(), pos.hand_of(BLACK), 1,
                                                               failedDefenseLoop);
        failedDefensePath.visiting = true;
        pos.undo_move(threeProof.record.best_move);
        auto repeatedFailureConfig = diagnosticReuseConfig;
        repeatedFailureConfig.ancestor_paths = &failedDefensePaths;
        const auto repeatedFailure = cachedDefenseVerifier.verify(pos, failedDefenseTree, 1000, 3, nullptr,
                                                                   repeatedFailureConfig);
        tester.test("GPS oracle skips final disproof despite an ancestor path record",
                    failedDefenseReady && repeatedFailure.status == OracleVerifyStatus::Incomplete
                    && repeatedFailure.nodes == 1 && failedDefensePath.visiting
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        // 応手先の記録にも詰み手数はない。比較以外では浅い制限で流用しない。
        OracleVerifierConfig diagnosticAttackConfig;
        const auto boundedAttack = cachedDefenseVerifier.verify(pos, oracleTree, 1000, 2, nullptr,
                                                                 diagnosticAttackConfig);
        diagnosticAttackConfig.osl_reuse_unbounded_attack = true;
        const auto diagnosticAttack = cachedDefenseVerifier.verify(pos, oracleTree, 1000, 2, nullptr,
                                                                    diagnosticAttackConfig);
        // 子の先読み後に詰みが保存された場合を含め、攻方局面の入場時にも再照会する。
        auto diagnosticEntryConfig = diagnosticAttackConfig;
        diagnosticEntryConfig.osl_reuse_unbounded_attack_entry = true;
        const auto entryReusedAttack = cachedDefenseVerifier.verify(pos, oracleTree, 1000, 2, nullptr,
                                                                     diagnosticEntryConfig);
        tester.test("GPS oracle attack entry rechecks newly proven position",
                    entryReusedAttack.status == OracleVerifyStatus::Proven
                    && !entryReusedAttack.line_complete && entryReusedAttack.nodes == 1
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        {
            // 訪問中ではない循環記録だけがある場合、本家の訪問処理は一律には打ち切らない。
            PathTable twinPaths(WHITE);
            LoopToDominance loop;
            auto& rootPath = twinPaths.allocate(pos.board_key(), pos.hand_of(BLACK), 0, loop);
            const bool added = twinPaths.add_twin(rootPath, PathEncoding(pos.side_to_move()));
            OracleVerifierConfig pathConfig;
            pathConfig.ancestor_paths = &twinPaths;
            pathConfig.visit_paths = &twinPaths;
            pathConfig.osl_reuse_unbounded_attack_entry = true;
            const auto guarded = cachedDefenseVerifier.verify(pos, oracleTree, 1000, 2, nullptr, pathConfig);
            pathConfig.osl_native_path_visits = true;
            const auto compared = cachedDefenseVerifier.verify(pos, oracleTree, 1000, 2, nullptr, pathConfig);
            tester.test("GPS oracle comparison uses native path visit rather than blanket twin rejection",
                        added && guarded.status == OracleVerifyStatus::Incomplete
                        && compared.status == OracleVerifyStatus::Proven && !rootPath.visiting
                        && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        }
        PathTable attackAncestors(WHITE);
        bool attackRepeatReady = oracleChildrenStored;
        if (attackRepeatReady)
        {
            pos.do_move(threeProof.record.best_move);
            const auto escapes = generate_escape_moves(pos);
            attackRepeatReady = !escapes.moves.empty();
            if (attackRepeatReady)
            {
                pos.do_move(escapes.moves.front());
                LoopToDominance loop;
                attackAncestors.allocate(pos.board_key(), pos.hand_of(BLACK), 0, loop).visiting = true;
                pos.undo_move(escapes.moves.front());
            }
            pos.undo_move(threeProof.record.best_move);
        }
        diagnosticAttackConfig.ancestor_paths = &attackAncestors;
        const auto repeatingAttack = cachedDefenseVerifier.verify(pos, oracleTree, 1000, 2, nullptr,
                                                                   diagnosticAttackConfig);
        tester.test("GPS unbounded attack proof reuse is limited to trace comparison",
                    oracleChildrenStored && boundedAttack.status != OracleVerifyStatus::Proven
                    && diagnosticAttack.status == OracleVerifyStatus::Proven && !diagnosticAttack.line_complete
                    && attackRepeatReady && repeatingAttack.status != OracleVerifyStatus::Proven
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        {
            // 未確定の攻方オラクルでも、以前の直前手が異なる大きな記録を追跡する。
            struct AttackDagRecords {
                RecordTable& table;
                HASH_KEY root;
                Record prior;
                Record probe(const HASH_KEY& board, Hand black, Hand white) const {
                    return board == root ? prior : table.probe(board, black, white);
                }
                Record probe(const Position& p) const { return probe(p.board_key(), p.hand_of(BLACK), p.hand_of(WHITE)); }
                Record find_proof_oracle(const HASH_KEY& board, Hand black, Hand white, Move move) const {
                    return table.find_proof_oracle(board, black, white, move);
                }
            };
            Record prior(pos.hand_of(BLACK), pos.hand_of(WHITE));
            prior.proof_disproof = ProofDisproof(128, 1);
            prior.set_last_move(threeProof.record.best_move, NO_PIECE);
            AttackDagRecords records{incompleteOracleTree, oracleRootBoard, prior};
            int notifications = 0;
            OracleVerifierConfig config;
            config.osl_dag_context = &notifications;
            config.osl_dag_unresolved = [](void* opaque, const Position&, const Record&,
                                            const std::vector<OracleDagVisit>& visits) {
                if (visits.size() == 1) ++*static_cast<int*>(opaque);
            };
            BasicOracleProofVerifier<AttackDagRecords> verifier;
            const auto unresolved = verifier.verify(pos, records, 10000, 3, nullptr, config);
            tester.test("GPS unresolved attack oracle notifies DAG tracing",
                        unresolved.status == OracleVerifyStatus::Incomplete && notifications == 1
                        && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        }
        RecordTable solvedMaskTree(WHITE);
        bool solvedMaskReady = oracleChildrenStored && solvedMaskTree.store(oracleRootBoard, threeProof.record);
        if (solvedMaskReady)
        {
            pos.do_move(threeProof.record.best_move);
            Record partial(pos.hand_of(BLACK), pos.hand_of(WHITE));
            const auto escapes = generate_escape_moves(pos);
            solvedMaskReady = !escapes.moves.empty();
            for (std::size_t i = 0; i < escapes.moves.size(); ++i)
            {
                pos.do_move(escapes.moves[i]);
                const auto proof = find_one_ply_mate(pos, 10000);
                pos.undo_move(escapes.moves[i]);
                solvedMaskReady &= proof.status == ShortMateStatus::Found
                                && add_checkmate_child_in_defense(partial, proof.record, i);
            }
            partial.node_count = 1;
            partial.proof_disproof = ProofDisproof::unknown();
            solvedMaskReady &= solvedMaskTree.store(pos.board_key(), partial);
            pos.undo_move(threeProof.record.best_move);
        }
        OracleVerifierConfig solvedMaskConfig;
        const auto boundedMask = cachedDefenseVerifier.verify(pos, solvedMaskTree, 1000, 2, nullptr, solvedMaskConfig);
        solvedMaskConfig.osl_reuse_solved = true;
        const auto diagnosticMask = cachedDefenseVerifier.verify(pos, solvedMaskTree, 1000, 2, nullptr, solvedMaskConfig);
        tester.test("GPS solved defense mask reuse is limited to trace comparison",
                    solvedMaskReady && boundedMask.status != OracleVerifyStatus::Proven
                    && diagnosticMask.status == OracleVerifyStatus::Proven && !diagnosticMask.line_complete
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        OracleVerifierConfig proofBudgetConfig;
        proofBudgetConfig.osl_continue_after_unresolved = true;
        const auto unlimitedBudget = cachedDefenseVerifier.verify(pos, incompleteOracleTree, 1000, 3, nullptr,
                                                                    proofBudgetConfig);
        proofBudgetConfig.osl_proof_budget = true;
        proofBudgetConfig.osl_proof_limit = 0;
        const auto zeroBudget = cachedDefenseVerifier.verify(pos, incompleteOracleTree, 1000, 3, nullptr,
                                                               proofBudgetConfig);
        std::atomic<bool> budgetStop{true};
        const auto stoppedBudget = cachedDefenseVerifier.verify(pos, incompleteOracleTree, 1000, 3, &budgetStop,
                                                                  proofBudgetConfig);
        tester.test("GPS oracle proof limit keeps unresolved proofs incomplete",
                    unlimitedBudget.status == OracleVerifyStatus::Incomplete
                    && zeroBudget.status == OracleVerifyStatus::Incomplete
                    && zeroBudget.nodes < unlimitedBudget.nodes && stoppedBudget.status == OracleVerifyStatus::Stopped
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
#endif
        {
            auto onePlyPosition = std::make_unique<Position>();
            onePlyPosition->set("3lkl3/3ppp3/3G5/9/4R4/9/9/9/4K4 b - 1");
            const auto before = onePlyPosition->sfen();
            const Move check = USIEngine::to_move(*onePlyPosition, "5e5b");
            RecordTable terminalTable(BLACK);
            Record parent(onePlyPosition->hand_of(BLACK), onePlyPosition->hand_of(WHITE));
            bool ready = check.is_ok() && onePlyPosition->legal(check) && onePlyPosition->gives_check(check);
            if (ready)
            {
                const Piece captured = onePlyPosition->piece_on(check.to_sq());
                onePlyPosition->do_move(check);
                Record leaf(onePlyPosition->hand_of(BLACK), onePlyPosition->hand_of(WHITE));
                ready = set_defense_leaf(*onePlyPosition, generate_escape_moves(*onePlyPosition), leaf)
                     && terminalTable.store(onePlyPosition->board_key(), leaf);
                onePlyPosition->undo_move(check);
                if (ready)
                {
                    set_checkmate_attack(parent, BLACK, leaf, check, captured);
                    ready = terminalTable.store(onePlyPosition->board_key(), parent);
                }
            }
            const auto terminalReuse = cachedDefenseVerifier.verify(*onePlyPosition, terminalTable, 1000, 1,
                                                                      nullptr, reuseDefenseConfig);
            tester.test("GPS oracle confirms cached terminal defense within one ply",
                        ready && terminalReuse.status == OracleVerifyStatus::Proven && terminalReuse.line_complete
                        && terminalReuse.line.size() == 1 && terminalReuse.line.front() == check
                        && onePlyPosition->sfen() == before);
            RecordTable searchedTable(BLACK);
            Record searched(onePlyPosition->hand_of(BLACK), onePlyPosition->hand_of(WHITE));
            searched.node_count = 1;
            OracleVerifierConfig a3Config;
            a3Config.osl_attack_three_ply_precheck = true;
            const bool searchedStored = searchedTable.store(onePlyPosition->board_key(), searched);
            const auto withoutFallback = cachedDefenseVerifier.verify(*onePlyPosition, searchedTable, 1000, 3,
                                                                       nullptr, a3Config);
            a3Config.one_ply_fallback = true;
            const auto withFallback = cachedDefenseVerifier.verify(*onePlyPosition, searchedTable, 1000, 3,
                                                                    nullptr, a3Config);
            tester.test("GPS A3 precheck can omit fallback for an explored position",
                        searchedStored && withoutFallback.status == OracleVerifyStatus::Incomplete
                        && withFallback.status == OracleVerifyStatus::Proven && onePlyPosition->sfen() == before);
        }
        Record missingRootMove = threeProof.record;
        missingRootMove.best_move = Move::none();
        ProofTreeTraversal oracleTreeTraversal;
        const auto reconstructedOracle = oracleTreeTraversal.run(pos, oracleTree, missingRootMove, 3, 1000,
                                                                 nullptr, {false, false, true});
        const auto oracleTreeNodes = oracleTreeTraversal.nodes_searched();
        const auto oracleTreeMoves = oracleTreeTraversal.oracle_moves();
        const auto shallowOracle = oracleTreeTraversal.run(pos, oracleTree, missingRootMove, 1, 1000,
                                                            nullptr, {false, false, true});
        const auto limitedOracle = oracleTreeTraversal.run(pos, oracleTree, missingRootMove, 3, 1,
                                                            nullptr, {false, false, true});
        std::atomic<bool> stopOracleTree{true};
        const auto stoppedOracle = oracleTreeTraversal.run(pos, oracleTree, missingRootMove, 3, 1000,
                                                            &stopOracleTree, {false, false, true});
        const auto noOracle = oracleTreeTraversal.run(pos, oracleTree, missingRootMove, 3, oracleTreeNodes,
                                                      nullptr, {false, false, false});
        tester.test("GPS proof tree rechecks same-board oracle when root move is missing",
                    oracleChildrenStored && reconstructedOracle.status == ProofLineStatus::Complete
                    && reconstructedOracle.moves.size() == 3 && reconstructedOracle.moves.front() == threeProof.record.best_move
                    && oracleTreeMoves > 0 && shallowOracle.status == ProofLineStatus::PlyLimit
                    && limitedOracle.status == ProofLineStatus::NodeLimit && stoppedOracle.status == ProofLineStatus::Stopped
                    && noOracle.status == ProofLineStatus::NodeLimit
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        const auto ordinaryTree = oracleTreeTraversal.run(pos, oracleTree, threeProof.record, 3, 1000);
        const auto ordinaryNodes = oracleTreeTraversal.nodes_searched();
        const auto enabledTree = oracleTreeTraversal.run(pos, oracleTree, threeProof.record, 3, 1000,
                                                          nullptr, {false, false, true});
        const auto enabledAttempts = oracleTreeTraversal.oracle_attempts();
        const auto enabledNodes = oracleTreeTraversal.nodes_searched();
        RecordTable noCandidates(WHITE);
        const auto missingFallback = oracleTreeTraversal.run(pos, noCandidates, missingRootMove, 3, 1000,
                                                             nullptr, {false, false, true});
        const auto missingAttempts = oracleTreeTraversal.oracle_attempts();
        const auto missingMoves = oracleTreeTraversal.oracle_moves();
        const auto withoutFallback = oracleTreeTraversal.run(pos, noCandidates, missingRootMove, 3, 1000);
        tester.test("GPS proof tree oracle leaves valid and unavailable choices unchanged",
                    ordinaryTree.status == ProofLineStatus::Complete && enabledTree.status == ordinaryTree.status
                    && enabledTree.moves == ordinaryTree.moves && enabledNodes == ordinaryNodes && enabledAttempts == 0
                    && missingAttempts > 0 && missingMoves == 0 && missingFallback.status == withoutFallback.status
                    && missingFallback.moves == withoutFallback.moves
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        OracleProofVerifier threeOracleVerifier;
        const auto verifiedThreeOracle = threeOracleVerifier.verify(pos, oracleTree, 1000, 3);
        const auto missingThreeOracle = threeOracleVerifier.verify(pos, incompleteOracleTree, 1000, 3);
        const auto oracleFallback = threeOracleVerifier.verify(pos, incompleteOracleTree, 1000, 3, nullptr, {true});
        const auto oracleFallbackExact = threeOracleVerifier.verify(pos, incompleteOracleTree, oracleFallback.nodes,
                                                                    3, nullptr, {true});
        const auto oracleFallbackLimited = threeOracleVerifier.verify(pos, incompleteOracleTree,
                                                                      oracleFallback.nodes ? oracleFallback.nodes - 1 : 0,
                                                                      3, nullptr, {true});
        tester.test("GPS oracle verifier proves missing leaves with one-ply fallback",
                    oracleFallback.status == OracleVerifyStatus::Proven
                    && oracleFallback.record.proof_disproof.is_checkmate_success()
                    && oracleFallback.line.size() == 3
                    && oracleFallbackExact.status == OracleVerifyStatus::Proven
                    && oracleFallbackExact.nodes == oracleFallback.nodes
                    && oracleFallbackLimited.status == OracleVerifyStatus::NodeLimit
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        tester.test("GPS oracle verifier checks every defense of a three-ply proof",
                    oracleChildrenStored && verifiedThreeOracle.status == OracleVerifyStatus::Proven
                    && verifiedThreeOracle.line_complete
                    && verifiedThreeOracle.record.proof_disproof.is_checkmate_success()
                    && verifiedThreeOracle.record.pieces_type == RecordBase::PiecesType::Proof
                    && hand_is_equal_or_superior(pos.hand_of(WHITE), verifiedThreeOracle.record.proof_pieces())
                    && missingThreeOracle.status == OracleVerifyStatus::Incomplete
                    && !missingThreeOracle.record.proof_disproof.is_final()
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        bool oracleLineValid = verifiedThreeOracle.status == OracleVerifyStatus::Proven
                            && verifiedThreeOracle.line.size() == 3;
        const Color oracleAttack = pos.side_to_move();
        std::size_t oracleApplied = 0;
        for (Move move : verifiedThreeOracle.line)
        {
            if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                || (pos.side_to_move() == oracleAttack && !pos.gives_check(move)))
            {
                oracleLineValid = false;
                break;
            }
            pos.do_move(move);
            ++oracleApplied;
        }
        oracleLineValid &= pos.side_to_move() != oracleAttack && pos.checkers()
                        && MoveList<LEGAL_ALL>(pos).size() == 0;
        while (oracleApplied)
            pos.undo_move(verifiedThreeOracle.line[--oracleApplied]);
        tester.test("GPS oracle verifier returns a legal proof line",
                    oracleLineValid && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        auto threeOracleSource = std::make_unique<Position>();
        threeOracleSource->set(fallbackSfen);
        const auto threeSourceKey = threeOracleSource->key();
        pos_init("+B+R5n1/5gk2/p1pps1gp1/4ppnsK/6pP1/PPPSP3L/1R1P1PP2/6S2/L2G1G3 w B2N2LP2p 1");
        const auto guidedThreeSfen = pos.sfen();
        const auto guidedThreeKey = pos.key();
        const auto guidedThree = threeOracleVerifier.verify_guided(pos, *threeOracleSource, oracleTree, 1000, 3);
        const auto guidedFallback = threeOracleVerifier.verify_guided(pos, *threeOracleSource,
                                                                        incompleteOracleTree, 1000, 3,
                                                                        nullptr, {true});
        tester.test("GPS guided oracle verifies missing leaves independently",
                    guidedFallback.status == OracleVerifyStatus::Proven && guidedFallback.line.size() == 3
                    && pos.key() == guidedThreeKey && pos.sfen() == guidedThreeSfen
                    && threeOracleSource->key() == threeSourceKey && threeOracleSource->sfen() == fallbackSfen);
        bool guidedThreeValid = guidedThree.status == OracleVerifyStatus::Proven && guidedThree.line.size() == 3;
        const Color guidedAttack = pos.side_to_move();
        std::size_t guidedApplied = 0;
        for (Move move : guidedThree.line)
        {
            if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                || (pos.side_to_move() == guidedAttack && !pos.gives_check(move)))
            {
                guidedThreeValid = false;
                break;
            }
            pos.do_move(move);
            ++guidedApplied;
        }
        guidedThreeValid &= pos.side_to_move() != guidedAttack && pos.checkers()
                         && MoveList<LEGAL_ALL>(pos).size() == 0;
        while (guidedApplied)
            pos.undo_move(guidedThree.line[--guidedApplied]);
        tester.test("GPS guided oracle traces three-ply proof across different boards",
                    guidedThreeValid && guidedThree.record.pieces_type == RecordBase::PiecesType::Proof
                    && pos.key() == guidedThreeKey && pos.sfen() == guidedThreeSfen
                    && threeOracleSource->key() == threeSourceKey && threeOracleSource->sfen() == fallbackSfen);
        pos_init(fallbackSfen);
        RecordTable reusableThreeProof(WHITE);
        const auto threeProofBoard = pos.board_key();
        const bool threeStored = reusableThreeProof.store(threeProofBoard, threeProof.record);
        pos_init("+B+R5n1/5gk2/p1pps1gp1/4ppnsK/6pP1/1PPSP3L/PR1P1PP2/6S2/L2G1G3 w B2N2L3P 1");
        const auto transferredThree = reusableThreeProof.probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
        const auto transferredThreeSearch = find_three_ply_mate(pos, 100000);
        tester.test("GPS three-ply proof reuses mate without unnecessary hand pieces",
                    threeStored && pos.board_key() == threeProofBoard
                    && threeProof.record.proof_pieces() == HAND_ZERO
                    && transferredThree.proof_disproof.is_checkmate_success()
                    && transferredThreeSearch.status == ShortMateStatus::Found);
        pos_init("pk7/9/G8/2LKP4/9/9/9/9/9 b Bn 1");
        const auto bishopBoard = pos.board_key();
        const auto bishopThree = find_three_ply_mate(pos, 100000);
        RecordTable bishopProof(BLACK);
        const bool bishopStored = bishopProof.store(bishopBoard, bishopThree.record);
        pos_init("pk7/9/G8/2LKP4/9/9/9/9/9 b bn 1");
        const auto withoutBishop = bishopProof.probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
        const auto withoutBishopSearch = find_three_ply_mate(pos, 100000);
        tester.test("GPS three-ply proof requires the needed bishop",
                    bishopStored && pos.board_key() == bishopBoard
                    && bishopThree.status == ShortMateStatus::Found
                    && hand_exists(bishopThree.record.proof_pieces(), BISHOP)
                    && !withoutBishop.proof_disproof.is_checkmate_success()
                    && withoutBishopSearch.status == ShortMateStatus::NotFound);
        pos_init(fallbackSfen);
        const auto fallback = reconstruct_proof_line(pos, emptyProofTable, fallbackRoot.record, 50);
        const auto fallbackPly1 = reconstruct_proof_line(pos, emptyProofTable, fallbackRoot.record, 1);
        const auto fallbackPly2 = reconstruct_proof_line(pos, emptyProofTable, fallbackRoot.record, 2);
        const auto fallbackPly3 = reconstruct_proof_line(pos, emptyProofTable, fallbackRoot.record, 3);
        std::atomic<bool> fallbackStop{true};
        const auto fallbackStopped = reconstruct_proof_line(pos, emptyProofTable, fallbackRoot.record, 50,
                                                            &fallbackStop);
        tester.test("GPS recovered proof line respects ply limits and stop",
                    fallbackPly1.status == ProofLineStatus::PlyLimit && fallbackPly1.moves.size() == 1
                    && fallbackPly2.status == ProofLineStatus::PlyLimit && fallbackPly2.moves.size() == 2
                    && fallbackPly3.status == ProofLineStatus::Complete && fallbackPly3.moves.size() == 3
                    && fallbackStopped.status == ProofLineStatus::Stopped && fallbackStopped.moves.empty()
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        pos_init("4k4/9/3LGL3/9/9/9/9/9/4K4 b G 1");
        const auto quickTreeSfen = pos.sfen();
        const auto quickTreeKey = pos.key();
        Record quickTreeRoot(pos.hand_of(BLACK), pos.hand_of(WHITE));
        quickTreeRoot.proof_disproof = ProofDisproof::checkmate();
        RecordTable quickTreeRecords(BLACK);
        ProofTreeTraversal quickTree;
        const auto quickTreeLimited = quickTree.run(pos, quickTreeRecords, quickTreeRoot, 5, 1);
        const auto quickTreeLimitedNodes = quickTree.nodes_searched();
        const auto quickTreeComplete = quickTree.run(pos, quickTreeRecords, quickTreeRoot, 5, 5000);
        const auto quickTreeNodes = quickTree.nodes_searched();
        bool quickTreeCandidate = true;
#if defined(USE_MATE_1PLY)
        quickTreeCandidate = proof_line_mate_in_one(pos).is_ok();
#endif // defined(USE_MATE_1PLY)
        tester.test("GPS proof tree counts quick mate check against its node limit",
                    quickTreeLimited.status == ProofLineStatus::NodeLimit && quickTreeLimitedNodes == 1
                    && quickTreeComplete.status == ProofLineStatus::Complete && quickTreeComplete.moves.size() == 1
                    && quickTreeNodes >= 2 && quickTreeCandidate
                    && pos.key() == quickTreeKey && pos.sfen() == quickTreeSfen);
        // 記録の手がない場合、短手数優先の事前確認を繰り返さない。
        {
            pos_init("4k4/9/9/9/9/9/9/9/4K4 b - 1");
            const auto noShortSfen = pos.sfen();
            const auto noShortKey = pos.key();
            Record noShortRoot(pos.hand_of(BLACK), pos.hand_of(WHITE));
            noShortRoot.proof_disproof = ProofDisproof::checkmate(); // 欠損した記録の再現用。
            RecordTable noShortRecords(BLACK);
            ProofTreeTraversal noShortTree;
            const auto noShortDefault = noShortTree.run(pos, noShortRecords, noShortRoot, 5, 100);
            const auto noShortDefaultNodes = noShortTree.nodes_searched();
            const auto noShortPreferred = noShortTree.run(pos, noShortRecords, noShortRoot, 5, 100, nullptr, {true});
            const auto noShortPreferredNodes = noShortTree.nodes_searched();
            tester.test("GPS proof tree does not repeat a missing short-mate search",
                        noShortDefault.status == ProofLineStatus::MissingProof
                        && noShortPreferred.status == noShortDefault.status
                        && noShortPreferredNodes == noShortDefaultNodes
                        && pos.key() == noShortKey && pos.sfen() == noShortSfen);
        }
        pos_init(fallbackSfen);
        Record missingRoot = fallbackRoot.record;
        missingRoot.best_move = Move::none();
        ProofTreeTraversal shortTree;
        const auto threePly = shortTree.run(pos, emptyProofTable, missingRoot, 3, 5000);
        const auto threePlyLimited = shortTree.run(pos, emptyProofTable, missingRoot, 3, 1);
        const auto threePlyStopped = shortTree.run(pos, emptyProofTable, missingRoot, 3, 5000, &fallbackStop);
        tester.test("GPS proof tree recovers three-ply mate without recorded moves",
                    threePly.status == ProofLineStatus::Complete && threePly.moves.size() == 3
                    && threePlyLimited.status == ProofLineStatus::NodeLimit
                    && threePlyStopped.status == ProofLineStatus::Stopped
                    && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        bool threePlyValid = threePly.status == ProofLineStatus::Complete;
        const Color shortAttacker = pos.side_to_move();
        std::size_t threePlyApplied = 0;
        for (Move move : threePly.moves)
        {
            if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                || (pos.side_to_move() == shortAttacker && !pos.gives_check(move)))
            {
                threePlyValid = false;
                break;
            }
            pos.do_move(move);
            ++threePlyApplied;
        }
        threePlyValid &= pos.side_to_move() != shortAttacker && pos.checkers()
                      && MoveList<LEGAL_ALL>(pos).size() == 0;
        while (threePlyApplied)
            pos.undo_move(threePly.moves[--threePlyApplied]);
        tester.test("GPS recovered three-ply proof line is legal",
                    threePlyValid && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        bool allEscapesMated = threePlyValid && threePly.moves.size() == 3;
        if (allEscapesMated)
        {
            const Move check = threePly.moves[0];
            pos.do_move(check);
            for (Move escape : MoveList<LEGAL_ALL>(pos))
            {
                pos.do_move(escape);
                const auto reply = experimental.search(pos, 1000, 2);
                allEscapesMated &= reply.status == ExperimentalStatus::Complete
                                && reply.record.proof_disproof.is_checkmate_success();
                pos.undo_move(escape);
            }
            pos.undo_move(check);
        }
        tester.test("GPS three-ply fallback proves every legal defense",
                    allEscapesMated && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);

        const Color fallbackAttacker = pos.side_to_move();
        bool fallbackValid = fallbackRoot.status == ExperimentalStatus::Complete
                          && fallbackRoot.record.proof_disproof.is_checkmate_success()
                          && fallback.status == ProofLineStatus::Complete && fallback.moves.size() == 3;
        std::size_t fallbackApplied = 0;
        for (Move move : fallback.moves)
        {
            if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                || (pos.side_to_move() == fallbackAttacker && !pos.gives_check(move)))
            {
                fallbackValid = false;
                break;
            }
            pos.do_move(move);
            ++fallbackApplied;
        }
        fallbackValid &= pos.side_to_move() != fallbackAttacker && pos.checkers()
                      && MoveList<LEGAL_ALL>(pos).size() == 0;
        while (fallbackApplied)
            pos.undo_move(fallback.moves[--fallbackApplied]);
        tester.test("GPS proof line recovers one-move mate without child records",
                    fallbackValid && pos.key() == fallbackKey && pos.sfen() == fallbackSfen);
        pos_init("pk7/9/G8/2LKP4/9/9/9/9/9 b Bn 1");
        const auto exhaustiveSfen = pos.sfen();
        const auto exhaustiveKey = pos.key();
        const auto rootThreeProof = find_three_ply_mate(pos, 5000);
        const auto integratedThree = experimental.search(pos, 5000, 3, 0, nullptr, {}, {}, {}, {false, true});
        const auto exactThree = experimental.search(pos, rootThreeProof.nodes + 1, 3, 0, nullptr, {}, {}, {}, {false, true});
        const auto limitedThree = experimental.search(pos, rootThreeProof.nodes, 3, 0, nullptr, {}, {}, {}, {false, true});
        const auto shallowThree = experimental.search(pos, 5000, 2, 0, nullptr, {}, {}, {}, {false, true});
        const auto integratedThreeTree = experimental.search(pos, 5000, 3, 10000, nullptr, {}, {}, {}, {false, true});
        const auto limitedThreeTree = experimental.search(pos, 5000, 3, 1, nullptr, {}, {}, {}, {false, true});
        bool integratedThreeValid = integratedThree.status == ExperimentalStatus::Complete
                                 && integratedThree.record.proof_disproof.is_checkmate_success()
                                 && integratedThree.short_search_nodes == rootThreeProof.nodes
                                 && integratedThree.line.status == ProofLineStatus::Complete
                                 && integratedThree.line.moves.size() == 3;
        const Color integratedAttack = pos.side_to_move();
        std::size_t integratedApplied = 0;
        for (Move move : integratedThree.line.moves)
        {
            if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)
                || (pos.side_to_move() == integratedAttack && !pos.gives_check(move)))
            {
                integratedThreeValid = false;
                break;
            }
            pos.do_move(move);
            ++integratedApplied;
        }
        integratedThreeValid &= pos.side_to_move() != integratedAttack && pos.checkers()
                             && MoveList<LEGAL_ALL>(pos).size() == 0;
        while (integratedApplied)
            pos.undo_move(integratedThree.line.moves[--integratedApplied]);
        tester.test("GPS root three-ply search integrates proof, line and limits",
                    rootThreeProof.status == ShortMateStatus::Found && integratedThreeValid
                    && exactThree.status == ExperimentalStatus::Complete
                    && exactThree.nodes == rootThreeProof.nodes + 1
                    && limitedThree.status == ExperimentalStatus::NodeLimit
                    && integratedThreeTree.status == ExperimentalStatus::Complete
                    && integratedThreeTree.line.status == ProofLineStatus::Complete
                    && integratedThreeTree.line.moves.size() == 3
                    && limitedThreeTree.status == ExperimentalStatus::Complete
                    && limitedThreeTree.line.status == ProofLineStatus::NodeLimit
                    && shallowThree.status != ExperimentalStatus::Complete
                    && pos.key() == exhaustiveKey && pos.sfen() == exhaustiveSfen);
        const auto exhaustiveRoot = experimental.search(pos, 5000, 50);
        Record noRecordedMove = exhaustiveRoot.record;
        noRecordedMove.best_move = Move::none();
        RecordTable exhaustiveEmpty(pos.side_to_move());
        ProofTreeTraversal exhaustiveTree;
        const auto exhaustiveLine = exhaustiveTree.run(pos, exhaustiveEmpty, noRecordedMove, 3, 5000);
        tester.test("GPS three-ply proof recovery enumerates final checking moves",
                    exhaustiveRoot.status == ExperimentalStatus::Complete
                    && exhaustiveRoot.record.proof_disproof.is_checkmate_success()
                    && exhaustiveLine.status == ProofLineStatus::Complete && exhaustiveLine.moves.size() == 3
                    && pos.key() == exhaustiveKey && pos.sfen() == exhaustiveSfen);
        pos_init("9/9/9/9/9/4K4/6p2/4k1G1R/R8 b - 1");
        const auto shortestSfen = pos.sfen();
        const auto shortestKey = pos.key();
        const auto shortestRoot = experimental.search(pos, 5000, 50);
        Record shortestMissingMove = shortestRoot.record;
        shortestMissingMove.best_move = Move::none();
        RecordTable shortestEmpty(pos.side_to_move());
        const auto shortestLine = exhaustiveTree.run(pos, shortestEmpty, shortestMissingMove, 3, 5000);
        tester.test("GPS proof recovery prefers exhaustive one-ply mate",
                    shortestRoot.status == ExperimentalStatus::Complete
                    && shortestRoot.record.proof_disproof.is_checkmate_success()
                    && shortestLine.status == ProofLineStatus::Complete && shortestLine.moves.size() == 1
                    && pos.key() == shortestKey && pos.sfen() == shortestSfen);
        pos_init("lr5nl/3k2g2/4ps1p1/p1pg1pp1p/3s3P1/P1P2PP1P/1PN1P1N2/1KG2G3/L2Rs3L b BNPbs2p 75");
        const auto recoveredSfen = pos.sfen();
        const auto recoveredKey = pos.key();
        const auto recovered = experimental.search(pos, 5000, 50, 0, nullptr,
                                                    {8, 100000}, {8, 100000, 10}, {128, 128});
        tester.test("GPS solver continues after table limit triggers collection",
                    recovered.status == ExperimentalStatus::Complete
                    && recovered.record.proof_disproof.is_checkmate_fail()
                    && recovered.path_records_collected > 0 && recovered.records_collected > 0
                    && pos.key() == recoveredKey && pos.sfen() == recoveredSfen);
        pos_init("4k4/9/5R3/9/9/9/9/9/4K4 b - 1");
        const auto fullSfen = pos.sfen();
        const auto fullKey = pos.key();
        const auto full = experimental.search(pos, 5000, 50, 0, nullptr,
                                               {8, 100000}, {8, 100000, 10}, {128, 128});
        tester.test("GPS solver stops if collection cannot free sufficient space",
                    full.status == ExperimentalStatus::TableLimit
                    && full.path_records_collected > 0 && full.records_collected > 0
                    && pos.key() == fullKey && pos.sfen() == fullSfen);
        pos_init("4rk3/9/9/9/9/9/4R4/9/4K4 b - 1");
        const auto collectionNoMateSfen = pos.sfen();
        const auto collectionNoMateKey = pos.key();
        const auto collectionNoMate = experimental.search(pos, 100000, 50, 0, nullptr,
                                                           {32, 64}, {32, 64, 10});
        tester.test("GPS combined collection resolves deeper no-mate",
                    collectionNoMate.status == ExperimentalStatus::Complete
                    && collectionNoMate.record.proof_disproof.is_checkmate_fail()
                    && collectionNoMate.path_records_collected > 0 && collectionNoMate.records_collected > 0
                    && pos.key() == collectionNoMateKey && pos.sfen() == collectionNoMateSfen);
        pos_init("ln6l/6k2/1P1p3pn/p4sp1p/4p3n/3P2PR1/P+pNS1ps1P/3B5/L2GK3L b R3G4Pbsp 97");
        const auto deeperSfen = pos.sfen();
        const auto deeperKey = pos.key();
        const auto deeperMate = experimental.search(pos, 100000, 50);
        tester.test("GPS experimental solver resolves deeper mate with larger limit",
                    deeperMate.status == ExperimentalStatus::Complete
                    && deeperMate.record.proof_disproof.is_checkmate_success()
                    && pos.key() == deeperKey && pos.sfen() == deeperSfen);
        // 短手数探索によって探索量が増える局面でも、上限到達は未確定とする。
        struct QuickLimitCase { const char* sfen; EngineResultStatus result; };
        const QuickLimitCase quickLimitCases[] = {
            {"l2+R4l/2S2sk2/n1p1p1gp1/p1s5b/1p1P1NP1p/2P1S4/PP2P3P/2GK1G3/LN5RL b GN5Pb 79",
             EngineResultStatus::Mate},
            {"9/9/9/9/4k4/9/9/9/K8 b SLP 1", EngineResultStatus::NoMate},
        };
        for (const auto& c : quickLimitCases)
        {
            pos_init(c.sfen);
            const auto original = pos.sfen();
            const auto key = pos.key();
            EngineSearchConfig config;
            config.nodes_limit = 5000;
            config.depth_limit = 50;
            config.table_limits = {0, 0, 0, 0, 1024 * 1024, 3 * 1024 * 1024, 4 * 1024 * 1024};
            config.path_collection = {3 * 1024 * 1024 / 512, 64};
            config.record_collection = {4 * 1024 * 1024 / 512, 64, 10};
            config.short_search = {false, false, true, true, true};
            const auto limited = run_engine_search(pos, experimental, config);
            config.nodes_limit = 100000;
            const auto resolved = run_engine_search(pos, experimental, config);
            tester.test(std::string("GPS quick defense keeps limited result unknown: ") + c.sfen,
                        limited.search.status == ExperimentalStatus::NodeLimit
                        && limited.result.status == EngineResultStatus::Unknown
                        && resolved.result.status == c.result
                        && pos.key() == key && pos.sfen() == original);
            config.short_search = {};
            config.root_iteration.initial_nodes = 256;
            config.nodes_limit = 5000;
            std::atomic<std::uint64_t> iterationProgress{0};
            const auto iterativeLimited = run_engine_search(pos, experimental, config, nullptr, &iterationProgress);
            const auto limitedProgress = iterationProgress.load(std::memory_order_relaxed);
            config.nodes_limit = 100000;
            const auto iterativeResolved = run_engine_search(pos, experimental, config, nullptr, &iterationProgress);
            tester.test(std::string("GPS root iterations honor total node limit: ") + c.sfen,
                        iterativeLimited.search.root_iterations > 1 && iterativeLimited.search.nodes <= 5000
                        && limitedProgress == iterativeLimited.search.nodes
                        && (iterativeLimited.result.status == EngineResultStatus::Unknown
                            || iterativeLimited.result.status == c.result)
                        && iterativeResolved.result.status == c.result
                        && iterativeResolved.search.nodes <= 100000
                        && iterationProgress.load(std::memory_order_relaxed) == iterativeResolved.search.nodes
                        && pos.key() == key && pos.sfen() == original);
        }
        pos_init("ln3+P1+PK/1rk4+B1/3p1+L1+S1/p1p2p1+B1/3+r3s1/7s1/4p1+n+pp/+p3+n2p+p/1+p3+p+p+p+p b 2GN2L2gsp 1");
        const auto deepNoMateSfen = pos.sfen();
        const auto deepNoMateKey = pos.key();
#if !defined(__EMSCRIPTEN__)
        std::atomic<std::uint64_t> liveNodes{0};
        std::atomic<bool> liveStop{false}, liveDone{false};
        ExperimentalResult liveResult;
        std::thread liveWorker([&] {
            liveResult = experimental.search(pos, 1000000, 50, 0, &liveStop, {}, {}, {}, {}, &liveNodes);
            liveDone.store(true, std::memory_order_release);
        });
        while (liveNodes.load(std::memory_order_relaxed) < 100
               && !liveDone.load(std::memory_order_acquire))
            std::this_thread::yield();
        liveStop.store(true, std::memory_order_relaxed);
        liveWorker.join();
        tester.test("GPS live progress can be observed and stopped from another thread",
                    (liveResult.status == ExperimentalStatus::Stopped
                     || liveResult.status == ExperimentalStatus::Complete)
                    && liveResult.nodes >= 100 && liveNodes.load(std::memory_order_relaxed) == liveResult.nodes
                    && pos.key() == deepNoMateKey && pos.sfen() == deepNoMateSfen);
#if defined(USE_MATE_DFPN)
        ExperimentalEngineSolver sharedStopSolver;
        sharedStopSolver.alloc(8);
        std::atomic<bool> sharedLiveStop{false}, sharedLiveDone{false};
        Move sharedLiveResult = Move::none();
        std::thread sharedWorker([&] {
            sharedLiveResult = sharedStopSolver.mate_dfpn_with_stop(pos, 1000000, sharedLiveStop);
            sharedLiveDone.store(true, std::memory_order_release);
        });
        while (sharedStopSolver.get_nodes_searched() < 100 && !sharedLiveDone.load(std::memory_order_acquire))
            std::this_thread::yield();
        sharedLiveStop.store(true, std::memory_order_relaxed);
        sharedWorker.join();
        tester.test("GPS engine shared stop interrupts a live search",
                    sharedLiveResult == Move::none() && sharedStopSolver.get_nodes_searched() >= 100
                    && sharedStopSolver.get_pv().empty() && pos.key() == deepNoMateKey
                    && pos.sfen() == deepNoMateSfen);
#endif // defined(USE_MATE_DFPN)
#endif // !defined(__EMSCRIPTEN__)
        const auto deepNoMate = experimental.search(pos, 1000000, 50);
        tester.test("GPS experimental solver resolves deeper no-mate",
                    deepNoMate.status == ExperimentalStatus::Complete
                    && deepNoMate.record.proof_disproof.is_checkmate_fail()
                    && pos.key() == deepNoMateKey && pos.sfen() == deepNoMateSfen);
        for (const auto& inCheckMate : {"8k/4K3r/7G1/8R/9/9/9/9/9 b - 1",
                                        "5RB1k/9/7Kr/9/9/8L/9/9/4G4 b G 1"})
        {
            pos_init(inCheckMate);
            const auto original = pos.sfen();
            const auto key = pos.key();
            const auto result = experimental.search(pos, 5000, 50);
            tester.test(std::string("GPS experimental solver finds evasion checkmate: ") + inCheckMate,
                        result.status == ExperimentalStatus::Complete
                        && result.record.proof_disproof.is_checkmate_success()
                        && result.record.best_move.is_ok() && pos.sfen() == original && pos.key() == key);
        }
#endif
    }

    {
        // see_ge()のテスト
        auto      section = tester.section("see_ge");


        // 平手初期化
        hirate_init();

        // see_geのしきい値がv以下の時だけtrueが返ってくるかをテストする。
        // つまりはsee値がvであるかをテストする関数。
        auto see_ge_th = [&](int v) {
            Value th     = Value(v);
            bool  all_ok = true;
            all_ok &= pos.see_ge(m, th);       // see_ge(m, th) == true
            all_ok &= !pos.see_ge(m, th + 1);  // see_ge(m,  1) == false
            all_ok &= pos.see_ge(m, th - 1);   // see_ge(m, -1) == true
            return all_ok;
        };

        // 76歩、34歩の局面を作る。
        m = pos.to_move(make_move16(SQ_77, SQ_76));
        pos.do_move(m);
        m = pos.to_move(make_move16(SQ_33, SQ_34));
        pos.do_move(m);
        // 22角成りの指し手について
        m = pos.to_move(make_move_promote16(SQ_88, SQ_22));
        // 角を取るが、see値は、同銀と取り返されて、駒の損得なし。

        tester.test("pos1move", see_ge_th(0));

        pos.do_move(m);
        // 馬を取り返さずにあえて84歩
        m = pos.to_move(make_move16(SQ_83, SQ_24));
        pos.do_move(m);

        // この局面で31馬は、同金とされて、(see値は)馬、銀の交換 = 馬を損して銀を得する
        m = pos.to_move(make_move16(SQ_22, SQ_31));
        tester.test("pos2move", see_ge_th(-Eval::HorseValue + Eval::SilverValue));

        // この局面で33角打ちは、同桂で同馬。(see値は)角損 + 桂得。
        m = pos.to_move(make_move_drop16(BISHOP, SQ_33));
        tester.test("pos2drop", see_ge_th(-Eval::BishopValue + Eval::KnightValue));

        // この局面で33馬は、同桂でタダ。(see値は)馬損。
        m = pos.to_move(make_move16(SQ_22, SQ_33));
        tester.test("pos2move", see_ge_th(-Eval::HorseValue));
    }

    {
        // null moveのテスト
        auto section = tester.section("nullmove");
        matsuri_init();


        // null moveして、局面情報がおかしくならないかのテスト。
        pos.do_null_move();
        tester.test("pos_is_ok()", pos.pos_is_ok());

        // 駒取り後のnull moveは直前の捕獲駒を引き継がず、取り消すと元の状態に戻す。
        pos.set_hirate();
        for (const char* usi : {"7g7f", "3c3d", "8h2b+"})
            pos.do_move(USIEngine::to_move(pos, usi));
        const auto capturedSfen = pos.sfen();
        const auto capturedKey = pos.key();
        tester.test("capture before null move", pos.captured_piece() == W_BISHOP && !pos.checkers());
        pos.do_null_move();
        tester.test("null move clears captured piece", pos.captured_piece() == NO_PIECE);
        pos.undo_null_move();
        tester.test("undo null move restores captured piece",
                    pos.captured_piece() == W_BISHOP && pos.key() == capturedKey
                      && pos.sfen() == capturedSfen);
    }

    {
        // packed sfenのテスト
        auto section = tester.section("PackedSfen");

        std::vector<string> test_sfens = {
          "lnsgkgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w -",
          "lns1kgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w -",
          "lnsgkgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGK4 w -",
          "lnsgk4/9/ppppppppp/9/9/9/PPPPPPPPP/9/LNSGK4 w GBRgbr",
        };

        // packed by cshogi
        /*
			board = cshogi.Board()
			psfen = np.zeros(32, dtype=np.uint8)
			board.set_sfen(sfen)
			board.to_psfen(psfen)
			print(np.array2string(psfen, separator=', '))
		*/
        std::vector<PackedSfen> packed_sfens = {
          {89,  164, 81, 34, 12,  171, 68, 252, 44,  167, 68, 56, 94,  137, 240, 72,
           132, 87,  34, 60, 167, 68,  56, 86,  137, 248, 88, 70, 137, 48,  188, 126},
          {89, 164, 81,  34, 12, 171, 68,  252, 44,  167, 68, 56, 94,  137, 240, 72,
           4,  18,  225, 57, 37, 194, 177, 74,  196, 199, 50, 74, 132, 97,  191, 126},
          {89,  164, 81, 34,  88, 37,  226, 199, 41,  17,  188, 18, 129, 68,  120, 37,
           194, 115, 74, 132, 99, 149, 136, 143, 101, 148, 8,   67, 106, 107, 191, 126},
          {89,  36,  18, 1,  137, 128, 68,  64,  34, 144, 8,   175, 68,  120, 78,  137,
           112, 172, 18, 97, 25,  37,  194, 112, 30, 159, 251, 252, 166, 212, 218, 90}};

        bool success = true;
        for (size_t i = 0; i < test_sfens.size(); ++i)
        {
            auto  sfen        = test_sfens[i];
            auto& packed_sfen = packed_sfens[i];

            pos.set(sfen);

            PackedSfen ps;
            pos.sfen_pack(ps);

            // バイナリ列として一致するか。
            success &= ps == packed_sfen;

            // decodeで元のsfenになることは、このあとのランダムプレイヤーのテストで散々やっているから
            // ここでやる必要なし。
        }
        tester.test("handicapped sfen", success);

        // PackedSfenは1バイト境界にも配置される。全バイトの比較とhashの一致を確認する。
        struct alignas(size_t) UnalignedPackedSfen { u8 padding; PackedSfen value; };
        UnalignedPackedSfen left{}, right{};
        for (usize i = 0; i < sizeof(left.value.data); ++i)
            left.value.data[i] = right.value.data[i] = u8(i * 7);
        bool bytesCompared = left.value == right.value
                          && PackedSfenHash{}(left.value) == PackedSfenHash{}(right.value);
        for (usize i = 0; i < sizeof(left.value.data); ++i) {
            right.value.data[i] ^= 1;
            bytesCompared &= left.value != right.value;
            right.value.data[i] ^= 1;
        }
        tester.test("unaligned comparison and hash", bytesCompared);
    }

#if defined(USE_PARTIAL_KEY)
    {
        // 部分hashkeyのテスト
        auto section = tester.section("PartialKey");
        {
            PRNG     my_rand(114514);
            Position pos2;

            bool ok = true;

            for (int i = 0; i < 1000; ++i)
            {

                pos.set_hirate();
                for (int j = 1; j < MAX_PLY; ++j)
                {
                    MoveList<LEGAL_ALL> ml(pos);

                    // 指し手がない == 負け == 終了
                    if (ml.size() == 0)
                        break;

                    Move m = ml.begin()[my_rand.rand(ml.size())];
                    pos.do_move(m);

					// 📓 sfen経由でset()を呼び出す。この時、set()によってpartial keyが初期化される。
					//     差分更新したpartial keyと一致するかをテストする。

					auto      sfen = pos.sfen();

                    pos2.set(sfen);

                    // clang-format off

                    // 部分keyが一致するか。
                    ok &= pos.st->board_key     == pos2.st->board_key;
                    ok &= pos.st->hand_key      == pos2.st->hand_key;
                    ok &= pos.st->pawnKey       == pos2.st->pawnKey;
                    ok &= pos.st->nonPawnKey[0] == pos2.st->nonPawnKey[0];
                    ok &= pos.st->nonPawnKey[1] == pos2.st->nonPawnKey[1];
                    ok &= pos.st->materialKey   == pos2.st->materialKey;
                    ok &= pos.st->minorPieceKey == pos2.st->minorPieceKey;

                    // clang-format on

                    //if (!ok)
                    //    tester.test("game " + std::to_string(i) + " ply = " + std::to_string(j), ok);
                }
            }
            tester.test("partial hash key", ok);
        }
    }
#endif

    {
        // それ以外のテスト
        auto section = tester.section("misc");
        {
            // 盤面の反転

            // 23歩不成ができ、かつ、23歩不成では駒の捕獲にはならない局面。
            pos_init("lnsgk1snl/1r4g2/p1ppppb1p/6pP1/7R1/2P6/P2PPPP1P/1SG6/LN2KGSNL b BP2p 21");
            auto flipped = pos.flipped_sfen();
            tester.test(
              "flip sfen",
              flipped == "lnsgk2nl/6gs1/p1pppp2p/6p2/1r7/1pP6/P1BPPPP1P/2G4R1/LNS1KGSNL w 2Pbp 21");
        }
    }

    {
        // 深いdepthのperftのテストが通っていれば、利きの計算、指し手生成はおおよそ間違っていないと言える。

        auto section2 = tester.section("Perft");

        {
            auto section3 = tester.section("hirate");
            hirate_init();
            const s64 p_nodes[] = {0, 30, 900, 25470, 719731, 19861490, 547581517};

            for (Depth d = 1; d <= 6; ++d)
            {
                u64 nodes = perft(pos, d);
                u64 pn    = p_nodes[d];
                tester.test("depth " + std::to_string(d) + " = " + std::to_string(pn),
                            nodes == pn && pos.pos_is_ok());
            }
        }

        {
            auto section3 = tester.section("matsuri");
            matsuri_init();

            const s64 p_nodes[] = {0, 207, 28684, 4809015, 516925165};

            for (Depth d = 1; d <= 4; ++d)
            {
                u64 nodes = perft(pos, d);
                u64 pn    = p_nodes[d];
                tester.test("depth " + std::to_string(d) + " = " + std::to_string(nodes),
                            nodes == pn && pos.pos_is_ok());
            }
        }
    }

    // ランダムプレイヤーでの対局によるテスト

    // packed sfenのtest
    auto extra_test1 = [&](Position& pos) {
        PackedSfen ps;

        string     sfen     = pos.sfen();
        int        game_ply = pos.game_ply();
        pos.sfen_pack(ps);

        Position pos2;
        pos2.set_from_packed_sfen(ps);
        string sfen2 = pos2.sfen(game_ply);

        return sfen == sfen2;
    };

    // 駒落ちのpacked sfenのテスト
    auto extra_test2 = [&](Position& pos) {
        PackedSfen ps;

        string     sfen     = pos.sfen();
        int        game_ply = pos.game_ply();
        pos.sfen_pack(ps);

        Position pos2;
        pos2.set_from_packed_sfen(ps);
        // ここから駒を5枚ほど落とす。
        int count = 0;
        for (auto sq : SQ)
        {
            auto pc = pos2.piece_on(sq);
            if (pc != NO_PIECE && type_of(pc) != KING)
            {
                pos2.board[sq] = NO_PIECE;  // 自分のclass内なので直接書き換えてしまう。
                if (++count >= 5)
                    break;
            }
        }
        string sfen2 = pos2.sfen(game_ply);
        pos2.sfen_pack(ps);  // 駒落ちのpacked sfenができた。

        Position pos3;
        pos3.set_from_packed_sfen(ps);

        string sfen3 = pos3.sfen(game_ply);

        return sfen2 == sfen3;
    };

    {
        // 対局回数→0ならskip
        s64 random_player_loop = tester.options["random_player_loop"];
        if (random_player_loop)
        {
            auto section2 = tester.section("GamesOfRandomPlayer");

            // seed固定乱数(再現性ある乱数)
            PRNG      my_rand(114514);


            for (s64 i = 0; i < random_player_loop; ++i)
            {
                // 平手初期化
                hirate_init();
                bool fail = false;

                // 512手目まで
                for (int ply = 0; ply < 512; ++ply)
                {
                    MoveList<LEGAL_ALL> ml(pos);

                    // 指し手がない == 負け == 終了
                    if (ml.size() == 0)
                        break;

                    Move m = ml.begin()[my_rand.rand(ml.size())];

                    pos.do_move(m);

                    if (!pos.pos_is_ok() || !extra_test1(pos) || !extra_test2(pos))
                        fail = true;
                }

                // 今回のゲームのなかでおかしいものがなかったか
                tester.test(string("game ") + std::to_string(i + 1), !fail);
            }
        }
    }
}


} // namespace YaneuraOu
