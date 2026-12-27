#include "unit_test.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <sstream>
#include <variant>
#include "../attacks.h"
#include "../benchmark.h"
#include "../position.h"
#include "../usi.h"
#include "../misc.h"
#include "../book/book.h"
#include "../tt.h"
#include "../extra/generic_thread.h"

#if defined(YANEURAOU_ENGINE_DEEP)
#include "../engine/dlshogi-engine/SearchOptions.h"
#include "../eval/deep/nn_types.h"
#endif

#if defined(YANEURAOU_ENGINE_DEEP) && defined(ENABLE_NN_CACHE)
#include "../engine/dlshogi-engine/PolicyValueCache.h"
#include <atomic>
#include <thread>
#endif

using namespace std;
namespace YaneuraOu {

static void test_bitboard(Test::UnitTester& tester, IEngine& engine);

namespace Test
{

	// --------------------
	//      UnitTest
	// --------------------

	// UnitTest用。
	// "unittest"コマンドで用いる。
	// 呼び出し例はtestcmd/unit_test.cppのTest::UnitTest()とPosition::UnitTest()を見ること。

	UnitTester::UnitTester()
	{
		cout << "=== Start UnitTest ===" << endl;
	}

	UnitTester::~UnitTester()
	{
		cout << "=== Summary UnitTest ===" << endl;

		auto passed = test_count - errors.size();
		cout << "Summary : " << passed << " / " << test_count << " passed." << endl;

		if (errors.empty())
			cout << "-> Passed all UnitTests." << endl;
		else
		{
			cout << "Error List : " << endl;
			for (auto s : errors)
				cout << s << endl;
		}

		cout << "=== Finish UnitTest === " << endl;
	}

	// Test用のコマンド
	// 例) tester.test("局面の整合性テストその1",pos.pos_is_ok());
	void UnitTester::test(const std::string& message, bool b)
	{
		stringstream ss;
		ss << section_name() << " " << message;
		auto left = ss.str();

		string right = b ? "passed" : "failed";

		// 横、80文字ぐらいで収まるように。
		// 長いテスト名では、符号なしの減算がアンダーフローしないよう先に幅を比較する。
		const auto width = left.size() + right.size();
		const auto padding = width < 79 ? 79 - width : 0;

		string mes = left + string(padding, '.') + right;

		cout << mes << endl;

		// errorがあったなら、summeryで表示するために保存しておく。
		if (!b)
			errors.emplace_back(mes);

		++test_count;
	}

	void UnitTester::run(std::function<void(UnitTester&, IEngine& )> f)
	{
		// 対象の関数を実行する前に呼び出されるcallback
		if (before_run)
			before_run();

		f(*this, *engine);

		if (after_run)
			after_run();
	}

	// Sectionを作る。
	// 使い方は、Position::UnitTest()を見ること。
	const std::string UnitTester::section_name()
	{
		stringstream ss;

		ss << "[";
		bool first = true;
		for (auto section : sections)
		{
			if (!first)
				ss << "::";
			first = false;

			ss << section;
		}
		ss << "]";

		return ss.str();
	}

#if !STOCKFISH
// ----------------------------------
//      置換表の単体テスト
// ----------------------------------

static void test_tt(UnitTester& unittest, IEngine& engine)
{
	auto section1 = unittest.section("TT");
	{
		auto section = unittest.section("generic thread pool");
		Generic::ThreadPool pool;
		pool.resize(2);
		TranspositionTable empty;
		unittest.test("unallocated table hashfull", empty.hashfull() == 0);
		empty.new_search();
		empty.clear(pool);
		unittest.test("unallocated table generation cleared", empty.generation() == 0);
		TranspositionTable tt;
		tt.resize(1, pool);
		tt.clear(pool);
		Position pos;
		pos.set_hirate();
		const auto key = pos.key();
		auto [hit, data, writer] = tt.probe(key, pos);
		unittest.test("empty after clear", !hit);
		writer.write(key, Value(100), false, BOUND_LOWER, 8,
		             make_move(SQ_77, SQ_76, BLACK, PAWN), Value(20), 0);
		unittest.test("entry written", std::get<0>(tt.probe(key, pos)));
        // 深さを0にしても他のフィールドは残る。非ヒット時には公開してはならない。
        writer.write(key, Value(123), true, BOUND_EXACT, 8,
                     make_move(SQ_77, SQ_76, BLACK, PAWN), Value(45), 0);
        writer.penalize(255);
        auto [miss, emptyData, emptyWriter] = tt.probe(key, pos);
        unittest.test("unoccupied entry returns empty data",
                      !miss && emptyData.move == Move::none() && emptyData.value == VALUE_NONE
                        && emptyData.eval == VALUE_NONE && emptyData.depth == DEPTH_NONE
                        && emptyData.bound == BOUND_NONE && !emptyData.is_pv);
        emptyWriter.write(key, Value(100), false, BOUND_LOWER, 8,
                          make_move(SQ_77, SQ_76, BLACK, PAWN), Value(20), 0);
        unittest.test("miss writer remains usable", std::get<0>(tt.probe(key, pos)));
		tt.resize(1, pool);
		unittest.test("same size preserves entry", std::get<0>(tt.probe(key, pos)));
		tt.new_search();
		unittest.test("generation advances", tt.generation() != 0);
		tt.clear(pool);
		unittest.test("entry cleared", !std::get<0>(tt.probe(key, pos)));
		unittest.test("generation cleared", tt.generation() == 0);
		writer.write(key, Value(100), false, BOUND_LOWER, 8,
		             make_move(SQ_77, SQ_76, BLACK, PAWN), Value(20), 0);
		pool.resize(0);
		tt.clear(pool);
		unittest.test("entry cleared without workers", !std::get<0>(tt.probe(key, pos)));
	}
	{
		TranspositionTable tt;

		// 単体テストでは10件の書き込みを確認するため、1MBで十分。
		if (auto* pool = engine.get_generic_threads()) {
			tt.resize(1, *pool);
			tt.clear(*pool);
#if defined(YANEURAOU_ENGINE)
		} else if (auto* pool = engine.get_threads()) {
			tt.resize(1, *pool);
			tt.clear(*pool);
#endif // defined(YANEURAOU_ENGINE)
		} else {
			// プールを持たない自作エンジンでもTTのテストを実行できる。
			Generic::ThreadPool fallbackPool;
			fallbackPool.resize(1);
			tt.resize(1, fallbackPool);
			tt.clear(fallbackPool);
		}

		auto section2 = unittest.section("probe()");
		Position pos;

		pos.set_hirate();

		u64 posKey = u64(pos.key());
		auto [ttHit, ttData, ttWriter] = tt.probe(posKey, pos);
		for (int i = 0; i < 10; ++i)
		{
			Value v = Value(i*100-500);
			bool pv = (i % 2) != 0;
			Bound b = BOUND_LOWER;
			Depth d = 16 + i;
			Move m = make_move(SQ_77, SQ_76, BLACK, PAWN);
			Value ev = Value(i*200-1000);
			int g = 5;
			ttWriter.write(posKey, v, pv, b, d, m, ev, g);

			auto [ttHit, ttData, ttWriter] = tt.probe(posKey, pos);
			bool ok = true;
			ok &= ttHit;
			if (ttHit)
			{
				ok &= ttData.value == v;
				ok &= ttData.is_pv == pv;
				ok &= ttData.bound == b;
				ok &= ttData.depth == d;
				ok &= ttData.move  == m;
				ok &= ttData.eval  == ev;
			}
			unittest.test("write & probe", ok);
		}
	}
}
#endif

#if !STOCKFISH
// USI変換の単体テスト。
static void test_usi(UnitTester& tester, [[maybe_unused]] IEngine& engine) {
    auto section1 = tester.section("USI");

    Position  pos;


    // SFEN文字列でのPosition初期化
    auto sfen_init = [&](const std::string& sfen) { pos.set(sfen); };

    {
        auto section2 = tester.section("to_move()");
        {
            sfen_init("2sgkgs2/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1");

            auto moves =
              "6a5b 1g1f 4a3b 1f1e 3a2b 2g2f 2c2d 7g7f 3b2c 2f2e 2d2e 2h2e P*2d 2e9e 7a8b 8h6f 8c8d 3i3h 5b6b 7i6h 6b7b 9e9f 7b8c 6h7g 7c7d 7f7e 7d7e 7g8f 8b7c 1e1d 1c1d 8f7e P*7d 7e8f 5a5b P*7b 5b6b 7b7a+ 6b7a P*7e 7a6b 7e7d 7c7d 8f9e P*7e 9f8f 8d8e 8f9f 5c5d 5g5f 6c6d 5f5e 6b6c 5e5d 6c5d 8i7g 6d6e 6f5g 2c3d 6i7h 3d4e 4g4f P*5f 5g6h 4e5e 3h4g 6e6f 4f4e 9c9d 9e9d 8c8d 6g6f P*9e 9d9c 8d9d P*5g 9e9f P*2c 2b2c 5g5f 5e4e P*4f 4e4d 4f4e 4d4e 9c8b 7e7f 7g6e 7d7e P*4f 4e4d 4f4e 4d4e 7h6g R*8i 5i4h 8i9i+ P*4f 4e4d 4f4e 4d4e 6e7c+ 4c4d 7c7d 9d8d 7d8d 7e8d 4g4f 4e4f 6h4f L*4e 6g5g 4e4f 5g4f 5d4c 5f5e P*5c G*2b 2c3d L*5i 4d4e 4f3f 4e4f 3f4f P*4e 4f3f 4e4f 3f4f P*4e 4f3f 4e4f 3f4f P*4e 4f3f 4e4f 3f4f P*4e 4f3f 4e4f 3f4f P*4e 4f3f N*4d 4h3h 4d3f 3g3f 4e4f P*2g S*4g 3h2h 4g3f P*4d 4c4d P*4h 2d2e P*3g 3f2g 2h2g 2e2f 2g2f 3d3e 2f2e G*2d 2e1f 1d1e 1f1g P*2f N*3f 3e3f 3g3f B*2g S*3h 2g3f+ 1g2h N*3e S*1h 2f2g+ 1h2g 3e2g+ 3h2g 3f6c N*3f 4d3d 3f2d P*2f 2g2f S*2g 2h3i P*2h G*3g 2h2i+ 3i2i P*2h 2i3i N*5g 3g4f 5g4i+ 3i4i G*6h P*7i 9i7i G*5h 6h5h 4i5h 7i7h G*6h G*6g 5h4g 7h6h N*3f G*5g 4g3g 6h4h 3g2g 4h4f P*3g 3d4e S*3e 4f4g P*4i 4e5f 4i4h 4g4h 5i5g 5f5g 1i1e 5g5h 2g1f 5h5i P*4f 4h4i 1e1c+ 4i5h 1f1e 5h4g G*3i 4g5h 8b7a+ 6c6d 1e1d 6d5e 8g8f 8e8f P*8g 8f8g";
            // ↑この局面、最後の8f8gが歩の不成だが、これがUSIEngine::to_move()で非合法手扱いされないかをテストする。
            // cf. https://github.com/yaneurao/YaneuraOu/issues/190

            std::istringstream is(moves);
            std::string        token;
            bool          fail = false;

            while (is >> token)
            {
                Move m = USIEngine::to_move(pos, token);
                if (m == Move::none())
                    fail = true;

                pos.do_move(m);
            }

            tester.test("pawn's unpromoted move", !fail);
        }
    }
}

#endif

	// --------------------
	// UnitTest本体。"unittest"コマンドで呼び出される。
	// --------------------

	// コマンド例
	//	unittest
	//	→　通常のUnitTest
	//  unittest random_player_loop 1000
	//  →　ランダムプレイヤーでの自己対局1000回を行うUnitTest


	void UnitTest(istringstream& is, IEngine& engine)
	{
		// UnitTestを呼び出してくれるclass。
		UnitTester tester;

		// 入力文字列を解釈
		string token;
		s64 random_player_loop = 0; // ランダムプレイヤーの対局回数(0を指定するとskip)
		while (is >> token)
		{
			if (token == "random_player_loop")
				is >> random_player_loop;
		}
		cout << "random_player_loop : " << random_player_loop << endl;

		// testerのoptionsに代入しておく。
		tester.options.add("random_player_loop", Option(random_player_loop));

		// --- 各classに対するUnitTest

		tester.engine = &engine;

#if defined(YANEURAOU_ENGINE_DEEP)
        tester.run([](UnitTester& tester, IEngine& engine) {
            auto section = tester.section("Deep search options");
            const int saved_temperature = engine.get_options().count("Softmax_Temperature")
                                          ? int(engine.get_options()["Softmax_Temperature"]) : 174;
            dlshogi::SearchOptions search_options;
            OptionsMap options;
            search_options.add_options(options);
#if defined(ENABLE_NN_CACHE)
            tester.test("NN cache default matches the advertised option",
                        search_options.dnn_cache_size == 1000000
                        && int(options["DNN_Cache_Size"]) == 1000000);
#endif
            std::vector<float> defaults{0.0f, 1.74f};
            Eval::dlshogi::softmax_temperature_with_normalize(defaults);
            const float expected = 1.0f / (1.0f + std::exp(-1.0f));
            tester.test("advertised default 174 is applied", search_options.softmax_temperature == 174
                        && std::abs(defaults[1] - expected) < 1e-6f);
            std::istringstream command("name Softmax_Temperature value 100");
            options.setoption(command);
            std::vector<float> changed{0.0f, 1.0f};
            Eval::dlshogi::softmax_temperature_with_normalize(changed);
            tester.test("setoption updates the effective temperature", search_options.softmax_temperature == 100
                        && std::abs(changed[1] - expected) < 1e-6f);
            Eval::dlshogi::set_softmax_temperature(saved_temperature / 100.0f);
        });
#endif

#if defined(YANEURAOU_ENGINE_DEEP) && defined(ENABLE_NN_CACHE)
        tester.run([](UnitTester& tester, IEngine&) {
            auto section = tester.section("PolicyValueCache");
            dlshogi::PolicyValueCache cache;
            std::vector<HASH_KEY> keys;
            for (u64 i = 0; keys.size() < 512; ++i) {
                HASH_KEY key(i);
                if ((std::hash<HASH_KEY>{}(key) & 255) == 0)
                    keys.push_back(key);
            }
            auto put = [&](size_t i) {
                const float value = float(i);
                cache.Store(keys[i], value, 2, [value](size_t j) { return value + float(j); });
            };
            auto get = [&](size_t i) {
                float value = 0;
                float policy[2]{};
                return cache.Lookup(keys[i], 2, value, [&](size_t j, float x) { policy[j] = x; })
                    && value == float(i) && policy[0] == value && policy[1] == value + 1;
            };
            tester.test("disabled cache misses", !get(0));
            cache.SetCapacity(512); // Two entries per shard.
            put(0); put(1);
            const bool firstHit = get(0);
            put(2);
            tester.test("LRU preserves touched entry and evicts oldest", firstHit && get(0) && !get(1) && get(2));
            float unused = 0;
            tester.test("different policy size misses", !cache.Lookup(keys[0], 1, unused, [](size_t, float) {}));
            cache.SetCapacity(256); // One entry per shard, forcing concurrent eviction.
            std::atomic<int> errors{0};
            std::vector<std::thread> workers;
            for (int t = 0; t < 4; ++t)
                workers.emplace_back([&, t] {
                    for (int i = 0; i < 10000; ++i) {
                        const size_t index = (i * 37 + t * 113) % keys.size();
                        const float expected = float(index);
                        cache.Store(keys[index], expected, 2,
                                    [expected](size_t j) { return expected + float(j); });
                        float value = 0, policy[2]{};
                        if (cache.Lookup(keys[index], 2, value, [&](size_t j, float x) { policy[j] = x; })
                            && (value != expected || policy[0] != expected || policy[1] != expected + 1))
                            ++errors;
                    }
                });
            for (auto& worker : workers)
                worker.join();
            tester.test("concurrent eviction retains matching values", errors == 0);
            cache.SetCapacity(0);
            tester.test("disabling cache clears entries", !get(0));
        });
#endif

		// perftの局面設定エラーが、エンジンのインターフェースを通って呼び出し側へ返ることを確認。
        tester.run([](UnitTester& tester, IEngine& engine) {
            auto section = tester.section("Perft");
            for (const auto& sfen : {std::string(), std::string("not-a-sfen"),
                                    std::string("9/9/9/9/9/9/9/9/9 x - 1"),
                                    std::string("9/9/9/9/9/9/9/9/9 b Z 1")})
            {
                auto result = engine.perft(sfen, 1);
                const auto* error = std::get_if<PositionSetError>(&result);
                tester.test("Invalid SFEN returns a diagnostic: " + sfen,
                            error && std::string(error->what()).find("Invalid SFEN") != std::string::npos);
            }

            auto depth1 = engine.perft(StartSFEN, 1);
            const auto* nodes1 = std::get_if<u64>(&depth1);
            tester.test("Start position depth 1 = 30", nodes1 && *nodes1 == 30);

            auto depth3 = engine.perft(StartSFEN, 3);
            const auto* nodes3 = std::get_if<u64>(&depth3);
            tester.test("Start position depth 3 = 25470", nodes3 && *nodes3 == 25470);
        });

        // ベンチマークの既定値と、不正なspeedtest引数の補正を確認する。
        tester.run([](UnitTester& tester, IEngine&) {
            auto section = tester.section("Benchmark");
            std::istringstream benchDefaults;
            auto commands = Benchmark::setup_bench(StartSFEN, benchDefaults);
            tester.test("bench defaults retain four 15-second positions",
                        commands.size() == 11
                          && commands[0] == "setoption name Threads value 1"
                          && commands[1] == "setoption name USI_Hash value 1024"
                          && commands[2] == "ucinewgame"
                          && std::count(commands.begin(), commands.end(), "go movetime 15000") == 4);

            std::istringstream pgoBench("1024 1 14 default depth");
            commands = Benchmark::setup_bench(StartSFEN, pgoBench);
            tester.test("PGO bench retains depth-limited searches",
                        std::count(commands.begin(), commands.end(), "go depth 14") == 4);

            for (const std::string input : {"32 1024 150", "0 0 0", "-1 -1 -1", "1 64 2147484",
                                           "9223372036854775807 9223372036854775807 9223372036854775807"})
            {
                std::istringstream args(input);
                const auto setup = Benchmark::setup_benchmark(args);
                const int maxSeconds = std::numeric_limits<int>::max() / 1000;
                const std::string expected = input == "32 1024 150" ? "32 1024 150"
                  : input == "0 0 0" || input == "-1 -1 -1" ? "1 1 1"
                  : input == "1 64 2147484" ? "1 64 " + std::to_string(maxSeconds)
                  : std::to_string(MaxThreads) + " " + std::to_string(MaxHashMB) + " " + std::to_string(maxSeconds);
                bool positiveTimes = true;
                for (const auto& command : setup.commands)
                    if (command.find("go movetime ") == 0)
                    {
                        std::istringstream time(command.substr(12));
                        i64 milliseconds = 0;
                        positiveTimes = positiveTimes && bool(time >> milliseconds) && milliseconds > 0;
                    }
                tester.test("speedtest accepts and bounds " + input.substr(0, 24),
                            setup.filledInvocation == expected && positiveTimes);
            }

            std::istringstream args("9223372036854775807");
            const auto setup = Benchmark::setup_benchmark(args);
            tester.test("speedtest default hash uses bounded threads",
                        setup.threads == MaxThreads && setup.ttSize == std::min(i64(128) * MaxThreads, i64(MaxHashMB)));
        });

		// Book namespace
		tester.run(Book::UnitTest);

		// Bitboard class
		tester.run(test_bitboard);

		// Position class
		tester.run(Position::UnitTest);

#if !STOCKFISH
		// Transposition Table
		tester.run(test_tt);
#endif

#if !STOCKFISH
		// USI namespace
		tester.run(test_usi);
#endif

		// 指し手生成のテスト
		//tester.run(MoveGen::UnitTest)

	}

} // namespace Test;


using namespace BB_Table;
using namespace Attacks;

// UnitTest
static void test_bitboard(Test::UnitTester& tester, IEngine& engine)
{
	//Bitboard b(SQ_75);
	//std::cout << lanceEffect<WHITE>(SQ_71, b) << std::endl;
	//std::cout << lanceEffect<WHITE>(SQ_72, b) << std::endl;

	auto section1 = tester.section("Bitboard");
#if defined(ENABLE_TEST_CMD)
    Attacks::test_sliding_attacks(tester);
#endif

	{
		// SQの升のbitを立てて、それがちゃんと読み取れるかのテスト
		bool all_ok = true;
		for (Rank r = RANK_1; r <= RANK_9; ++r)
			for (File f = FILE_1; f <= FILE_9; ++f)
			{
				Square sq = f | r;
				Bitboard b = square_bb(sq);
				all_ok &= b.test(sq);    // そのbitが立っているか
				all_ok &= b.pop_lsb() == sq; // 1の立っているbitをもらえば、その升であるか。
			}
		tester.test("sq occupied", all_ok);
	}
	{
		// byteswap_bb()が128bit全体のバイト順を反転することを確認する。

		Bitboard b(0x0123456789abcdef, 0xfedcba9876543210);
		Bitboard r = b.byteswap_bb();

		tester.test("byteswap_bb", r.extract64<0>() == 0x1032547698badcfe && r.extract64<1>() == 0xefcdab8967452301);
	}
	{
		// 9段目が0、そこ以外が1のmask(香の利きを求めるコードのなかで使っている)
		Bitboard mask(0x3fdfeff7fbfdfeffULL , 0x000000000001feffULL);

		tester.test("Rank9BB", Rank9BB == ~mask);
	}

	{
		// 駒の利き

		bool all_ok = true;

		// 何も駒のない盤面上に駒ptを55に置いた時の利きの数。
		int p0_table[] = {
			0,1,4,2,5,16,16,6,	// Empty、歩、香、桂、銀、角、飛、金
			8,6,6,6,6,20,20,6,	// 玉、と、…
		};
		// 駒が敷き詰められた盤面上で駒ptを55に置いた時の利きの数。
		int p1_table[] = {
			0,1,1,2,5, 4, 4,6,	// Empty、歩、香、桂、銀、角、飛
			8,6,6,6,6, 8, 8,6,	// 玉、と、…
		};

		for (Color c : COLOR)
			for (PieceType pt = PAWN ; pt < PIECE_TYPE_NB ; ++pt )
			{
				Piece pc = make_piece(c, pt);
				Bitboard bb0 = attacks_bb(pc, SQ_55, Bitboard(ZERO));
				int p0 = bb0.popcount();
				Bitboard bb1 = attacks_bb(pc, SQ_55, Bitboard(1));
				int p1 = bb1.popcount();
				bool ok0 = (p0 == p0_table[(int)pt]);
				if (!ok0)
				{
					std::cout << "Effect " << pc  << "(" << pretty(pc) << ")" << " on SQ_55 in Bitboard(ZERO) , popcount = " << p0 << std::endl;
					std::cout << bb0 << std::endl;
				}
				bool ok1 = (p1 == p1_table[(int)pt]);
				if (!ok1)
				{
					std::cout << "Effect " << pc  << "(" << pretty(pc) << ")" << " on SQ_55 in Bitboard(1) , popcount = " << p1 << std::endl;
					std::cout << bb1 << std::endl;
				}
				all_ok &= ok0 & ok1;
			}
		tester.test("attacks_bb", all_ok);
	}

    {
        // 表の生成方法に依存せず、8方向へ歩いてStockfish互換の端点仕様を検証する。
        bool inclusiveOk = true, exclusiveOk = true, sentinelOk = true, lineOk = true;
        for (Square from : SQ)
            for (Square to : SQ)
            {
                Bitboard interior(ZERO);
                for (int df = -1; df <= 1; ++df)
                    for (int dr = -1; dr <= 1; ++dr)
                    {
                        if (df == 0 && dr == 0)
                            continue;
                        Bitboard ray(ZERO);
                        int f = int(file_of(from)) + df, r = int(rank_of(from)) + dr;
                        while (0 <= f && f < FILE_NB && 0 <= r && r < RANK_NB)
                        {
                            const Square sq = File(f) | Rank(r);
                            if (sq == to)
                            {
                                interior = ray;
                                // 両側の盤端まで歩き、方向から求めた直線の全升と照合する。
                                Bitboard line = square_bb(from);
                                for (int sign : {-1, 1})
                                {
                                    int lf = int(file_of(from)) + sign * df;
                                    int lr = int(rank_of(from)) + sign * dr;
                                    while (0 <= lf && lf < FILE_NB && 0 <= lr && lr < RANK_NB)
                                    {
                                        line |= File(lf) | Rank(lr);
                                        lf += sign * df;
                                        lr += sign * dr;
                                    }
                                }
                                lineOk &= line_bb(from, to) == line;
                                break;
                            }
                            ray |= sq;
                            f += df;
                            r += dr;
                        }
                    }
                inclusiveOk &= between_bb(from, to) == (interior | to);
                exclusiveOk &= between_exclusive_bb(from, to) == interior;
            }
        for (Square sq : SQ)
            sentinelOk &= !between_exclusive_bb(sq, SQ_NB)
                       && !between_exclusive_bb(SQ_NB, sq);
        sentinelOk &= !between_exclusive_bb(SQ_NB, SQ_NB);
        tester.test("line_bb matches geometry for all aligned square pairs", lineOk);
        tester.test("between_bb includes destination for all 81 x 81 pairs", inclusiveOk);
        tester.test("between_exclusive_bb excludes both endpoints", exclusiveOk);
        tester.test("between_exclusive_bb accepts absent king squares", sentinelOk);
    }

    {
        // 同じ半直線上にあるかを座標で検証する。玉を挟む場合・同一升も含める。
        auto sign = [](int v) { return (v > 0) - (v < 0); };
        bool alignedOk = true;
        for (Square king : SQ)
            for (Square from : SQ)
                for (Square to : SQ)
                {
                    int df = int(file_of(from)) - int(file_of(king));
                    int dr = int(rank_of(from)) - int(rank_of(king));
                    int tf = int(file_of(to)) - int(file_of(king));
                    int tr = int(rank_of(to)) - int(rank_of(king));
                    bool fromRay = (df || dr) && (!df || !dr || std::abs(df) == std::abs(dr));
                    bool toRay = (tf || tr) && (!tf || !tr || std::abs(tf) == std::abs(tr));
                    bool expected = fromRay && toRay && sign(df) == sign(tf) && sign(dr) == sign(tr);
                    alignedOk &= aligned(from, to, king) == expected;
                }
        tester.test("aligned matches geometry for all 81 x 81 x 81 triples", alignedOk);

        // 玉とsniperの間にあり得る全占有パターンを列挙し、merge後の1枚判定を検証する。
        bool blockerCountOk = true;
        for (Square from : SQ)
            for (Square to : SQ)
            {
                Bitboard interior = between_exclusive_bb(from, to);
                Square squares[7];
                int count = 0;
                while (interior)
                    squares[count++] = interior.pop_lsb();
                for (int subset = 0; subset < (1 << count); ++subset)
                {
                    Bitboard b(ZERO);
                    for (int i = 0; i < count; ++i)
                        if (subset & (1 << i))
                            b |= squares[i];
                    blockerCountOk &= !b.cross_over()
                                   && (POPCNT64(b.merge()) == 1) == (b.popcount() == 1);
                }
            }
        tester.test("single blocker count for all between-square occupancy subsets", blockerCountOk);

        // mergeの前提を満たす全1枚・2枚配置と空集合で、複数bit判定を検証する。
        bool multipleBitsOk = !Bitboard(ZERO).more_than_one();
        for (Square from : SQ)
            for (Square to : SQ)
            {
                const Bitboard b = square_bb(from) | to;
                if (!b.cross_over())
                    multipleBitsOk &= b.more_than_one() == (from != to);
            }
        tester.test("more_than_one for empty, single and paired squares", multipleBitsOk);
    }

	{
		// 方向利き

		bool all_ok = true;
		Bitboard occ = square_bb(SQ_77);
		Bitboard zero(ZERO);
		all_ok &= rayEffect<Effect8::DIRECT_LD>(SQ_55, occ) == between_exclusive_bb(SQ_55, SQ_88);
		all_ok &= rayEffect<Effect8::DIRECT_LD>(SQ_55, zero) == QUGIY_STEP_EFFECT[Effect8::DIRECT_LD - 2][SQ_55];

		Bitboard occ2 = square_bb(SQ_33);
		all_ok &= rayEffect<Effect8::DIRECT_RU>(SQ_55, occ2) == between_exclusive_bb(SQ_55, SQ_22);

		tester.test("rayEffect", all_ok);
	}

	{
		// SSE unpack

		const Bitboard bb_0000(0, 0);
		const Bitboard bb_ff00((u64)0, (u64)-1LL); // Bitboard(low64,high64)と書くようになっている。
		const Bitboard bb_00ff((u64)-1LL, (u64)0);
		const Bitboard bb_ffff((u64)-1LL, (u64)-1LL);

		bool all_ok = true;
		Bitboard hi_out, lo_out;

		Bitboard::unpack(bb_ffff, bb_0000, hi_out, lo_out);

		all_ok &= hi_out == bb_ff00;
		all_ok &= lo_out == bb_ff00;

		Bitboard::unpack(bb_ff00, bb_ff00, hi_out, lo_out);

		all_ok &= hi_out == bb_ffff;
		all_ok &= lo_out == bb_0000;

		Bitboard::unpack(bb_ff00, bb_00ff, hi_out, lo_out);

		all_ok &= hi_out == bb_ff00;
		all_ok &= lo_out == bb_00ff;

		tester.test("unpack", all_ok );
	}

	{
		// Bitboard::decrement() method

		const Bitboard all_bb((u64)-1LL, (u64)-1LL);
		const Bitboard all_bb_minus_one((u64)-2LL, (u64)-2LL);
		const Bitboard zero_bb(0, 0);

		bool all_ok = true;
		Bitboard hi_out, lo_out;

		// これなら桁借りは生じない。
		Bitboard::decrement(zero_bb, all_bb, hi_out, lo_out);

		all_ok &= hi_out == zero_bb;
		all_ok &= lo_out == all_bb_minus_one;

		// これは桁借りが生じる。
		Bitboard::decrement(all_bb, zero_bb, hi_out, lo_out);

		all_ok &= hi_out == all_bb_minus_one;
		all_ok &= lo_out == all_bb;

		tester.test("decrement(static function)", all_ok );
	}
	{
		const Bitboard zero_bb(0, 0);
		const Bitboard minus_one((u64)-1LL, (u64)-1LL);
		const Bitboard one_bb(1, 0);
		bool all_ok = true;

		all_ok &= zero_bb.decrement() == minus_one;
		all_ok &= one_bb.decrement()  == zero_bb;

		tester.test("decrement(method)", all_ok);
	}
	{
		// pawn_attacks_bbのテスト
		tester.test("pawn_attacks_bb<BLACK>",pawn_attacks_bb<BLACK>(Rank7BB) == Rank6BB);
		tester.test("pawn_attacks_bb<WHITE>",pawn_attacks_bb<WHITE>(Rank7BB) == Rank8BB);

		tester.test("attacks_bb(B_KNIGHT)",attacks_bb(B_KNIGHT, SQ_77) == (square_bb(SQ_85) | square_bb(SQ_65)));
		tester.test("attacks_bb(W_KNIGHT)",attacks_bb(W_KNIGHT, SQ_77) == (square_bb(SQ_89) | square_bb(SQ_69)));
	}
	{
		bool all_ok = true;
		Bitboard bb;

		bb = square_bb(SQ_22) | square_bb(SQ_77);
		all_ok &= least_significant_square_bb(bb) == square_bb(SQ_22);
		bb = square_bb(SQ_99) | square_bb(SQ_87);
		all_ok &= least_significant_square_bb(bb) == square_bb(SQ_87);

		tester.test("least_significant_square_bb",all_ok);
	}
}

namespace Attacks {

#if defined(ENABLE_TEST_CMD)
// Verify attacks by walking board coordinates, independently of sliding-attack masks.
// 長い利きのマスクに依存せず、盤上を1升ずつ進む実装と利きを照合する。
void test_sliding_attacks(Test::UnitTester& tester) {
    auto section = tester.section("Sliding attacks");
    enum Axis { FileAxis, RankAxis, Diagonal, AntiDiagonal };
    const auto ray = [](Square sq, int df, int dr, const Bitboard& occupied) {
        Bitboard result(ZERO);
        int f = int(file_of(sq)) + df, r = int(rank_of(sq)) + dr;
        for (; 0 <= f && f < 9 && 0 <= r && r < 9; f += df, r += dr)
        {
            const Square to = YaneuraOu::File(f) | YaneuraOu::Rank(r);
            result |= square_bb(to);
            if (occupied.test(to)) break;
        }
        return result;
    };
    constexpr int df[4] = {0, 1, 1, 1}, dr[4] = {1, 0, 1, -1};
    constexpr int rdf[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    constexpr int rdr[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    const auto reference = [&](Square sq, int axis, const Bitboard& occupied) {
        return ray(sq, df[axis], dr[axis], occupied)
             | ray(sq, -df[axis], -dr[axis], occupied);
    };
    PRNG random(20261123);
    u64 cases = 0;
    for (Square sq : SQ)
        for (int axis = 0; axis < 4; ++axis)
        {
            const Bitboard relevant = reference(sq, axis, Bitboard(ZERO));
            std::vector<Square> squares;
            relevant.foreach([&](Square to) { squares.push_back(to); });
            for (unsigned pattern = 0; pattern < (1u << squares.size()); ++pattern)
            {
                // Include noise off the line and in unused bits; vary the source independently.
                // 線の外や未使用bitにもノイズを置き、移動元の占有も独立に切り替える。
                Bitboard occupied = relevant.andnot(Bitboard(random.rand<u64>(), random.rand<u64>()));
                occupied = square_bb(sq).andnot(occupied);
                for (usize i = 0; i < squares.size(); ++i)
                    if (pattern & (1u << i)) occupied |= square_bb(squares[i]);
                for (int sourceOccupied = 0; sourceOccupied < 2; ++sourceOccupied)
                {
                    if (sourceOccupied) occupied |= square_bb(sq);
                    const auto fileAttack = reference(sq, FileAxis, occupied);
                    const auto rankAttack = reference(sq, RankAxis, occupied);
                    const auto bishopAttack = reference(sq, Diagonal, occupied)
                                            | reference(sq, AntiDiagonal, occupied);
                    const auto [bishopAttacks, rookAttacks] = both_attacks_bb(sq, occupied);
                    bool ok = bishopAttacks == bishopAttack
                           && rookAttacks == (fileAttack | rankAttack)
                           && bishopEffect(sq, occupied) == bishopAttack
                           && rookEffect(sq, occupied) == (fileAttack | rankAttack)
                           && rookFileEffect(sq, occupied) == fileAttack
                           && rookRankEffect(sq, occupied) == rankAttack
                           && lanceEffect<BLACK>(sq, occupied) == ray(sq, 0, -1, occupied)
                           && lanceEffect<WHITE>(sq, occupied) == ray(sq, 0, 1, occupied);
                    for (int d = 0; d < 8; ++d)
                        ok &= directEffect(sq, Effect8::Direct(d), occupied)
                           == ray(sq, rdf[d], rdr[d], occupied);
                    if (!ok)
                    {
                        std::cout << "Sliding attack mismatch: square=" << int(sq) << " axis=" << axis
                                  << " pattern=" << pattern << " source=" << sourceOccupied << '\n';
                        tester.test("exhaustive line occupancy", false);
                        return;
                    }
                    ++cases;
                }
            }
        }
    std::cout << "Sliding attacks checked " << cases << " occupancy cases" << std::endl;
    tester.test("exhaustive line occupancy, SIMD and directional rays", true);
    bool sentinel = true;
    for (Bitboard occupied : {Bitboard(ZERO), Bitboard(1), Bitboard(~u64(0), ~u64(0))})
    {
        const auto [bishopAttacks, rookAttacks] = both_attacks_bb(SQ_NB, occupied);
        sentinel &= !bishopAttacks && !rookAttacks
                 && !rookEffect(SQ_NB, occupied) && !bishopEffect(SQ_NB, occupied)
                 && !lanceEffect<BLACK>(SQ_NB, occupied) && !lanceEffect<WHITE>(SQ_NB, occupied);
        for (int d = 0; d < 8; ++d)
            sentinel &= !directEffect(SQ_NB, Effect8::Direct(d), occupied);
    }
    tester.test("SQ_NB sentinel", sentinel);
}
#endif

} // namespace Attacks

} // namespace YaneuraOu;
