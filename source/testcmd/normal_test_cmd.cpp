#include "../config.h"

#if defined(ENABLE_TEST_CMD)

// ----------------------------------
//      通常のtestコマンド
// ----------------------------------

#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include "../attacks.h"
#include "../position.h"
#include "../usi.h"
#include "../thread.h"
#include "../search.h"
#include "../movegen.h"
#include "../evaluate.h"
#include "../extra/sfen_packer.h"
#include "unit_test.h"
#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
#include "../nnue/nnue_test_command.h"
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

namespace YaneuraOu {
namespace {

	// "test genmoves" : 指し手生成テストコマンド
	// positionコマンドで設定されている現在の局面から。
	void gen_moves(IEngine& engine, std::istringstream& is)
	{
		auto& pos = engine.get_position();

		// 試行回数
		int64_t loop = 30000000;

		std::string token;
		while (is >> token)
		{
			if (token == "loop")
				is >> loop;
		}

		//	pos.set("l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w GR5pnsg 1");

		auto start = now();
		std::cout << "Generate Moves Test : " << std::endl
				  << "  loop = " << loop << std::endl;

		for (int i = 0; i < loop; ++i)
		{
			if (pos.checkers())
				MoveList<EVASIONS> ml(pos);
			else
				MoveList<NON_EVASIONS> ml(pos);
		}

		auto end = now();

		std::cout << "..done." << std::endl;

		// 局面と生成された指し手を出力しておく。
		std::cout << pos;

		if (pos.checkers())
			for (auto m : MoveList<EVASIONS>(pos))
				std::cout << Move(m) << ' ';
		else
			for (auto m : MoveList<NON_EVASIONS>(pos))
				std::cout << Move(m) << ' ';

		std::cout << std::endl << (1000 * loop / (end - start)) << " times per second." << std::endl;
	}

#if defined(YANEURAOU_ENGINE)
	// "test eval_accuracy <psv_path>" : 検証用 PSV ファイルに対し evaluate() を
	// 呼び、決着のついた局面 (= W/L) のみを対象に sign 一致率を計算する。
	//
	// 慣例:
	//   pred  = (evaluate(pos) >= 0)        側面から見て勝ち予測
	//   truth = (game_result   >  0)        STM が勝った
	//   match = (pred == truth)            game_result == 0 (引き分け) は両側から除外
	//
	// 引き分け除外の理由: dlshogi の旧 binary_accuracy は draw を win 側にバケット
	// していたが、dlshogi 作者が実際に検証に使っている局面集には引き分けが含まれて
	// いない。draw を含めると「model_output ≈ 0 を出すモデル」が draw + win に対し
	// 機械的に正解扱いされる構造的バイアス (= --scale を小さくして 0 に寄せると
	// 単調に accuracy が上がる現象の一因) を持つため、これを排し W vs L の純粋な
	// 符号一致率を測る。BulletOu 側の test_value_accuracy も同じ定義に揃えてある。
	//
	// YANEURAOU_ENGINE ガード: このコマンドは「engine.evaluate() が局面ごとに
	// 意味のある Value を返す」ことに依存する。これを満たすのは YaneuraOuEngine
	// を継承する NNUE / KPPT / KPP_KKPT / Material 系のみ (= YANEURAOU_ENGINE が
	// 定義される構成)。ふかうら王 (Deep)、tanuki/yaneuraou-mate、user-engine は
	// Engine::evaluate() の基底実装 (VALUE_NONE を返す) のままで accuracy 算出が
	// 無意味なため除外する。
	void eval_accuracy(IEngine& engine, std::istringstream& is)
	{
		std::string psv_path;
		is >> psv_path;

		if (psv_path.empty())
		{
			std::cout << "Error: usage: test eval_accuracy <psv_path>" << std::endl;
			return;
		}

		std::ifstream f(psv_path, std::ios::binary);
		if (!f)
		{
			std::cout << "Error: cannot open " << psv_path << std::endl;
			return;
		}

		// PsvRecord 固定長 (40 byte)。size が割り切れない = corrupted/truncated。
		f.seekg(0, std::ios::end);
		auto file_size = (uint64_t)f.tellg();
		f.seekg(0, std::ios::beg);
		if (file_size % sizeof(PsvRecord) != 0)
		{
			std::cout << "Error: file size " << file_size
					  << " is not a multiple of " << sizeof(PsvRecord)
					  << " byte (PsvRecord size) — possibly corrupted/truncated"
					  << std::endl;
			return;
		}
		const uint64_t total_records = file_size / sizeof(PsvRecord);

		std::cout << "test eval_accuracy: " << psv_path << std::endl
				  << "  records = " << total_records << std::endl;

		// 初期化済みなら、isreadyが局面を初期化する前に履歴ごと保存する。
		engine.wait_for_search_finished();
		auto savedPosition = std::make_unique<Position>();
		const auto* threads = engine.get_threads();
		const bool wasReady = threads && !threads->empty();
		const auto savedHistory = wasReady ? engine.position_history_as_usi() : std::nullopt;
		if (wasReady)
			savedPosition->copy_from(engine.get_position());

		// USIのisreadyと同じ順序で設定ファイルと評価関数を読み込む。
		engine.read_option_files();
		engine.isready();

		auto& pos = engine.get_position();
		if (!wasReady)
			savedPosition->copy_from(pos);


		uint64_t compared = 0;
		uint64_t sign_match = 0;
		uint64_t drawn = 0;
		uint64_t skipped = 0;

		auto start_time = now();
		auto last_report = start_time;

		PsvRecord rec;
		while (f.read(reinterpret_cast<char*>(&rec), sizeof(PsvRecord)))
		{
			if (pos.set_from_packed_sfen(rec.sfen, false, rec.gamePly))
			{
				skipped++;
				continue;
			}

			// 引き分けは accuracy 算出から除外。位置数のカウントだけ別途行う。
			if (rec.game_result == 0)
			{
				drawn++;
				continue;
			}

			// YaneuraOuEngine::evaluate()で現在の局面を探索外として評価する。
			// NNUE/SFNNは独立したAccumulatorStateを作り、盤面から累積値を再構築する。
			// KPPT/KPP_KKPTも局面から全計算する。評価関数は上のisready()で読み込み済み。
			Value v = engine.evaluate();
			if (v == VALUE_NONE)
			{
				skipped++;
				continue;
			}

			bool pred  = v >= VALUE_ZERO;
			bool truth = rec.game_result > 0;
			if (pred == truth) sign_match++;
			compared++;

			// 5 秒ごとに進捗
			auto cur = now();
			if (cur - last_report >= 5000)
			{
				last_report = cur;
				double pct = (total_records > 0)
					? 100.0 * (double)compared / (double)total_records
					: 0.0;
				std::cout << "  processed " << compared << " / " << total_records
						  << " (" << std::fixed << std::setprecision(1) << pct
						  << "%)" << std::endl;
			}
		}
		// isreadyで初期化された開始局面と手順を、検証前のものに戻す。
		if (savedHistory)
		{
			std::istringstream input(*savedHistory);
			std::string command;
			input >> command; // "position"
			if (auto error = USIEngine::set_position(engine, input))
				std::cout << "Error: cannot restore position history: " << error->what() << std::endl;
		}

		// 千日手判定に必要な状態も含め、検証前のPositionをそのまま戻す。
		pos.copy_from(*savedPosition);

		auto elapsed_ms = now() - start_time;
		double accuracy = (compared > 0)
			? (double)sign_match / (double)compared
			: 0.0;

		std::cout << "----" << std::endl;
		std::cout << "test eval_accuracy result:" << std::endl;
		std::cout << "  decisive   = " << compared
				  << " (skipped " << skipped << " invalid or unevaluable records)" << std::endl;
		std::cout << "  accuracy   = " << std::fixed << std::setprecision(4)
				  << (accuracy * 100.0) << "% (" << sign_match << "/" << compared
				  << " matches; W vs L sign agreement)" << std::endl;
		std::cout << "  drawn      = " << drawn
				  << " (excluded from accuracy)" << std::endl;
		std::cout << "  elapsed    = " << elapsed_ms << " ms ("
				  << (elapsed_ms > 0
					  ? ((compared + drawn) * 1000) / (uint64_t)elapsed_ms
					  : 0)
				  << " positions/sec)" << std::endl;
	}
#endif // defined(YANEURAOU_ENGINE)
} // namespace

// ----------------------------------
//      "test" command Decorator
// ----------------------------------

namespace Test
{
	// 通常のテストコマンド。コマンドを処理した時 trueが返る。
	bool normal_test_cmd(IEngine& engine , std::istringstream& is, const std::string& token)
	{
		if (token == "genmoves")              gen_moves(engine, is);       // 現在の局面に対して指し手生成のテストを行う。
#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
		else if (token == "nn")              Eval::NNUE::TestCommand(engine, is);
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)
        else if (token == "sliding") {
            UnitTester tester;
            Attacks::test_sliding_attacks(tester);
        }
#if defined(YANEURAOU_ENGINE)
		else if (token == "eval_accuracy")    eval_accuracy(engine, is);   // PSV に対し evaluate() の sign 一致率を測る。
#endif
		else return false;									               // どのコマンドも処理することがなかった
			
		// いずれかのコマンドを処理した。
		return true;
	}

} // namespace Test

} // namespace YaneuraOu

#endif // defined(ENABLE_TEST_CMD)
