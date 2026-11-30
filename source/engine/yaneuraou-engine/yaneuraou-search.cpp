#include "../../config.h"

#if defined(YANEURAOU_ENGINE)

// -----------------------
//  やねうら王 標準探索部
// -----------------------

// 計測資料置き場 : https://github.com/yaneurao/YaneuraOu/wiki/%E6%8E%A2%E7%B4%A2%E9%83%A8%E3%81%AE%E8%A8%88%E6%B8%AC%E8%B3%87%E6%96%99

// -----------------------
//   includes
//   インクルード
// -----------------------

#include "../../search.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <ratio>
#include <string>
#include <utility>

#include "../../bitboard.h"
#include "../../evaluate.h"
#include "../../history.h"
#include "../../misc.h"
#include "../../movegen.h"
#include "../../movepick.h"
#include "../../nnue/network.h"
#include "../../nnue/nnue_accumulator.h"
#include "../../position.h"
#if STOCKFISH
#include "../../syzygy/tbprobe.h"
#endif
#include "../../thread.h"
#include "../../timeman.h"
#include "../../tt.h"
#include "../../types.h"
#include "../../usi.h"
#include "../../usioption.h"

#if !STOCKFISH
// やねうら王独自の処理で使用する標準ヘッダー。
#include <cstring>  // memset()
#include <fstream>
#include <iomanip>
#include <sstream>

#include "yaneuraou-search.h"
#include "../../book/book.h"
#include "../../extra/tools.h"
#include "../../extra/sfen_packer.h"
#include "../../mate/mate.h"

namespace YaneuraOu {

using namespace Search;
using namespace Eval;  // Eval::PieceValue

// -------------------
// 🌈 やねうら王独自追加
// -------------------

// 🌈 tune.pyによって自動的にTUNEする変数宣言がここ以下に追加される。
// 📝 tune.pyとは、パラメーター自動調整フレームワークのスクリプトである。
//     https://github.com/yaneurao/YaneuraOu-ScriptCollection/tree/main/SPSA
//                            %%TUNE_DECLARATION%%


SearchOptions::SearchOptions() {
    max_moves_to_draw        = 100000;
    pv_interval              = 300;
    consideration_mode       = false;
    output_fail_lh_pv        = true;
    generate_all_legal_moves = false;
    enteringKingRule         = EKR_27_POINT;
    lastPvInfoTime           = 0;
    computed_pv_interval     = 0;
}

// この構造体メンバーに対応するエンジンオプションを生やす
void SearchOptions::add_options(OptionsMap& options) {
    // 引き分けまでの最大手数。256手ルールのときに256を設定すると良い。0なら無制限。
    /*
		📓 0が設定されていたら、引き分けなしだから100000が代入されることになっている。
		    (残り手数を計算する時に桁あふれすると良くないのでint_maxにはしていない)

			初手(76歩とか)が1手目である。
			1手目を指す前の局面はPosition::game_ply() == 1である。

			そして256手指された時点(257手目の局面で指す権利があること。
			サーバーから257手目の局面はやってこないものとする)で引き分けだとしたら
			257手目(を指す前の局面)は、game_ply() == 257である。
			これが、引き分け扱いということになる。

			pos.game_ply() > max_moves_to_draw
		　	で(かつ、詰みでなければ)引き分けということになる。

			この引き分けの扱いについては、以下の記事が詳しい。
			多くの将棋ソフトで256手ルールの実装がバグっている件
			https://yaneuraou.yaneu.com/2021/01/13/incorrectly-implemented-the-256-moves-rule/

	*/
    options.add("MaxMovesToDraw", Option(0, 0, 100000, [&](const Option& o) {
                    // これ0の時、何らか設定しておかないと探索部でこの手数を超えた時に
                    // 引き分け扱いにしてしまうので、無限大みたいな定数の設定が必要。
                    max_moves_to_draw = int(o);
                    if (max_moves_to_draw == 0)
                        max_moves_to_draw = 100000;
                    return std::nullopt;
                }));

    //  PVの出力の抑制のために前回出力時間からの間隔を指定できる。
    options.add("PvInterval", Option(300, 0, 100000000, [&](const Option& o) {
                    pv_interval = s64(o);
                    return std::nullopt;
                }));

    // 検討モード用のPVを出力するモード
    options.add("ConsiderationMode", Option(false, [&](const Option& o) {
                    consideration_mode = o;
                    return std::nullopt;
                }));

    // fail low/highのときにPVを出力するかどうか。
    options.add("OutputFailLHPV", Option(true, [&](const Option& o) {
                    output_fail_lh_pv = o;
                    return std::nullopt;
                }));

    // すべての合法手を生成するのか
    options.add("GenerateAllLegalMoves", Option(false, [&](const Option& o) {
                    generate_all_legal_moves = o;
                    return std::nullopt;
                }));

    // 入玉ルール
    options.add("EnteringKingRule",
                Option(EKR_STRINGS, EKR_STRINGS[EKR_27_POINT], [&](const Option& o) {
                    enteringKingRule = to_entering_king_rule(o);
                    return std::nullopt;
                }));
}


void SearchManager::pre_start_searching(YaneuraOuWorker& worker) {
    // 🤔 StockfishのThreadPool::start_thinking()にあった以下の初期化をこちらに移動させた。

    stopOnPonderhit /* = stop */ = false;
    ponder                                       = worker.limits.ponderMode;
    increaseDepth                                = true;
}

YaneuraOuEngine::YaneuraOuEngine() :
    manager(updateContext) {}

// 思考エンジンの追加オプションを設定する。
// 💡 Stockfishでは、Engine::Engine()で行っている。
void YaneuraOuEngine::add_options() {

    // Threads/NumaPolicy/USI_Hashは、設定ファイルを読み終えたisready()で反映する。
    deferResourceOptions = true;

	// 📌 基本設定(base classのadd_options()を呼び出してやる)

	Engine::add_options();

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
#if defined(NNUE_EMBEDDING_OFF)
    const char* default_eval_dir = "eval";
#else
    // メモリから読み込む。
    const char* default_eval_dir = "<internal>";
#endif // defined(NNUE_EMBEDDING_OFF)
    options.add("EvalDir", Option(default_eval_dir,
      [this, last = std::string(default_eval_dir)](const Option& o) mutable {
          const std::string dir = o;
          if (last != dir)
          {
              // 評価関数フォルダが変わったとき、次のisreadyで重みを読み直す。
              last = dir;
              networkNeedsReload = true;
          }
          return std::nullopt;
      }));
#if defined(__EMSCRIPTEN__)
    // wasmではJS側が仮想FSへ書き込んだ評価関数ファイルを指定する。
    // 同名のファイルが置き換わる場合もあるため、毎回読み直す。
    options.add("EvalFile", Option(EvalFileDefaultName, [this](const Option&) {
        networkNeedsReload = true;
        return std::nullopt;
    }));
#endif // defined(__EMSCRIPTEN__)
    // NNUEのFV_SCALEの値。
    options.add("FV_SCALE", Option(16, 1, 128, [](const Option& o) {
        Eval::NNUE::FV_SCALE = int(o);
        return std::nullopt;
    }));
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

	// 📌 この探索部が用いるオプションの追加。

/* // STOCKFISH
    options.add(  //
        "Hash", Option(16, 1, MaxHashMB, [this](const Option& o) {
            set_tt_size(o);
            return std::nullopt;
        }));
*/
	// 🌈 やねうら王では、default値を1024に変更。
    // 設定時には確保しない。Threadsなどの指定順による一時的な大容量確保を避ける。
    options.add(  //
        "USI_Hash", Option(1024, 1, MaxHashMB));

	// その局面での上位N個の候補手を調べる機能
    // ⇨　これMAX_MOVESで十分。
    options.add("MultiPV", Option(1, 1, MAX_MOVES));

    options.add("DrawValueBlack", Option(-2, -30000, 30000));
    options.add("DrawValueWhite", Option(-2, -30000, 30000));

    // 投了スコア
    options.add("ResignValue", Option(99999, 0, 99999));

	// 📌 SearchOptionsが用いるオプションの追加

	manager.search_options.add_options(options);

	// 📌 TimeManagementが用いるオプションの追加

    manager.tm.add_options(options);

	// 📌 定跡が用いるオプションの追加

    book.add_options(options);

    // 💡  以下の設定のうち、"isready"のタイミングでoptionsから値を取得するものに関しては
    //      event handlerは設定しない。

    // 引き分けを受け入れるスコア
    // 歩を100とする。例えば、この値を -100にすると引き分けの局面は評価値が -100とみなされる。

    // 千日手での引き分けを回避しやすくなるように、デフォルト値を-2。
    // ちなみに、-2にしてあるのは、
    //  int draw_value = Options["DrawValueBlack"] * PawnValue / 100; でPawnValueが100より小さいので
    // 1だと切り捨てられてしまうからである。

    // Stockfishでは"Contempt"というエンジンオプションであったが、先後の区別がつけられないし、
    // 分かりづらいので変更した。


/* // STOCKFISH
	// 弱くするために調整する。20なら手加減なし。0が最弱。
	options.add("Skill Level", Option(20, 0, 20));

	options.add("Move Overhead", Option(10, 0, 5000));

	// nodes as timeモード。
	// ミリ秒あたりのノード数を設定する。goコマンドでbtimeが、ここで設定した値に掛け算されたノード数を探索の上限とする。
	// 0を指定すればnodes as timeモードではない。
	// 例) 600knpsのPC動作をシミュレートするならば600を指定する。
	// 📝 やねうら王では、この機能、サポートしないことにする。GUIがどうせサポートしていないので…。
	options.add("nodestime", Option(0, 0, 10000));

	options.add("UCI_Chess960", Option(false));

	options.add("UCI_LimitStrength", Option(false));

	// Eloレーティングを指定して棋力調整するためのエンジンオプション。
	options.add("UCI_Elo",
		Option(Stockfish::Search::Skill::LowestElo, Stockfish::Search::Skill::LowestElo,
			Stockfish::Search::Skill::HighestElo));

	options.add("UCI_ShowWDL", Option(false));

	// 💡 Syzygyとは、終盤のTablebases関連。将棋では使えない。

	options.add(  //
		"SyzygyPath", Option("", [](const Option& o) {
			Tablebases::init(o);
			return std::nullopt;
			}));

	options.add("SyzygyProbeDepth", Option(1, 1, 100));

	options.add("Syzygy50MoveRule", Option(true));

	options.add("SyzygyProbeLimit", Option(7, 0, 7));

*/

	// 🌈 tune.pyによってここ以下に自動的にエンジンオプションが追加される。
	//                      %%TUNE_OPTIONS%%


	// もしTUNE()マクロで新たにパラメーターを追加したなら、それを反映させる。
	Tune::init(options);
}

// "isready"のタイミングでの初期化処理。
void YaneuraOuEngine::isready() {

    wait_for_search_finished();
    if (pendingNumaConfig)
    {
        hashNeedsReallocation = true;
        numaContext.set_numa_config(std::move(*pendingNumaConfig));
        pendingNumaConfig.reset();
    }

	// 🌈 やねうら王独自オプションの内容を設定などに反映させる。

#if defined(USE_CLASSIC_EVAL) || defined(EVAL_SFNN)
    // 📌 評価関数のパラメーターを読み込む。
    //     評価関数パラメーターの読み込み処理が必要。
#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
    if (networkNeedsReload)
    {
        Engine::run_heavy_job([this] { Eval::load_eval(network, options); });
        networkNeedsReload = false;
    }
#else
    Engine::run_heavy_job([] { Eval::load_eval(); });
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

    // 初期化タイミングがなかったので、
    // このタイミングで平手の局面に初期化しておく。
    // 💡 これをしておかないとデバッグの時に、"isready"のあと
    //     "position"コマンドを送信しないと局面が不正で落ちて面倒。
    pos.set(StartSFEN);
#endif

	// 📌 基本設定(base classのisready()を呼び出してやる)
	//Engine::isready();
	// 🤔 ttのclearに先立ち、ThreadPoolがスレッドを用意してくれていないといけない。

	// エンジン設定のスレッド数を反映させる。
    resize_threads();

	// 置換表のclear
	tt.clear(threads);

	// StockfishのThreadPool::clear()にあったコード。
	clear();

	// 定跡の読み込み
    book.read_book();

	// 🌈 tune.pyによってここ以下に自動的にエンジンオプションが追加される。
    //                      %%TUNE_ISREADY%%


    sync_cout << "readyok" << sync_endl;
}

// StockfishのThreadPool::clear()にあったもの。
// 📝 isready()から呼び出される。対局開始時に実行される。
void YaneuraOuEngine::clear()
{
    // 🤔 以下の初期化は、StockfishのThreadPool::clear()にあったもの。
    //     やねうら王では、これはEngine派生classで行う。

    // These two affect the time taken on the first move of a game:
    // これら2つは、ゲームの最初の手にかかる時間に影響する。

    main_manager()->bestPreviousAverageScore = VALUE_INFINITE;
    main_manager()->previousTimeReduction    = 0.85;

    main_manager()->callsCnt          = 0;
    main_manager()->bestPreviousScore = VALUE_INFINITE;
/* // STOCKFISH
    main_manager()->originalTimeAdjust = -1;
*/
    main_manager()->lastGamePly = 0;
    main_manager()->tm.clear();
}


// 🌈 "ponderhit"に対する処理。
void YaneuraOuEngine::set_ponderhit(bool b) {

	// 📝 ponderhitしたので、やねうら王では、
    //     現在時刻をtimer classに保存しておく必要がある。
	// 💡 ponderフラグを変更する前にこちらを先に実行しないと
	//     ponderフラグを見てponderhitTimeを参照して間違った計算をしてしまう。
    manager.tm.ponderhitTime = now();

	manager.ponder           = b;
}

// スレッド数を反映させる関数
void YaneuraOuEngine::resize_threads() {
    // 💡 Engine::resize_threads()を参考に書く。

    // 📌 探索の終了を待つ
    threads.wait_for_search_finished();

    hashNeedsReallocation |= threads.size() != usize(options["Threads"]);

    // Reductions lookup table indexed by depth or move number.
    // 深さまたは指し手番号を添字にするreductionsの参照表。
    // 全Workerで1つの表を共有する。SPSAの係数変更を反映するため、
    // 探索終了を待ってからWorker生成前に再構築する。別Engineの表とは共有しない。
    for (usize i = 1; i < reductions.size(); ++i)
        reductions[i] = int(2872 / 128.0 * std::log(i));


    // 📌 スレッド数のリサイズ

    auto worker_factory = [&](SharedState& sharedState, const ThreadIds& ids)
	{

		auto p = make_unique_large_page<Search::YaneuraOuWorker>(
			// Workerのコンストラクタが渡して欲しいもの。
			sharedState,
			ids,
			// 追加でYaneuraOuEngineからもらいたいもの
			*this
		);

		return LargePagePtr<Worker>(p.release());  // Worker* に upcast
    };

    threads.set(numaContext.get_numa_config(), {options, threads, tt, sharedHists, network},
                updateContext , options["Threads"], worker_factory);

	// 置換表の割り当て
	set_tt_size(options["USI_Hash"]);
 
    // 📌 NUMAの設定

    // スレッドの用いる評価関数パラメーターが正しいNUMAに属するようにする
    threads.ensure_network_replicated();
}

// 置換表の割り当て
void YaneuraOuEngine::set_tt_size(usize mb){
	wait_for_search_finished();
	tt.resize(mb, threads, hashNeedsReallocation);
    hashNeedsReallocation = false;
}

// 置換表の使用率を返す。
// 🌈 やねうら王では派生class側でget_hashfull()を実装する。
int YaneuraOuEngine::get_hashfull(int maxAge) const
{
	return tt.hashfull(maxAge);
}

// 🌈 qsearch_csvコマンド用。(教師データをqsearchのpv leafに置換するコマンド)

namespace {

constexpr size_t QSEARCH_PSV_CHUNK_RECORDS = 65536;

struct QSearchPsvStats {
    u64 records       = 0;
    u64 replaced      = 0;
    u64 decodeErrors  = 0;
    u64 illegalPv     = 0;
    u64 maxLeafPly    = 0;

    void merge(const QSearchPsvStats& rhs) {
        records      += rhs.records;
        replaced     += rhs.replaced;
        decodeErrors += rhs.decodeErrors;
        illegalPv    += rhs.illegalPv;
        maxLeafPly    = std::max(maxLeafPly, rhs.maxLeafPly);
    }
};

// PsvRecord 1件に対して qsearch<PV>() を実行し、
// 得られたPVを実際に進めたleaf nodeの局面でrecord.sfenを置換する。
// score/game_resultはPSVの規約に合わせて、leaf側の手番視点になるよう必要なら符号反転する。
bool qsearch_psv_record(YaneuraOuWorker& worker, PsvRecord& record, QSearchPsvStats& stats) {
    ++stats.records;

    Position  pos;


    if (pos.set_from_packed_sfen(record.sfen, false, record.gamePly))
    {
        ++stats.decodeErrors;
        return false;
    }

    PVMoves pv;
    worker.qsearch_pv(pos, pv);

    if (pv.empty())
        return true;

    size_t                 leafPly = 0;

    for (Move move : pv)
    {
        if (!move.is_ok() || !(pos.pseudo_legal_s<true>(move) && pos.legal(move)))
        {
            ++stats.illegalPv;
            return false;
        }

        pos.do_move(move);
        ++leafPly;
    }

    pos.sfen_pack(record.sfen);

    const int gamePly = pos.game_ply();
    record.gamePly =
      static_cast<u16>(std::min(gamePly, int((std::numeric_limits<u16>::max)())));

    // PsvRecordのscore/game_resultは手番側視点なので、
    // leafまで奇数手進んだ場合は視点を反転する。
    if (leafPly & 1)
    {
        record.score = record.score == (std::numeric_limits<s16>::min)()
                       ? (std::numeric_limits<s16>::max)()
                       : s16(-record.score);
        record.game_result = s8(-record.game_result);
    }

    // root局面用のbest moveはleaf局面では通常合法でない。
    record.move = Move16::none().to_u16();

    ++stats.replaced;
    stats.maxLeafPly = std::max<u64>(stats.maxLeafPly, leafPly);
    return true;
}

} // namespace

// USI拡張コマンド "qsearch_psv input.psv output.psv [workers]" の実体。
// .psv(PsvRecord列)をchunk単位で読み込み、各レコードの局面を
// qsearchのPV leaf nodeに置換して、同じPSV形式でoutputPathへ書き出す。
// qsearch自体を並列化するのではなく、独立したPSVレコードを既存の探索workerへ分配する。
bool YaneuraOuEngine::qsearch_psv(const std::string& inputPath,
                                  const std::string& outputPath,
                                  size_t             workerCount,
                                  std::string&       message) {

    if (inputPath.empty() || outputPath.empty())
    {
        message = "usage: qsearch_psv input.psv output.psv [workers]";
        return false;
    }

    if (inputPath == outputPath)
    {
        message = "input and output path must be different.";
        return false;
    }

    wait_for_search_finished();

    if (threads.empty())
        resize_threads();

    if (threads.empty())
    {
        message = "no search worker is available.";
        return false;
    }

    if (workerCount == 0)
        workerCount = threads.num_threads();
    else if (workerCount > threads.num_threads())
    {
        message = "requested workers exceed current Threads option.";
        return false;
    }

    std::ifstream input(inputPath, std::ios::binary);
    if (!input)
    {
        message = "failed to open input file: " + inputPath;
        return false;
    }

    std::ofstream output(outputPath, std::ios::binary);
    if (!output)
    {
        message = "failed to open output file: " + outputPath;
        return false;
    }

    std::vector<PsvRecord> records(QSEARCH_PSV_CHUNK_RECORDS);
    QSearchPsvStats                 total;
    u64                             nextProgress = 1000000;

    const auto recordBytes = std::streamsize(sizeof(PsvRecord));
    const auto chunkBytes  = std::streamsize(records.size() * sizeof(PsvRecord));

    while (true)
    {
        input.read(reinterpret_cast<char*>(records.data()), chunkBytes);
        const std::streamsize bytesRead = input.gcount();

        if (bytesRead == 0)
            break;

        if ((bytesRead % recordBytes) != 0)
        {
            message = "truncated psv record at end of input.";
            return false;
        }

        const size_t count = size_t(bytesRead / recordBytes);

        std::atomic<size_t>         nextRecord(0);
        std::vector<QSearchPsvStats> localStats(workerCount);

        for (size_t threadId = 0; threadId < workerCount; ++threadId)
        {
            threads.run_on_thread(threadId, [&, threadId]() {
                auto* worker =
                  static_cast<YaneuraOuWorker*>(threads.at(threadId).worker.get());

                while (true)
                {
                    const size_t index = nextRecord.fetch_add(1, std::memory_order_relaxed);
                    if (index >= count)
                        break;

                    qsearch_psv_record(*worker, records[index], localStats[threadId]);
                }
            });
        }

        for (size_t threadId = 0; threadId < workerCount; ++threadId)
            threads.wait_on_thread(threadId);

        for (const auto& stats : localStats)
            total.merge(stats);

        output.write(reinterpret_cast<const char*>(records.data()), bytesRead);
        if (!output)
        {
            message = "failed to write output file: " + outputPath;
            return false;
        }

        if (total.records >= nextProgress)
        {
            sync_cout << "info string qsearch_psv processed " << total.records << " records"
                      << sync_endl;
            nextProgress += 1000000;
        }
    }

    if (input.bad())
    {
        message = "failed to read input file: " + inputPath;
        return false;
    }

    std::ostringstream ss;
    ss << "qsearch_psv done: records=" << total.records
       << " replaced=" << total.replaced
       << " decode_errors=" << total.decodeErrors
       << " illegal_pv=" << total.illegalPv
       << " max_leaf_ply=" << total.maxLeafPly
       << " workers=" << workerCount;
    message = ss.str();
    return total.decodeErrors == 0 && total.illegalPv == 0;
}

// utility functions
// 補助関数

/* // STOCKFISH
void Engine::trace_eval() const {
    std::unique_ptr<Position> p = std::make_unique<Position>();
    p->set(pos.fen(), options["UCI_Chess960"]);

    verify_network();

    sync_cout << "\n" << Eval::trace(*p, *network) << sync_endl;
}
*/
void YaneuraOuEngine::trace_eval() const {
    Position p;
    p.set(pos.sfen());

    verify_network();

    //sync_cout << "\n" << Eval::trace(p, *network) << sync_endl;
	// TODO あとで
}

// 現在の局面の評価値を出力する。
Value YaneuraOuEngine::evaluate() const {
	verify_network();
    return Eval::evaluate(*network, pos);
}

} // namespace YaneuraOu
#endif

// -----------------------------------------------------------
// 📌 ここ以降はStockfishのsearch.cppを参考にしながら書く。 📌
// -----------------------------------------------------------

namespace YaneuraOu {

inline int lmr_divisor(int depth) {
    int d = std::min(depth, 16);
    return 2989 + 6 * (d - 9) * (d - 8);
}

#if STOCKFISH
// 将棋では、Tablebasesは用いない。
namespace TB = Tablebases;

void syzygy_extend_pv(const OptionsMap&            options,
                      const Search::LimitsType&    limits,
                      Stockfish::Position&         root,
                      Stockfish::Search::RootMove& rootMove,
                      Value&                       v,
                      const usize                  multiPV);

using namespace Search;
// 💡 冒頭で書いたのでコメントアウト。
#endif

namespace {

constexpr u64 NODES_LIMIT_OUTPUT = 10'000'000;

// -----------------------
//   探索用の評価値補整
// -----------------------

// 💡 探索順の最初の何手まで、履歴更新用のSearchedListへ記録するかを決める上限。
constexpr int SEARCHEDLIST_CAPACITY = 32;
using SearchedList                  = ValueList<Move, SEARCHEDLIST_CAPACITY>;

#if STOCKFISH

// Reductions lookup table indexed by depth or move number.
// 深さまたは指し手番号を添字とする削減量の参照表。
const std::array<int, MAX_MOVES> reductions = [] {
    std::array<int, MAX_MOVES> table{};
    for (usize i = 1; i < table.size(); ++i)
        table[i] = int(2872 / 128.0 * std::log(i));
    return table;
}();

// 📝 やねうら王では、SPSAの対象とするため、この処理はworker初期化のところに移動させた。

#endif

// (*Scalers):
// The values with Scaler asterisks have proven non-linear scaling.
// They are optimized to time controls of 180 + 1.8 and longer,
// so changing them or adding conditions that are similar requires
// tests at these types of time controls.

// (*Scaler) All tuned parameters at time controls shorter than
// optimized for require verifications at longer time controls.

// （※スケーラーについて）
// アスタリスク（*）付きのスケーラー値は、非線形スケーリングであることが確認されています。
// これらの値は、180＋1.8（180秒＋1.8秒加算）以上の持ち時間で最適化されています。
// したがって、これらを変更したり、同様の条件を追加したりする場合は、
// この種の持ち時間でのテストが必要です。

// （※スケーラー）最適化された持ち時間よりも短い時間設定で調整された
// すべてのパラメータについては、より長い持ち時間での検証が必要です。

#if STOCKFISH
int correction_value(const Worker& w, const Position& pos, const Stack* const ss) {
#else
int correction_value(const YaneuraOuWorker& w, const Position& pos, const Stack* const ss) {
#endif
    const auto  m      = (ss - 1)->currentMove;
    const auto& shared = w.sharedHistory;
#if STOCKFISH
    const int   pcv    = shared.pawn_correction_entry(pos).pawn[bool(pos.pieces(QUEEN))];
#else
    const int   pcv    = shared.pawn_correction_entry(pos).pawn;
#endif
    const int   micv   = shared.minor_piece_correction_entry(pos).minor;
    const int   wnpcv  = shared.nonpawn_correction_entry<WHITE>(pos).nonPawnWhite;
    const int   bnpcv  = shared.nonpawn_correction_entry<BLACK>(pos).nonPawnBlack;
    const int   cntcv =
      m.is_ok()
          ? 8335 * (*(ss - 2)->continuationCorrectionHistory)[pos.piece_on(m.to_sq())][m.to_sq()]
            + 8337 * (*(ss - 4)->continuationCorrectionHistory)[pos.piece_on(m.to_sq())][m.to_sq()]
            + 6237 * (*(ss - 6)->continuationCorrectionHistory)[pos.piece_on(m.to_sq())][m.to_sq()]
          : 76511;

    return 14120 * pcv + 9650 * micv + 12401 * (wnpcv + bnpcv) + cntcv;
}

// Add correctionHistory value to raw staticEval and guarantee evaluation
// does not hit the tablebase range.
// correctionHistory の値を raw staticEval に加え、
// 評価値がテーブルベースの範囲に入らないことを保証する。
Value to_corrected_static_eval(const Value v, const int cv) {
    return std::clamp(v + cv / 131072, VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
}

#if STOCKFISH
void update_correction_history(const Position& pos,
                               Stack* const    ss,
                               Search::Worker& workerThread,
                               const int       bonus) {
#else
void update_correction_history(const Position&          pos,
                               Stack* const             ss,
                               Search::YaneuraOuWorker& workerThread,
                               const int                bonus) {
#endif
    const Move m = (ss - 1)->currentMove;

    constexpr int nonPawnWeight = 179;

    auto&         shared        = workerThread.sharedHistory;

#if STOCKFISH
    shared.pawn_correction_entry(pos).pawn[bool(pos.pieces(QUEEN))] << bonus;
#else
    shared.pawn_correction_entry(pos).pawn << bonus;
#endif
    shared.minor_piece_correction_entry(pos).minor << bonus * 144 / 128;
    shared.nonpawn_correction_entry<WHITE>(pos).nonPawnWhite << bonus * nonPawnWeight / 128;
    shared.nonpawn_correction_entry<BLACK>(pos).nonPawnBlack << bonus * nonPawnWeight / 128;

    if (m.is_ok())
    {
        const Square to = m.to_sq();
        const Piece  pc = pos.piece_on(to);
        (*(ss - 2)->continuationCorrectionHistory)[pc][to] << bonus * 124 / 128;
        (*(ss - 4)->continuationCorrectionHistory)[pc][to] << bonus * 70 / 128;
        (*(ss - 6)->continuationCorrectionHistory)[pc][to] << bonus * 32 / 128;
    }
}


// Add a small random component to draw evaluations to avoid 3-fold blindness
// 同一局面の反復を見落とす盲点（3-fold blindness）を避けるため、引き分け評価に小さなゆらぎを加える。

// 💡 VALUE_DRAW(0)を中心に、現在の探索ノード数のbit 1に応じて-1または+1を返す。
//     乱数ではなく、ノード数から決定される値である。

// 📝 チェスでは、引き分けが0.5勝扱いなので引き分け回避のための工夫がしてあって、
//     以下のようにvalue_drawに揺らぎを加算することによって探索を固定化しない(同じnodeを
//     探索しつづけて千日手にしてしまうのを回避)工夫がある。
//     将棋には通常の千日手のほかに連続王手や優等・劣等による反復もある。
Value value_draw(usize nodes) { return VALUE_DRAW - 1 + Value(nodes & 0x2); }

Value value_to_tt(Value v, int ply);
#if STOCKFISH
Value value_from_tt(Value v, int ply, int r50c);
#else
Value value_from_tt(Value v, int ply);
#endif
void  update_continuation_histories(Stack* ss, Piece pc, Square to, int bonus);
#if STOCKFISH
void  update_quiet_histories(
   const Position& pos, Stack* ss, Search::Worker& workerThread, Move move, int bonus);
#else
void  update_quiet_histories(
   const Position& pos, Stack* ss, Search::YaneuraOuWorker& workerThread, Move move, int bonus);
#endif

// 📝 quietsSearchedとcapturesSearchedには、最初のSEARCHEDLIST_CAPACITY手のうち探索済みでbestMoveに選ばれなかった手を分類して保持する。
//     bonusを加点するときにこれらの指し手に対して行う。
//     Stockfish 16ではquietsSearchedの配列サイズが[64]から[32]になった。
//     将棋ではハズレのquietの指し手が大量にあるので、それがベストとは限らない。
// 📊 比較したところ、64より32の方がわずかに良かったので、とりあえず32にしておく。(V7.73mとV7.73m2との比較)

#if STOCKFISH
void update_all_stats(const Position& pos,
                      Stack*          ss,
                      Search::Worker& workerThread,
                      Move            bestMove,
                      Square          prevSq,
                      SearchedList&   quietsSearched,
                      SearchedList&   capturesSearched,
                      Depth           depth,
                      Move            ttMove);
#else
void update_all_stats(const Position&          pos,
                      Stack*                   ss,
                      Search::YaneuraOuWorker& workerThread,
                      Move                     bestMove,
                      Square                   prevSq,
                      SearchedList&            quietsSearched,
                      SearchedList&            capturesSearched,
                      Depth                    depth,
                      Move                     ttMove);
#endif


// Detect shuffling moves in order to limit search explosions. This code was
// added in #6447 as non-regression, and so its parameters should not be tuned.
// 手の往復を検出し、探索の膨張を抑える。
// このコードは#6447で非退行を確認して導入されたため、係数は調整しない。
// やねうら王では将棋固有の駒打ちを除外して判定する。
bool is_shuffling(Move move, Stack* const ss, const Position& pos) {
#if STOCKFISH
    if (pos.capture_stage(move) || pos.rule50_count() < 10)
        return false;
    if (pos.rep_window() < 6 || ss->ply < 20)
        return false;
    return move.from_sq() == (ss - 2)->currentMove.to_sq()
        && (ss - 2)->currentMove.from_sq() == (ss - 4)->currentMove.to_sq();
#else
    // 将棋には50手ルールがなく、駒打ちは「往復手」ではないので除外する。
    if (pos.capture_stage(move) || move.is_drop())
        return false;

    if (pos.rep_window() < 6 || ss->ply < 20)
        return false;

    const Move move2 = (ss - 2)->currentMove;
    const Move move4 = (ss - 4)->currentMove;

    if (!move2.is_ok() || !move4.is_ok() || move2.is_drop() || move4.is_drop())
        return false;

    return move.from_sq() == move2.to_sq() && move2.from_sq() == move4.to_sq();
#endif
}


}  // namespace

// 💡 やねうら王では、Workerを派生させて書くことにしたので、このコードは、派生classであるYaneuraOuWorkerのコンストラクタで書く。
#if STOCKFISH
Search::Worker::Worker(SharedState&                   sharedState,
                       std::unique_ptr<SearchManager> sm,
                       usize                          threadId,
                       usize                          numaThreadId,
                       usize                          numaTotalThreads,
                       NumaReplicatedAccessToken      token) :
    // Unpack the SharedState struct into member variables
    // SharedState構造体の内容を各メンバー変数へ展開する。
    sharedHistory(sharedState.sharedHistories.at(token.get_numa_index())),
    continuationHistory(sharedHistory.continuationHistory()),
    threadIdx(threadId),
    numaThreadIdx(numaThreadId),
    numaTotal(numaTotalThreads),
    numaAccessToken(token),
    manager(std::move(sm)),
    options(sharedState.options),
    threads(sharedState.threads),
    tt(sharedState.tt),
    network(sharedState.network),
    refreshTable(network[token]) {
    clear();
}
#else

Search::YaneuraOuWorker::YaneuraOuWorker(SharedState& sharedState,
                                         const ThreadIds& ids,
										 YaneuraOuEngine&          engine) :
	// 基底クラスのWorkerが共通の状態を展開する。
	Search::Worker(sharedState, ids),
	// Unpack the SharedState struct into member variables
	// SharedState構造体の内容を各メンバー変数へ展開する。
    sharedHistory(sharedState.sharedHistories.at(ids.numaAccessToken.get_numa_index())),
    continuationHistory(sharedHistory.continuationHistory()),
    reductions(engine.reductions),
	manager(engine.manager),
    network(sharedState.network),
	engine(engine)
{

    // Worker生成後、ThreadPool::set()からThreadPool::clear()、Thread::clear_worker()を経て
    // Worker::clear()が呼ばれるため、ここでは重複して初期化しない。
}
#endif

#if STOCKFISH
void Search::Worker::ensure_network_replicated() {
#else
void Search::YaneuraOuWorker::ensure_network_replicated() {
#endif
    // Access once to force lazy initialization, avoiding initialization during search
    // 遅延初期化を一度だけ実行し、探索中に初期化が起きるのを避ける。
    (void) (network[numaAccessToken]);
}

#if !STOCKFISH
void Search::YaneuraOuWorker::pre_start_searching() {

    if (is_mainthread())
    {
        // 🌈 Stockfishでthread.cppにあった初期化の一部はSearchManager::pre_start_searching()に移動させた。
        auto& mainManager = *main_manager();
        mainManager.pre_start_searching(*this);

        // goの準備完了を待ってからUSI側がponderhitを受け付けるため、時間管理もここで初期化する。
        // 探索開始後に初期化すると、先に受信したponderhitの時刻を上書きしてしまう。
        mainManager.tm.init(limits, rootPos.side_to_move(), rootPos.game_ply(), options,
                            mainManager.search_options.max_moves_to_draw);
    }

    // 📝 StockfishではThreadPool::start_thinking()で行っているが、
    //     やねうら王では、派生classのpre_start_searching()で行う。
    nmpMinPly       = 0;
    seekMate        = false;
    bestMoveChanges = 0;
    rootDepth = 0;

    // 各WorkerのPosition::set_ekr()を呼び出して入玉ルールを反映させる必要がある。
    auto& search_options = main_manager()->search_options;
    rootPos.set_ekr(search_options.enteringKingRule);

	// 🌈 入玉宣言ができるならrootMovesに追加する。
	//    これは、main threadでだけ行えば良い。(main threadに属するWorkerのrootMovesにさえ追加されていれば良いので)
	if (is_mainthread())
    {
        // 🌈  宣言勝ちできるなら、rootMovesに追加する。
		// ⚠  ↑のset_ekr()をしたあとでないとPosition::DeclarationWin()が正常に機能しない。
        auto bestMove = rootPos.DeclarationWin();
        if (bestMove != Move::none())
        {
            // 🤔 searchmovesが指定されていて
            //     そこに宣言勝ちがない時に宣言勝ちはできるのか…？
            //     できないと不便な気は少しするから、
            //     宣言勝ちできるならばつねにMove::win()を追加しておく。

            auto it_move = std::find(rootMoves.begin(), rootMoves.end(), bestMove);
            if (it_move == rootMoves.end()) // 追加されていない
                rootMoves.emplace_back(Move::win());
        }
    }
}
#endif

#if STOCKFISH
void Search::Worker::start_searching() {
#else
void Search::YaneuraOuWorker::start_searching() {
#endif

    accumulatorStack.reset();

    // Non-main threads go directly to iterative_deepening()
    // メインスレッド以外は直接 iterative_deepening() へ進む

    if (!is_mainthread())
    {
        iterative_deepening();
        return;
    }

    // 📌 ここ以下のコードは、main threadで"go"に対して実行される。
    //     "go"のごとに初期化しないといけないものはここで行う。

#if !STOCKFISH
    // 定跡などで探索をスキップした場合も、最終PVの出力判定に使う。
    bool uciPvSent = false;
#endif

    // 📌 今回の思考時間の設定。
#if STOCKFISH
    main_manager()->tm.init(limits, rootPos.side_to_move(), rootPos.game_ply(), options,
                            main_manager()->originalTimeAdjust);
#else
    auto& mainManager = *main_manager();
    // 時間管理はpre_start_searching()で初期化済み。ponderhitの時刻を上書きしない。
    // Stochastic Ponderの再探索でも、limits.startTimeに保存された受信時刻を維持する。
#endif

    // 📌 置換表のTTEntryの世代を進める。
    // 📝 sub threadが動く前であるこのタイミングで置換表の世代を進めるべきである。
    //     cf. Call TT.new_search() earlier. : https://github.com/official-stockfish/Stockfish/commit/ebc563059c5fc103ca6d79edb04bb6d5f182eaf5

    // 置換表の世代カウンターを進める(クリアではない)
    tt.new_search();
    main_manager()->updates.onStart();

#if !STOCKFISH
    // 🌈 やねうら王固有の初期化 🌈

    auto& search_options = mainManager.search_options;

    // PVが詰まるのを抑制するために、前回出力時刻を記録しておく。
    search_options.lastPvInfoTime = limits.startTime;

    mainManager.heldPv.clear();

    // PVの出力間隔[ms]
    // go infiniteはShogiGUIなどの検討モードで動作させていると考えられるので
    // この場合は、PVを毎回出力しないと読み筋が出力されないことがある。
    search_options.computed_pv_interval =
      (limits.infinite || limits.disablePvInterval || search_options.consideration_mode)
        ? 0
        : search_options.pv_interval;

    // 🌈 引き分けのスコア

    // Stochastic Ponderで実際に1手戻した場合、rootの手番は相手なので自分の色を反転する。
    // オプションがONでも履歴がなく戻していない場合は、通常通りrootの手番を自分とする。
    Color us         = rootPos.side_to_move();
    Color me         = limits.stochasticPonderRewound ? ~us : us;
    int   draw_value = (int) ((me == BLACK ? options["DrawValueBlack"] : options["DrawValueWhite"])
                            * Eval::PawnValue / 100);

    // 探索のleaf nodeでは、相手番(me != side_to_move)である場合、 +draw_valueではなく、-draw_valueを設定してやらないと非対称な探索となって良くない。
    // 例) 自分は引き分けを勝ち扱いだと思って探索しているなら、相手は、引き分けを負けとみなしてくれないと非対称になる。
    drawValueTable[REPETITION_DRAW][me]  = +draw_value;
    drawValueTable[REPETITION_DRAW][~me] = -draw_value;

    // 定跡・宣言勝ち・合法手なし等で、通常探索を省略したかのフラグ。
    bool search_skipped = true;

    // 🌈 ponder用の指し手の初期化
    //    やねうら王では、ponderの指し手がないとき、一つ前のiterationのときのPV上の(相手の)指し手を用いるという独自仕様。
    //     Stockfish本家もこうするべきだと思う。
    mainManager.ponder_candidate = Move::none();

    // 探索せずに指し手を返すときの指し手
    Book::ProbeResult probeResult;

#if defined(SHOGI24)
    // ---------------------
    //    将棋倶楽部24対策
    // ---------------------

    // 相手玉が取れるなら取る。
    //
    // 相手玉が取れる局面は、(直前で王手放置があったということだから)非合法局面で、
    // 将棋所ではそのような局面からの対局開始はできないが、ShogiGUIでは対局開始できる。
    //
    // また、将棋倶楽部24で王手放置の局面を作ることができるので、
    // 相手玉が取れることがある。
    //
    // ゆえに、取れるなら取る指し手を指せたほうが良い。
    //
    // 参考動画 : https://www.youtube.com/watch?v=8nwJcKH0x0c

    auto their_king = rootPos.square<KING>(~us);
    auto our_piece  = rootPos.attackers_to(their_king) & rootPos.pieces(us);
    // 敵玉に利いている自駒があるなら、それを移動させて勝ち。
    if (our_piece)
    {
        Square from = our_piece.pop_lsb();
        Square to   = their_king;
        Move16 m16  = make_move16(from, to);
        Move   m    = rootPos.to_move(m16);

        // 玉を取る指し手はcapturesで生成されていない可能性がある。
        // 仕方がないので、rootMoves[0]を書き換えることにする。

        // 玉で玉を取る手はrootMovesに含まれないので、場合によっては、それしか指し手がない場合に、
        // rootMoves.size() == 0だけど、玉で玉を取る指し手だけがあることは起こり得る。
        // (この理由から、玉を取る判定は、合法手がない判定より先にしなければならない)

        probeResult.bestmove  = m;
        probeResult.bestscore = mate_in(1);
        goto SKIP_SEARCH;
    }
#endif

    // ✋ 独自追加ここまで。
#endif

    // ---------------------
    // 合法手がないならここで投了
    // ---------------------

    if (rootMoves.empty())
    {
        // rootで指し手がない = (将棋だと)詰みの局面である

#if !STOCKFISH
		// Stockfishは合法手なしなら、その場で通知・bestmove出力をしてreturnするため以下の処理は不要。
		// やねうら王はponder・infinite時の終了待ちを共通経路で処理している。

        probeResult.bestmove  = Move::resign();
        probeResult.bestscore = mated_in(1);

		// 💡 このあとrootMoves[0]にアクセスして、アクセス違反になるのを防ぐため。
        rootMoves.emplace_back(Move::none());
#endif

#if STOCKFISH
        main_manager()->updates.onUpdateNoMoves(
          {0, {rootPos.checkers() ? -VALUE_MATE : VALUE_DRAW, rootPos}});

        main_manager()->updates.onBestmove(UCIEngine::move(Move::none()), "");
        return;

        // 💡 チェスだと王手されていないなら引き分けだが、将棋だとつねに負け。
#else
		// やねうら王では、このあと、probeResultを用いる時用にPVを出力するので、そこで行う。
        goto SKIP_SEARCH;
#endif
    }

#if !STOCKFISH

    // ---------------------
    //   🌈 宣言勝ち判定
    // ---------------------

    {
        // 宣言勝ちならその指し手を選択。
        // 王手がかかっていても、回避しながらトライすることもあるので王手がかかっていようが
        // Position::DeclarationWin()で判定して良い。
        // 1手詰めは、ここでは判定しない。
        // (MultiPVのときに1手詰めを見つけたからと言って探索を終了したくないから。)

        auto bestMove = rootPos.DeclarationWin();
        if (bestMove != Move::none())
        {
            probeResult.bestmove  = bestMove;
            probeResult.bestscore = mate_in(1);
            goto SKIP_SEARCH;
        }
    }
#endif

#if !STOCKFISH
    // ---------------------
    //     定跡の選択部
    // ---------------------

    probeResult = engine.book.probe(rootPos, main_manager()->updates);
    if (probeResult.bestmove)
        goto SKIP_SEARCH;
#endif

    // ---------------------
    //    通常の思考処理
    // ---------------------

    // Main thread starts non-main threads, and begins own search
    // メインスレッドが補助スレッドを開始し、自身も探索を始める。
    threads.start_searching();  // start non-main threads
    // 📝 main以外のすべてのthreadを開始する。
    //    main以外のthreadがstart_searching()を開始する。
    //    start_searching()の先頭には、main thread以外であれば即座に
    //    iterative_deepning()を呼び出すようになっているので、これにより並列探索が開始できる。

#if STOCKFISH
    bool uciPvSent = iterative_deepening();
#else
    uciPvSent = iterative_deepening();  // main thread start searching
#endif
    // 💡 main threadも並列探索に加わる。

    // When we reach the maximum depth, we can arrive here without a raise of
    // threads.stop. However, if we are pondering or in an infinite search,
    // the UCI protocol states that we shouldn't print the best move before the
    // GUI sends a "stop" or "ponderhit" command. We therefore simply wait here
    // until the GUI sends one of those commands.

    // 最大深さに到達したとき、threads.stop が発生せずにここに到達することがある。
    // しかし、ポンダリング中や無限探索中の場合、UCIプロトコルでは
    // GUI が "stop" または "ponderhit" コマンドを送るまで
    // best move を出力すべきではないとされている。
    // したがって、ここでは単純に GUI からこれらのコマンドが送られてくるのを待つ。

    // 📝 最大depth深さに到達したときに、ここまで実行が到達するが、
    //     まだthreads.stopが生じていない。しかし、ponder中や、go infiniteによる探索の場合、
    //     USI(UCI)プロトコルでは、"stop"や"ponderhit"コマンドをGUIから送られてくるまでbest moveを出力してはならない。
    //     それゆえ、単にここでGUIからそれらのいずれかのコマンドが送られてくるまで待つ。
    //
    //     1. "stop"が送られてきたらThreads.stop == trueになる。
    //     2. "ponderhit"が送られてきたらThreads.ponder == falseになる
    //       ので、それを待つ。
    //
    //     ちなみにStockfishのほう、ここのコードに長らく同期上のバグがあった。
    //     やねうら王のほうは、かなり早くからこの構造で書いていた。後にStockfishがこの書き方に追随した。

#if !STOCKFISH
    // 普通に探索したのでskipしたかのフラグをfalseにする。
    // 💡やねうら王独自
    search_skipped = false;

SKIP_SEARCH:
#endif

    while (!threads.stop && (main_manager()->ponder || limits.infinite))
    {
        // Busy wait for a stop or a ponder reset
        // stop か ponder reset を待つ間のビジーウェイト

#if !STOCKFISH
        //	こちらの思考は終わっているわけだから、ある程度細かく待っても問題ない。
        // (思考のためには計算資源を使っていないので。)
        Tools::sleep(1);
        // ⚠ Stockfishのコード、ここ、busy waitになっているが、さすがにそれは良くないと思う。
#endif

        /*
			📓 ここでPVを出力したほうがいいかも？

				ponder中/go infinite中であっても、ここに抜けてきている以上、
				全探索スレッドの停止が確認できた時点でPVは出力したほうが良いと思う。

				"go infinite"の場合、詰みを発見してもそれがponderフラグの解除を待ってからだと、
				PVを返すのが遅れる。("stop"が来るまで返せない)

				// 　ここですべての探索スレッドが停止しているならば最終PVを出力してやる。
				if (!output_final_pv_done
					&& Threads.search_finished()) // 全探索スレッドが探索を完了している
					output_final_pv();
		*/
    }

    // Stop the threads if not already stopped (also raise the stop if "ponderhit"
    // just reset threads.ponder).
    // まだ停止していなければスレッドを停止する（"ponderhit" により threads.ponder が
    // リセットされた場合も stop を発生させる）
    threads.stop = true;

    // Wait until all threads have finished
    // すべてのスレッドが終了するのを待つ
    // 💡 開始していなければいないで構わない。

    threads.wait_for_search_finished();

// 💡 やねうら王では、npmsecをサポートしない。
#if STOCKFISH
    // When playing in 'nodes as time' mode, subtract the searched nodes from
    // the available ones before exiting.
    // 'nodes as time' モードでプレイしている場合、終了する前に
    // 使用可能なノード数から探索済みノード数を差し引く。

    // 📝 'nodes as time'モードとは、時間としてnodesを用いるモード
    //     時間切れの場合、負の数になりうる。
    // ⚠ 将棋の場合、秒読みがあるので秒読みも考慮しないといけない。
    //     Time.availableNodes += Limits.inc[us] + Limits.byoyomi[us] - Threads.nodes_searched();
    //     みたいな処理が必要か？将棋と相性が良くないのでこの機能、無効化する。

    if (limits.npmsec)
        main_manager()->tm.advance_nodes_time(threads.nodes_searched()
                                              - limits.inc[rootPos.side_to_move()]);
#endif

    // 📌 指し手をGUIに返す 📌

    // Lazy SMPの結果を取り出す

#if STOCKFISH
    // 並列探索したうちのbestな結果を保持しているthread
    // まずthisを入れておいて、定跡を返す時などはthisのままにするコードを適用する。
    Worker* bestThread = this;

    Skill skill =
      Skill(options["Skill Level"], options["UCI_LimitStrength"] ? int(options["UCI_Elo"]) : 0);

#else
    YaneuraOuWorker* bestThread = this;

    Skill skill = Skill(20, 0);
#endif

#if STOCKFISH
    if (!limits.depth && !skill.enabled())
        bestThread = threads.get_best_thread()->worker.get();
#else
    if (!search_skipped && !limits.depth && !limits.mate && !skill.enabled())
        bestThread = toYaneuraOuWorker(threads.get_best_thread()->worker);
#endif

    // 次回の探索のときに何らか使えるのでベストな指し手の評価値を保存しておく。
#if STOCKFISH
    main_manager()->bestPreviousScore        = bestThread->rootMoves[0].score;
    main_manager()->bestPreviousAverageScore = bestThread->rootMoves[0].averageScore;
#else
    // 通常探索を省略した場合は、定跡や宣言勝ち・投了のスコアを内部評価値へ戻して使う。
    // 探索中の平均値もないので、前回平均スコアには同じ値を使う。
    const Value previousScore =
      search_skipped ? probeResult.bestscore.to_value() : bestThread->rootMoves[0].score;
    main_manager()->bestPreviousScore = previousScore;
    main_manager()->bestPreviousAverageScore =
      search_skipped ? previousScore : bestThread->rootMoves[0].averageScore;
#endif
#if !STOCKFISH
	// 次回に手番が今回と異なるかを検出するためにgame_ply()を保存しておく。
    main_manager()->lastGamePly = rootPos.game_ply();
#endif

#if STOCKFISH
    if (bestThread->rootMoves[0].pv.size() == 1
        && bestThread->rootMoves[0].extract_ponder_from_tt(tt, rootPos))
        uciPvSent = false;

    // Send PV info if it has changed since last output in iterative_deepening()
    // 反復深化中の最後の出力からPVが変わっていれば、PV情報を送る。
    if (!uciPvSent || bestThread != this)
        main_manager()->output_pv(*bestThread, threads, tt, bestThread->rootDepth);

    // 🤔 こんなにPV出力するの好きじゃないので省略。
    //     ただし、一度もPVを出力していないなら、出力すべきだと思う。

#else
    // iterative_deepening()内で、採用する最終PVをすでに出力しているなら、
    // bestmove直前に同じPVを重複して出力する必要はない。
    //
    // ただし、PVがbestmove 1手だけで終わっている場合、
    // extract_ponder_from_tt() が置換表やponder_candidateからponder手を拾って、
    // PVを bestmove + pondermove に伸ばすことがある。
    // この場合、最後に出力済みのPVと内容が変わるので、uciPvSentをfalseに戻して
    // 下のPV出力処理に入らせる。
    //
    // search_skippedの場合は、定跡・宣言勝ち・合法手なしなどで通常探索をしておらず、
    // rootMovesではなくprobeResultから自前でPVを構築するので、このponder抽出は行わない。
    if (!search_skipped && bestThread->rootMoves[0].pv.size() == 1
        && bestThread->rootMoves[0].extract_ponder_from_tt(tt, rootPos,
                                                           main_manager()->ponder_candidate))
        uciPvSent = false;

    // 🌈 投了スコアが設定されていて、GUIへ出力する評価値と同じスケールの値がそれを下回るなら投了。
    //
    //    ResignValueはwiki上、「自分から見て -ResignValue 以下になったら投了」と説明している。
    //    したがって、内部評価値そのものではなく、info scoreとして出力するuciScoreを歩=100のcpに
    //    正規化して判定する。
    //
    //    定跡の指し手にhitした場合など、通常探索をskipした経路ではResignValueでは投了しない。
    // 未確定の下界だけで、ResignValueによる投了を確定させない。
    bool resign_by_value = false;
    auto resign_value    = (int) options["ResignValue"];
    if (!search_skipped && bestThread->rootMoves[0].score != -VALUE_INFINITE
        && !bestThread->rootMoves[0].is_inexact())
    {
        Value resign_score = bestThread->rootMoves[0].uciScore;
        if (resign_score == -VALUE_INFINITE)
            resign_score = VALUE_ZERO;

        resign_by_value = USIEngine::to_cp(resign_score) <= -resign_value;
    }

    // bestmoveを返す前に現在のPVを出力する条件は次のいずれか。
    //
    // 1. iterative_deepening()で最終PVをまだ出力していない。
    // 2. Lazy SMPで、最終採用するbestThreadがmain thread(this)ではない。
    // 3. ResignValueによって投了するので、その判断に使った評価値を明示したい。
    //
    // 2. の場合、iterative_deepening()中に出力済みだったとしても、
    // それはmain threadのPVなので、採用されたbestThreadのPVを改めて出力する。
    // Send PV info if it has changed since last output in iterative_deepening()
    // 反復深化中の最後の出力からPVが変わっていれば、PV情報を送る。
    if (!uciPvSent || bestThread != this || resign_by_value)
    {
        if (search_skipped)
        {
            // search_skippedのときは、自前でPVを構築する。
            // 💡 このとき、rootMovesの情報を使わないようにしたい。

            InfoFull info;
            info.depth     = probeResult.depth;
            info.selDepth  = 0;
            info.multiPV   = 1;
            info.score     = probeResult.bestscore;
            TimePoint time = std::max(TimePoint(1), mainManager.tm.elapsed_time());
            info.timeMs    = time;
            info.nodes     = 0;
            info.nps       = 0;
            std::string pv = probeResult.bestmove.to_usi_string();
            if (probeResult.pondermove)
                pv += " " + probeResult.pondermove.to_usi_string();
            info.pv       = pv;
            info.hashfull = tt.hashfull();
            mainManager.updates.onUpdateFull(info);
        }
        else
        {
            main_manager()->output_pv(*bestThread, threads, tt, bestThread->rootDepth);
        }
    }

    if (resign_by_value)
    {
        // 探索がskipされた扱いにして、resignを積む。
        search_skipped = true;
        probeResult    = Book::ProbeResult(Move::resign());
    };

#endif

    // デバッグ用に(ギリギリまで思考できているかを確認するために)経過時間を出力してみる。
    /*
    auto& tm = main_manager()->tm;
    sync_cout << "info string elapsed time           = " << tm.elapsed_time() << "\n"
              << "info string elapsed_from_ponderhit = " << now() - tm.ponderhitTime << sync_endl;
	*/

#if STOCKFISH
    // In rare cases, output_pv() may change the ponder move through syzygy_extend_pv()
    // まれにoutput_pv()がsyzygy_extend_pv()を通じてponder手を変更することがある。
    std::string ponder;
    if (bestThread->rootMoves[0].pv.size() > 1)
        ponder = UCIEngine::move(bestThread->rootMoves[0].pv[1], rootPos.is_chess960());

    auto bestmove = UCIEngine::move(bestThread->rootMoves[0].pv[0], rootPos.is_chess960());
#else

	std::string ponder;
	std::string bestmove;
    if (search_skipped)
    {
        bestmove = probeResult.bestmove.to_usi_string();
        if (probeResult.pondermove)
	        ponder   = probeResult.pondermove.to_usi_string();
	}
    else
    {
		// 🌈 extract_ponder_from_tt()に
		//     ponder_candidateを渡して、ponderの指し手をひねり出す。
        if (bestThread->rootMoves[0].pv.size() > 1
            || bestThread->rootMoves[0].extract_ponder_from_tt(tt, rootPos,
                                                               main_manager()->ponder_candidate))
            ponder = USIEngine::move(bestThread->rootMoves[0].pv[1]);

        bestmove = USIEngine::move(bestThread->rootMoves[0].pv[0]);
    }

	/*
		📓
			USIプロトコルにおいて、bestmoveの時に返すponderは、常に返して問題ない。

			エンジンオプションの"USI_Ponder"がtrueであれば、GUIは次に相手の手番で"go ponder"を送信して
			思考エンジンにponderで思考させる。

			つまり、"USI_Ponder"は思考エンジンのためではなく、GUI側のためのオプションである。
	*/

#endif

    main_manager()->updates.onBestmove(bestmove, ponder);
}

// Main iterative deepening loop. It calls search() repeatedly with increasing
// depth until the allocated thinking time has been consumed, the user stops
// the search, or the maximum search depth is reached.
// メインの反復深化ループ。search()を深さを増やしながら繰り返し呼び出し、
// 割り当てられた思考時間を使い切るか、ユーザーが停止するか、最大深さに達するまで続ける。

// 📝 探索本体。並列化している場合、ここが各threadの探索のentry point。
//     Lazy SMPなので、置換表を共有しながらそれぞれのスレッドが勝手に探索しているだけ。

#if STOCKFISH
bool Search::Worker::iterative_deepening() {
#else
bool Search::YaneuraOuWorker::iterative_deepening() {
#endif

    // もし自分がメインスレッドであるならmainThreadにmain_managerのポインタを代入。
    // 自分がサブスレッドのときは、これはnullptrになる。
    SearchManager* mainThread = (is_mainthread() ? main_manager() : nullptr);

#if !STOCKFISH
    // やねうら王では探索オプションは、main_managerが持っている。
    SearchOptions& search_options = main_manager()->search_options;

    // 各WorkerのPosition::set_ekr()を呼び出して入玉ルールを反映させる必要がある。
    rootPos.set_ekr(search_options.enteringKingRule);
#endif

    PVMoves pv;

    // 探索の安定性を評価するために前回のiteration時のbest PVを記録しておく。
    RootPVMoves lastBestMovePV;
    Depth       lastBestMoveDepth = 0;
    Value       lastBestMoveScore = -VALUE_INFINITE;

    // alpha,beta         : aspiration searchの窓の範囲(alpha,beta)
    // delta              : apritation searchで窓を動かす大きさdelta
    // timeReduction      : 読み筋が安定しているときに時間を短縮するための係数。
    // totBestMoveChanges : 直近でbestMoveが変化した回数の統計。読み筋の安定度の目安にする。
    // iterIdx            : 反復深化の時に1回ごとのbest valueを保存するための配列へのindex。0から3までの値をとる。
    Value  alpha, beta, bestValue;
    double timeReduction = 1, totBestMoveChanges = 0;
    int    delta, iterIdx                        = 0;

    // 📝 Stockfish 14の頃は、反復深化のiterationが浅いうちはaspiration searchを使わず
    //     探索窓を (-VALUE_INFINITE , +VALUE_INFINITE)としていたが、Stockfish 16では、
    //     浅いうちからaspiration searchを使うようになったので、alpha,betaの初期化はここでやらなくなった。

    // Allocate stack with extra size to allow access from (ss - 7) to (ss + 2):
    // (ss - 7) is needed for update_continuation_histories(ss - 1) which accesses (ss - 6),
    // (ss + 2) is needed for initialization of cutOffCnt.

    // (ss-7)から(ss+2)へのアクセスを許可するために、追加のサイズでスタックを割り当てます
    // (ss-7)はupdate_continuation_histories(ss-1, ...)のために必要であり、これは(ss-6)にアクセスします
    // (ss+2)はcutoffCntの初期化のために必要である。

    // 💡 continuationHistoryのため、(ss-7)から(ss+2)までにアクセスしたいので余分に確保しておく。

    // 📝 stackは、先頭10個を初期化しておけば十分。
    //     そのあとはsearch()の先頭でss+1,ss+2を適宜初期化していく。
    //     RootNodeはss->ply == 0がその条件。(ss->plyはsearch_thread_initで初期化されている)

    Stack  stack[MAX_PLY + 10] = {};
    Stack* ss                  = stack + 7;

    // counterMovesをnullptrに初期化するのではなくNO_PIECEのときの値を番兵として用いる。
    for (int i = 7; i > 0; --i)
    {
        (ss - i)->continuationHistory =
          &continuationHistory[0][0][NO_PIECE][0];  // Use as a sentinel
                                                    // 番兵として使う。

        (ss - i)->continuationCorrectionHistory = &continuationCorrectionHistory[NO_PIECE][0];
        (ss - i)->staticEval                    = VALUE_NONE;
    }

    // Stack(探索用の構造体)上のply(手数)は事前に初期化しておけば探索時に代入する必要がない。
    for (int i = 0; i <= MAX_PLY + 2; ++i)
        (ss + i)->ply = i;

    // 最善応手列(Principal Variation)
    ss->pv = &pv;

    if (mainThread)
    {
#if !STOCKFISH
		// 🌈 Stochastic Ponderでは前回と別手番になるので、このとき、
		//     bestPreviousScoreとpreviousAverageScoreを反転させる必要がある。
		if ((mainThread->lastGamePly - rootPos.game_ply()) & 1)
		{
            if (mainThread->bestPreviousScore != VALUE_INFINITE)
	            mainThread->bestPreviousScore *= -1;

            if (mainThread->bestPreviousAverageScore != VALUE_INFINITE)
	            mainThread->bestPreviousAverageScore *= -1;
		}
#endif

        if (mainThread->bestPreviousScore == VALUE_INFINITE)
            mainThread->iterValue.fill(VALUE_ZERO);
        else
            mainThread->iterValue.fill(mainThread->bestPreviousScore);
    }

    // MultiPV
    // 💡 bestmoveとしてしこの局面の上位N個を探索する機能

    usize multiPV = usize(options["MultiPV"]);

#if STOCKFISH
    Skill skill(options["Skill Level"], options["UCI_LimitStrength"] ? int(options["UCI_Elo"]) : 0);
    // 🤔 ↑これでエンジンオプション2つも増えるのやだな…。気が向いたらサポートすることにする。
#else
    Skill skill = Skill(20, 0);
#endif

    // When playing with strength handicap enable MultiPV search that we will
    // use behind-the-scenes to retrieve a set of possible moves.

    // 強さハンディキャップ付きでプレイするときは、MultiPV探索を有効にする。
    // これにより、裏側で複数の候補手を取得できるようにする。

    // 📝 SkillLevelが有効(設定された値が20未満)のときは、MultiPV = 4で探索。

    if (skill.enabled())
        multiPV = std::max(multiPV, usize(4));

    // 💡 multiPVの値は、この局面での合法手の数を上回ってはならない。
    multiPV = std::min(multiPV, rootMoves.size());

    // ---------------------
    //   反復深化のループ
    // ---------------------

    // increaseDepthがfalseの反復を数え、後で実際の探索深さを調整する。
    // uciPvSentは、現在の反復で最終PVをGUIへ出力済みかを表す。
    int  searchAgainCounter = 0;
    int  failHighRecovery   = 0;
    u64  totalEffort        = 0;
    bool uciPvSent          = false;

    // 💡 lowPlyHistoryは、試合開始時に1回だけではなく、"go"の度に初期化したほうが強い。
    lowPlyHistory.fill(105);

    // Adjust main history for the new root position.
    // 新しいルート局面の探索を始めるとき、以前のmain historyを減衰させる。
    for (Color c : {WHITE, BLACK})
        for (int i = 0; i < UINT_16_HISTORY_SIZE; i++)
            mainHistory[c][i] = mainHistory[c][i] * 720 / 1024;

    // Iterative deepening loop until requested to stop or the target depth is reached
    // 停止が要求されるか、目標深度に達するまで反復深化ループを実行する。

    // 📝 rootDepthはこのthreadの反復深化での探索中の深さ。
    //     limits.depth("go"コマンドの時に"depth"として指定された探索深さ)が指定されている時は、
    //     main threadが指定深さの探索を終えた時点でこのループを抜ける。
    //     (main threadが抜けるとthreads.stop == trueになるのでそのあとsub threadは勝手にこのループを抜ける)

    while (rootDepth + 1 < MAX_PLY && !threads.stop
           && !(limits.depth && mainThread && rootDepth >= limits.depth))
    {
        rootDepth++;
        /*
		📓 Stockfish9にはslave threadをmain threadより先行させるコードがここにあったが、
			Stockfish10で廃止された。

			これにより短い時間(低いrootDepth)では探索効率が悪化して弱くなった。
			これは、rootDepthが小さいときはhelper threadがほとんど探索に寄与しないためである。
			しかしrootDepthが高くなってきたときには事情が異なっていて、main threadよりdepth + 3とかで
			調べているhelper threadがあったとしても、探索が打ち切られる直前においては、
			それはmain threadの探索に寄与しているとは言い難いため、無駄になる。

			折衷案として、rootDepthが低い時にhelper threadをmain threadより先行させる(高いdepthにする)
			コード自体は入れたほうがいいかも知れない。
		*/

        // ------------------------
        // Lazy SMPのための初期化

#if STOCKFISH
        // Do not tune these values. They are not intended for playing strength.
        // 詰みを探すモードの閾値。通常対局の棋力調整用ではないのでSPSA対象にしない。
        int seekMateThreshold = 750 + 220000 / (rootDepth * rootDepth);
#else
        // Tune only the score threshold in shogi; keep the depth-dependent term fixed.
        // 将棋では切り替え評価値だけを調整し、深さに応じた項は固定する。
        const int seekMateThresholdBase = 750;
        int seekMateThreshold = seekMateThresholdBase + 220000 / (rootDepth * rootDepth);
#endif
        // ------------------------

        // Signal the start of a new iteration
        // 新しい反復の開始を通知する。
        if (mainThread)
            uciPvSent = false;

        // Save the last iteration's scores before the first PV line is searched and
        // all the move scores except the (new) PV are set to -VALUE_INFINITE.

        // 最初のPVラインを探索する前に前回イテレーションのスコアを保存し、
        // （新しい）PV 以外のすべての手のスコアを -VALUE_INFINITE に設定する。

        // 前回のスコアとPVを保存し、探索途中の表示や中断時の復元などに使う。

        for (usize i = 0; i < rootMoves.size(); ++i)
        {
            rootMoves[i].previousScore      = rootMoves[i].score;
            rootMoves[i].previousPV         = rootMoves[i].pv;
            rootMoves[i].previousScoreExact = i < multiPV;
        }

        // 将棋では全root moveを同じrankとして扱うため、pvFirstは0のまま使う。
        usize pvFirst = pvLast = 0;

        // 探索深さを増やすフラグがfalseならカウンターを増やし、後のadjustedDepthに反映する。
#if STOCKFISH
        if (!threads.increaseDepth)
#else
        if (!main_manager()->increaseDepth)
#endif
            searchAgainCounter++;

        // MultiPV loop: we perform a full root search for each PV line
        // MultiPVのループ。各PVラインに対して完全なルート探索を行う。
        for (pvIdx = 0; pvIdx < multiPV; ++pvIdx)
        {
            // 📝 chessではtbRankの処理が必要らしい。将棋では関係なさげなのでコメントアウト。
            //     tbRankが同じ値のところまでしかsortしなくて良いらしい。
            //     (そこ以降は、明らかに悪い指し手なので)

#if STOCKFISH
            if (pvIdx == pvLast)
            {
                pvFirst = pvLast;
                for (pvLast++; pvLast < rootMoves.size(); pvLast++)
                    if (rootMoves[pvLast].tbRank != rootMoves[pvFirst].tbRank)
                        break;
            }
#else

            // 🤔 将棋だとtbRankは常に同じとみなせるので、
            //     pvLastはrootMoves.size()になるまで
            //     インクリメントされるから、次のように単純化できる。

            pvLast = rootMoves.size();

#endif

            lastIterationIdxPV = rootMoves[pvIdx].previousPV;

            // Reset UCI info selDepth for each depth and each PV line
            // それぞれのdepthとPV lineに対するUSI infoで出力するselDepth
            selDepth = 0;

            // ------------------------
            // Aspiration window search
            // アスピレーション窓による探索。
            // ------------------------

            /*
				📓 探索窓を狭めてこの範囲で探索して、この窓の範囲のscoreが返ってきたらラッキー、みたいな探索。

					各反復で、前回までの平均評価値を中心にdeltaだけ広げた探索窓を設定する。
					fail highまたはfail lowなら窓を広げて再探索する。

					Reset aspiration window starting size
					aspiration windowの開始サイズをリセットする

					aspiration windowの幅
					精度の良い評価関数ならばこの幅を小さくすると探索効率が上がるのだが、
					精度の悪い評価関数だとこの幅を小さくしすぎると再探索が増えて探索効率が低下する。
					やねうら王のKPP評価関数では35～40ぐらいがベスト。
					やねうら王のKPPT(Apery WCSC26)ではStockfishのまま(18付近)がベスト。
					もっと精度の高い評価関数を用意すべき。
					この値はStockfish10では20に変更された。
					Stockfish 12(NNUEを導入した)では17に変更された。
					Stockfish 12.1では16に変更された。
					Stockfish 16では10に変更された。
					Stockfish 17では 5に変更された。

				💡 将棋ではStockfishより少し高めが良さそう。
			*/

            // Reset aspiration window starting size
            // aspiration windowの開始サイズをリセットする。
            delta     = 5 + threadIdx % 8 + std::abs(rootMoves[pvIdx].meanSquaredScore) / 11172;
            Value avg = rootMoves[pvIdx].averageScore;
            alpha     = std::max(avg - delta, -VALUE_INFINITE);
            beta      = std::min(avg + delta, VALUE_INFINITE);

            seekMate = rootMoves[pvIdx].previousScore != -VALUE_INFINITE
                    && std::abs(rootMoves[pvIdx].previousScore) >= seekMateThreshold;

            // Start with a small aspiration window and, in the case of a fail
            // high/low, enlarge the window progressively.
            // 小さなaspiration windowから開始し、fail high／fail lowが起きるたびに窓を徐々に広げる。

            // fail highした回数
            // 💡 fail highした回数分だけ探索depthを下げてやるほうが強いらしい。
            int failedHighCnt = 0;
            if (!pvIdx)
                failHighRecovery = std::max(0, failHighRecovery - 2);

            while (true)
            {
                // Adjust the effective depth searched, but ensure at least one
                // effective increment for every four searchAgain steps (see issue #2717).

                // 実際に探索した深さを調整するが、
                // searchAgain ステップ4回ごとに少なくとも1回は有効な増分があるようにする
                // （issue #2717 を参照）。

                // fail highするごとにdepthを下げていく処理
                Depth adjustedDepth = std::max(1, rootDepth - failedHighCnt - failHighRecovery
                                                    - 3 * (searchAgainCounter + 1) / 4);
                bestValue = search<Root>(rootPos, ss, alpha, beta, adjustedDepth, false);

                // Bring the best move to the front. It is critical that sorting
                // is done with a stable algorithm because all the values but the
                // first and eventually the new best one is set to -VALUE_INFINITE
                // and we want to keep the same order for all the moves except the
                // new PV that goes to the front. Note that in the case of MultiPV
                // search the already searched PV lines are preserved.

                // 最善手を先頭に持ってくる。これは非常に重要であり、
                // 安定ソートアルゴリズムを使う必要がある。
                // なぜなら、最初の手および新しい最善手以外のすべての値は
                // -VALUE_INFINITE に設定されるため、
                // 新しいPVが先頭に来る以外は、すべての手の順序を維持したいからである。
                // MultiPV探索の場合、すでに探索済みのPVラインは保持される点に注意。

                // 📝 それぞれの指し手に対するスコアリングが終わったので並べ替えおく。
                //    先頭の手と新しい最善手以外は-VALUE_INFINITEになるため、安定ソートを
                //    用いないと前回の反復深化で得た並び順を変えてしまう。

                std::stable_sort(rootMoves.begin() + pvIdx, rootMoves.begin() + pvLast);

                // If search has been stopped, we break immediately. Sorting is
                // safe because RootMoves is still valid, although it refers to
                // the previous iteration.

                // 探索が停止されている場合は直ちに break する。
                // RootMoves は前回のイテレーションを参照しているが依然として有効なので、
                // ソートは安全である。

                if (threads.stop)
                    break;

                // When failing high/low give some update before a re-search. To avoid
                // excessive output that could hang GUIs like Fritz 19, only start
                // at nodes > 10M (rather than depth N, which can be reached quickly).

                // fail high / lowの時には、再探索前に何らかの情報を出力する。
                // ただし、Fritz 19 などの GUI がフリーズするのを避けるため、
                // 深さ N ではなく、10M ノードを超えてから出力を始める。

                // 将棋版ではPV出力間隔とOutputFailLHPVでも出力を制限する。
                // go infiniteでは出力間隔を0にするが、他の出力条件は引き続き適用される。

                if (mainThread && multiPV == 1 && (bestValue <= alpha || bestValue >= beta)
                    && nodes > NODES_LIMIT_OUTPUT

#if !STOCKFISH
                    // 🌈 以下やねうら王独自拡張
                    && (rootDepth < 3
                        || search_options.lastPvInfoTime + search_options.computed_pv_interval
                             <= now())
                    // output_fail_lh_pvがfalseならfail high/fail lowのときのPVを出力しない。
                    && search_options.output_fail_lh_pv
#endif
                )
#if STOCKFISH
                    main_manager()->output_pv(*this, threads, tt, rootDepth);
#else
                {
                    main_manager()->output_pv(*this, threads, tt, rootDepth);
                    // 最後にPVを出力した時刻を格納しておく。
                    search_options.lastPvInfoTime = now();
                }
#endif

                // In case of failing low/high increase aspiration window and re-search,
                // otherwise exit the loop.
                // fail lowまたはfail highならaspiration windowを広げて再探索し、
                // それ以外ならループを抜ける。
                if (bestValue <= alpha)
                {
                    beta  = alpha;
                    alpha = std::max(bestValue - delta, -VALUE_INFINITE);

                    failedHighCnt = 0;
                    if (mainThread)
                        mainThread->stopOnPonderhit = false;
                }
                else if (bestValue >= beta)
                {
                    alpha = std::max(beta - delta, alpha);
                    beta  = std::min(bestValue + delta, VALUE_INFINITE);
                    ++failedHighCnt;
                }
                else
                    break;

                delta += 49 * delta / 128;

                assert(alpha >= -VALUE_INFINITE && beta <= VALUE_INFINITE);
            }

            // Gradually increase depth after reduced depth search
            // 深さを減らした探索の後、探索深さを段階的に回復する。
            if (failedHighCnt > 0 && !pvIdx)
                failHighRecovery = (failedHighCnt + 1) / 2 + 2;

            if (threads.stop && pvIdx)
            {
                // In multiPV analysis we do not let aborted searches spoil
                // mated-in/TB loss scores from a completed search in an earlier
                // PV line. Hence we guard against an aborted pvIdx line overtaking
                // pvIdx - 1 when pvIdx - 1 is a proven loss. Moreover, we do not
                // trust an exact loss score from an aborted search.
                // MultiPV解析では、先に完了したPVの被詰み／TB負けスコアを、途中停止した探索で壊さない。
                // pvIdx - 1が証明済みの負けなら、途中停止したpvIdxがその候補を追い越さないようにする。
                // また、途中停止した探索で得た確定した負けスコアも信用しない。
                if ((is_loss(rootMoves[pvIdx - 1].score) && rootMoves[pvIdx] < rootMoves[pvIdx - 1])
                    || rootMoves[pvIdx].is_exact_loss())
                {
                    // If previousScore is exact and worse than pvIdx - 1, we
                    // can safely use it. If it is equal, we make sure it cannot
                    // overtake pvIdx - 1.
                    // previousScoreが確定値で、pvIdx - 1より悪ければ、安全にその値を使える。
                    // 同点の場合も、pvIdx - 1を追い越さないことを保証する。
                    if (rootMoves[pvIdx].previousScore != -VALUE_INFINITE
                        && rootMoves[pvIdx].previousScoreExact
                        && rootMoves[pvIdx].previousScore <= rootMoves[pvIdx - 1].score)
                    {
                        rootMoves[pvIdx].score = rootMoves[pvIdx].uciScore =
                          rootMoves[pvIdx].previousScore;
                        rootMoves[pvIdx].previousScore = -VALUE_INFINITE;
                        rootMoves[pvIdx].pv            = rootMoves[pvIdx].previousPV;
                        rootMoves[pvIdx].unset_inexact();
                    }

                    // Otherwise, if we can, we cap the score to the best possible, and mark
                    // the score as inexact (also a valid excuse for the incomplete PV).
                    // それができなければ、可能な範囲でスコアに上限を設け、未確定値として扱う。
                    // これにより、PVが不完全であることも表現できる。
                    else
                    {
                        if (is_loss(rootMoves[pvIdx - 1].score))
                        {
                            rootMoves[pvIdx].score = rootMoves[pvIdx].uciScore =
                              rootMoves[pvIdx - 1].score;
                            rootMoves[pvIdx].previousScore = -VALUE_INFINITE;
                            rootMoves[pvIdx].pv.resize(1);
                            rootMoves[pvIdx].inexactUpper = true;
                        }
                        else
                            rootMoves[pvIdx].inexactUpper = false;

                        rootMoves[pvIdx].inexactLower = !rootMoves[pvIdx].inexactUpper;
                    }
                }

                // Finally, we mark all loss scores from partially searched moves as inexact.
                // 最後に、探索を完了していない残りの候補手についても、負けスコアを未確定として扱う。
                for (usize i = pvIdx + 1; i < multiPV; ++i)
                    if (rootMoves[i].is_exact_loss())
                        rootMoves[i].inexactLower = true;
            }

            // Sort the PV lines searched so far and update the GUI
            // これまでに探索したPVラインをソートし、GUIを更新する

            // 💡 MultiPVの候補手をスコア順に再度並び替えておく。
            //    (二番目だと思っていたほうの指し手のほうが評価値が良い可能性があるので…)

            std::stable_sort(rootMoves.begin() + pvFirst, rootMoves.begin() + pvIdx + 1);

            // Publish only ongoing searches here; the final PV is emitted after stop handling.
            // 途中停止時の最終PVは、以下の復元処理が済んでから出力する。
#if STOCKFISH
            if (mainThread && !threads.stop && (pvIdx + 1 == multiPV || nodes > NODES_LIMIT_OUTPUT))
#else
            if (mainThread && !threads.stop
                && (pvIdx + 1 == multiPV || nodes > NODES_LIMIT_OUTPUT)
                // PVの出力間隔を超えている。
                && search_options.lastPvInfoTime + search_options.computed_pv_interval <= now()
            )
#endif
            {
                main_manager()->output_pv(*this, threads, tt, rootDepth);
#if !STOCKFISH
                // 最後にPVを出力した時刻を格納しておく。
                search_options.lastPvInfoTime = now();
#endif
                uciPvSent = (pvIdx + 1 == multiPV);
            }
#if !STOCKFISH
            else if (mainThread && !threads.stop && (pvIdx + 1 == multiPV || nodes > NODES_LIMIT_OUTPUT))
                main_manager()->output_pv(*this, threads, tt, rootDepth, true);
#endif


            if (mainThread && !pvIdx)
                totalEffort = u64(nodes);

            if (threads.stop)
                break;

        }  // multi pv loop
           // MultiPVループの終わり。

        // Keep a proven mate and its matching PV if a later iteration loses it.
        // 後の反復で詰みを見失っても、確定した詰みスコアと対応するPVを保持する。
        const bool forgottenMate = lastBestMoveScore != -VALUE_INFINITE
                                && is_mate_or_mated(lastBestMoveScore)
                                && (std::abs(rootMoves[0].score) < std::abs(lastBestMoveScore)
                                    || rootMoves[0].is_inexact());

        if (!threads.stop)
        {
            if (lastBestMovePV.empty() || lastBestMovePV[0] != rootMoves[0].pv[0])
                lastBestMoveDepth = rootDepth;

            // Do not replace (shorter) mate scores from a previous iteration
            // 前の反復で得た、より短い詰みのスコアを上書きしない。
            if (!forgottenMate)
            {
                lastBestMovePV    = rootMoves[0].pv;
                lastBestMoveScore = rootMoves[0].score;
            }

        }

        const bool abortedLossSearch = threads.stop && !pvIdx && rootMoves[0].is_exact_loss();

        // An exact mated-in/TB-loss score from an aborted search cannot be
        // trusted: the loss could be delayed or refuted upon exploring the
        // remaining root-moves. Thus here we roll back to the score from the
        // previous iteration. We do the same if a search has failed to recover
        // a mate score that was found in a previous iteration.
        // 途中停止した探索の確定した被詰み／TB負けスコアは信用できない。
        // 未探索のルート手によって負けを遅らせたり、覆したりできる可能性があるため、
        // 前の反復で得たスコアへ戻す。前の反復で得た詰みを再現できなかった場合も同様に戻す。
        if (abortedLossSearch || (rootMoves[0].score != -VALUE_INFINITE && forgottenMate))
        {
            // Bring the last best move to the front for best thread selection
            // 最後に得られた最善手を先頭に移動し、最適なスレッド選択のために備える。
            if (!lastBestMovePV.empty())
            {
                // 💡 move_to_front()は、見つけたものを先頭に移動させ、元の先頭からそこまでは1つ後方にずらす。
                Utility::move_to_front(rootMoves, [&lastPV = std::as_const(lastBestMovePV)](
                                                    const auto& rm) { return rm == lastPV[0]; });
                rootMoves[0].score = rootMoves[0].uciScore = lastBestMoveScore;
                rootMoves[0].pv                            = lastBestMovePV;
                rootMoves[0].unset_inexact();

                // 復元したPVをまだUSIへ出力したとは限らないため、最終出力を省略しない。
                // やねうら王ではPV出力間隔によって途中PVが抑制されることがある。
                if (mainThread)
                    uciPvSent = false;
            }
            // For an aborted d1 search we label the loss score as inexact
            // 深さ1で途中停止した負けスコアは、未確定値として扱う。
            else if (abortedLossSearch)
                rootMoves[0].inexactLower = true;
        }

#if !STOCKFISH

        // 詰み手数に2を加えた値の2.5倍より探索深さが大きければ、探索を打ち切る。
        // 💡 multi_pvのときは一つのpvで詰みを見つけただけでは停止するのは良くないので
        //     早期終了はmultiPV == 1のときのみ行なう。

        if (multiPV == 1)
        {
            // 勝ちを読みきっているのに将棋所の表示が追いつかずに、将棋所がフリーズしていて、その間の時間ロスで
            // 時間切れで負けることがある。
            // mateを読みきったとき、そのmateの2.5倍以上、iterationを回しても仕方ない気がするので探索を打ち切るようにする。
            // ⇨ あと、rootで1手詰め呼び出さなくしたので、その影響もあって、VALUE_MATE == bestValueになることはあるから、この時、
            //   rootDepth == 1で探索を終了されては困る。もう少し先まで調べて欲しいので、+2しておく。
            if (!limits.mate && bestValue >= VALUE_MATE_IN_MAX_PLY
                && (VALUE_MATE - bestValue + 2) * 5 / 2 < (Value) (rootDepth))
                break;

            // 詰まされる形についても同様。こちらはmateの2.5倍以上、iterationを回したなら探索を打ち切る。
            if (!limits.mate && bestValue <= VALUE_MATED_IN_MAX_PLY
                && (bestValue - (-VALUE_MATE) + 2) * 5 / 2 < (Value) (rootDepth))
                break;
        }
#endif

        // 💡 UCIでは"go mate 5"のようにmateのあと手数が送られてくる仕様。
        //     USIでは"go mate"のあとは思考時間がやってくるので、早期リタイアできない。
#if STOCKFISH
        // Have we found a "mate in x" after a completed iteration?
        // 完了した反復で「x手詰み」が見つかったか。
        if (limits.mate && !threads.stop && is_mate_or_mated(rootMoves[0].score)
            && VALUE_MATE - std::abs(rootMoves[0].score) <= 2 * limits.mate)
            threads.stop = true;
#endif

        if (!mainThread)
            continue;

#if !STOCKFISH
        // 🌈 ponder用の指し手として、2手目の指し手を保存しておく。
        //     これがmain threadのものだけでいいかどうかはよくわからないが。
        //     とりあえず、無いよりマシだろう。(やねうら王独自拡張)

        if (rootMoves[0].pv.size() > 1)
            mainThread->ponder_candidate = rootMoves[0].pv[1];
#endif


        // If the skill level is enabled and time is up, pick a sub-optimal best move
        // スキルレベルが有効で、かつ時間切れの場合、最適でないベストムーブを選ぶ。

        if (skill.enabled() && skill.time_to_pick(rootDepth))
            skill.pick_best(rootMoves, multiPV);

        // Do we have time for the next iteration? Can we stop searching now?
        // 次の反復を行う時間はあるか？今すぐ探索を止められるか？
#if STOCKFISH
        if (limits.use_time_management() && !threads.stop && !mainThread->stopOnPonderhit)
#else
        // 📝 やねうら王の場合、search_endが設定されている時はもう終了が確定しているので
        //     この終了チェックを行うのは無駄である。
        if (limits.use_time_management() && !threads.stop && !mainThread->stopOnPonderhit
            && !mainThread->tm.search_end)
#endif
        {
            u64 nodesEffort = rootMoves[0].effort * 100000 / std::max(u64(1), totalEffort);

#if STOCKFISH
            double fallingEval =
              (11.48 + 2.30 * (mainThread->bestPreviousAverageScore - rootMoves[0].score)
               + 1.1 * (mainThread->iterValue[iterIdx] - rootMoves[0].score))
              / 100.0;
#else
            // Use one sensitivity for both score differences to preserve their relative weights.
            // 2つの評価差の重みの比を保ち、共通の感度だけを調整する。
            const int fallingEvalSensitivityQ10 = 1024;
            const double fallingEvalSensitivity = fallingEvalSensitivityQ10 / 1024.0;
            double fallingEval =
              (11.48 + (2.30 * fallingEvalSensitivity)
                         * (mainThread->bestPreviousAverageScore - rootMoves[0].score)
               + (1.1 * fallingEvalSensitivity)
                   * (mainThread->iterValue[iterIdx] - rootMoves[0].score))
              / 100.0;
#endif
            fallingEval = std::clamp(fallingEval, 0.576, 1.728);

            // If the bestMove is stable over several iterations, reduce time accordingly
            // bestMove が複数回のイテレーションで安定している場合、それに応じて時間を短縮する

#if STOCKFISH
            timeReduction = std::clamp(
              interpolate(double(rootDepth - lastBestMoveDepth), 4.96, 18.79, 0.639, 1.712), 0.629,
              1.544);
#else
            // Move the start of the stability response, keeping the other endpoint fixed.
            // 安定度に応じた補間の開始位置だけを動かし、終点は固定する。
            const int stableBestMoveStartCenti = 496;
            timeReduction = std::clamp(
              interpolate(double(rootDepth - lastBestMoveDepth), stableBestMoveStartCenti / 100.0,
                          18.79, 0.639, 1.712),
              0.629, 1.544);
#endif
            double reduction =
              (1.468 + mainThread->previousTimeReduction) / (2.284 * timeReduction);

            // Age out and update PV variability metric
            // PVの変動量を減衰させ、各スレッドの最善手の変化回数を加算する。
            totBestMoveChanges /= 2;
            for (auto&& th : threads)
            {
#if STOCKFISH
                totBestMoveChanges += th->worker->bestMoveChanges;
                th->worker->bestMoveChanges = 0;
#else
                auto yw = toYaneuraOuWorker(th->worker);
                totBestMoveChanges += yw->bestMoveChanges;
                yw->bestMoveChanges = 0;
#endif
            }

#if STOCKFISH
            double bestMoveInstability = 1.077 + 2.229 * totBestMoveChanges / threads.size();
#else
            // Tune the response to best-move changes while keeping the baseline multiplier fixed.
            // 基準の倍率は固定し、最善手の変化に対する反応だけを調整する。
            const int bestMoveInstabilitySensitivityMilli = 2229;
            double bestMoveInstability =
              1.077 + (bestMoveInstabilitySensitivityMilli / 1000.0)
                        * totBestMoveChanges / threads.size();
#endif
#if STOCKFISH
            double highBestMoveEffort = std::clamp(
              interpolate(i64(nodesEffort), i64(75800), i64(104510), 0.969, 0.714), 0.693, 0.838);
#else
            // Transition smoothly as more effort is concentrated on the best move.
            // 最善手へ探索が集中するにつれて、時間補正を滑らかに変化させる。
            // A positive span keeps independently tuned endpoints from crossing.
            // 開始点と正の幅で指定し、SPSAで調整しても補間の両端が逆転しないようにする。
            const int effortStart = 75800;
            const int effortSpan = 28710;
            // The historical parameter name denotes the interpolation endpoint.
            // 従来のパラメーター名を引き継ぐが、この値は補間終点の係数を表す。
            const int effortMinimumQ10 = 731;
            const double effortMinimum = effortMinimumQ10 / 1024.0;
            double highBestMoveEffort = std::clamp(
              interpolate(i64(nodesEffort), i64(effortStart), i64(effortStart) + effortSpan,
                          0.969, effortMinimum),
              0.693, 0.838);
#endif

            double totalTime = mainThread->tm.optimum() * fallingEval * reduction
                             * bestMoveInstability * highBestMoveEffort;

            if (rootMoves.size() == 1)
                // Cap used time to 0.5s for a better viewer experience
                // 観戦時の待ち時間を抑えるため、使用時間を0.5秒に制限する。
#if STOCKFISH
                totalTime = std::min(500.0 * std::max(limits.npmsec, TimePoint(1)), totalTime);
#else
                totalTime = std::min(500.0, totalTime);
#endif
	            // 🤔 やねうら王ではここ0でも良いような…？

#if STOCKFISH
            auto elapsedTime = elapsed();
#else
            // 📝 やねうら王では、MainManagerのTimer classのほうから経過時間をもらう。
            auto elapsedTime = mainThread->tm.elapsed_time();
#endif

            // Stop the search if we have exceeded totalTime or maximum time,
            // or if we know that there are no better moves in the analysed line(s).
            // totalTimeまたは最大時間を超えた場合、あるいは解析中の手順に
            // これ以上良い手がないと分かった場合は、探索を停止する。
            // やねうら王で実際に用いる停止条件は、以下の分岐と秒読み処理に従う。

#if STOCKFISH
            if (elapsedTime > std::min(totalTime, double(mainThread->tm.maximum()))
                || rootMoves[multiPV - 1].score >= mate_in(3) || rootMoves[0].score == mated_in(2))
            {
                // 停止条件を満たした

                // 📝 将棋の場合、フィッシャールールではないのでこの時点でも最小思考時間分だけは
                //     思考を継続したほうが得なので、思考自体は継続して、キリの良い時間になったら
                //     check_time()にて停止する。

                // If we are allowed to ponder do not stop the search now but
                // keep pondering until the GUI sends "ponderhit" or "stop".
                // 予測読みが許される場合はここでは停止せず、GUIから
                // "ponderhit"または"stop"が送られるまで探索を続ける。

                if (mainThread->ponder)
                    mainThread->stopOnPonderhit = true;
                else
                    threads.stop = true;
            }
            else
                threads.increaseDepth = mainThread->ponder || elapsedTime <= totalTime * 0.50;

#else
            /*
				 ⚠ やねうら王では、このへん仕組みが異なる。
			         秒単位で切り上げたいので、tm.search_endまで
				     持ち時間を使い切りたい。

					 threads.stop = true;
					 の代わりに
					 mainThread->tm.set_search_end(elapsedTime);
					 を呼び出すこと。
			*/

            // A fraction of the time budget at which starting another iteration is still allowed.
            // 次の反復を開始してよい、時間予算に対する経過時間の割合。
            const int increaseDepthRatioPercent = 50;

			if (elapsedTime > std::min(totalTime, double(mainThread->tm.maximum())))
            {
				if (mainThread->ponder)
                    mainThread->stopOnPonderhit = true;
                else
                    // 停止条件を満たしてはいるのだが、秒の切り上げは行う。
                    mainThread->tm.set_search_end(elapsedTime);
            }
            else
                main_manager()->increaseDepth =
                  mainThread->ponder
                  || elapsedTime <= totalTime * (increaseDepthRatioPercent / 100.0);
#endif
        }

        mainThread->iterValue[iterIdx] = rootMoves[0].score;
        iterIdx                        = (iterIdx + 1) & 3;
    }

    if (!mainThread)
        return false;

    mainThread->previousTimeReduction = timeReduction;

    // If the skill level is enabled, swap the best PV line with the sub-optimal one
    // スキルレベルが有効なら、最善のPVを選択された次善の手順と入れ替える。
    if (skill.enabled())
    {
        Move pick = skill.best ? skill.best : skill.pick_best(rootMoves, multiPV);
        if (pick != rootMoves[0].pv[0])
        {
            const auto bestScore = rootMoves[0].score;
            std::swap(rootMoves[0], *std::find(rootMoves.begin(), rootMoves.end(), pick));
            if (is_loss(rootMoves[0].score) && rootMoves[0].score < bestScore)
                rootMoves[0].inexactLower = true;
            uciPvSent = false;
        }
    }

    return uciPvSent;
}

#if STOCKFISH
void Search::Worker::do_move(
#else
void Search::YaneuraOuWorker::do_move(
#endif
  Position& pos, const Move move, const bool givesCheck, const bool capture, Stack& ss) {
#if STOCKFISH
    // prefetch_key() does not model castling, en passant or promotion exactly.
    // The correction-history prefetches also approximate castling and promotion.
    // For these rare moves the prefetches land on unused lines.
    // prefetch_key()はキャスリング・アンパッサン・成りを正確には反映しない。
    // 補正履歴の先読みもキャスリングと成りについては近似である。
    // これらのまれな手では、使われないキャッシュラインを先読みする。
    prefetch(tt.get_cluster(pos.prefetch_key(move)));

#endif

    // Stockfish uses the piece before promotion; shogi histories use the piece after promotion.
    // Stockfishは成り前、将棋の履歴は成り後の駒を使う。moved_piece()の仕様差でこの違いを保つ。
    // Shogi Move retains the post-promotion piece, so these indices stay valid after do_move().
    // やねうら王のMoveが成り後の駒情報を保持するため、この添字はdo_move()後にも使える。
    const Piece  pc = pos.moved_piece(move);
    const Square to = move.to_sq();

#if STOCKFISH
    prefetch(&(*(&ss - 1)->continuationCorrectionHistory)[pc][to]);
    prefetch(&(*(&ss - 3)->continuationCorrectionHistory)[pc][to]);
    prefetch(&(*(&ss - 5)->continuationCorrectionHistory)[pc][to]);
#else
#if defined(NNUE_FT_SPARSE8) && defined(USE_AVX512) && defined(EVAL_SFNN) && !defined(NO_PREFETCH)
    // 子局面の補正値が読むss-2/ss-4/ss-6は、着手前にはss-1/ss-3/ss-5に当たる。
    _mm_prefetch(reinterpret_cast<const char*>(&(*(&ss - 1)->continuationCorrectionHistory)[pc][to]), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(&(*(&ss - 3)->continuationCorrectionHistory)[pc][to]), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(&(*(&ss - 5)->continuationCorrectionHistory)[pc][to]), _MM_HINT_T0);
#endif
#endif

    // RelaxedAtomic increments use a relaxed load/store pair, avoiding locking instructions.
    // RelaxedAtomicの加算はrelaxedなload/storeで行い、ロック命令を避ける。
    ++nodes;

    Dirties& dirties = accumulatorStack.push(pos);
#if STOCKFISH
    pos.do_move(move, givesCheck, dirties, &sharedHistory);
#else
    // 将棋は駒打ち・捕獲による手駒の変化もあり、moveだけからのキー計算は重複処理になる。
    // do_move()内で次局面の正確なキーが確定した直後にTTをprefetchし、残りの更新と重ねる。
    // Stockfishとの差分として&ttを残すのは、この先読みの位置を維持するため。
    pos.do_move(move, givesCheck, dirties, &tt, &sharedHistory);
#endif

    ss.currentMove                   = move;
    ss.continuationHistory           = &continuationHistory[ss.inCheck][capture][pc][to];
    ss.continuationCorrectionHistory = &continuationCorrectionHistory[pc][to];
}

#if STOCKFISH
void Search::Worker::do_null_move(Position& pos, Stack* const ss) {
#else
void Search::YaneuraOuWorker::do_null_move(Position& pos, Stack* const ss) {
#endif
#if STOCKFISH
    pos.do_null_move();
#else
    pos.do_null_move(tt);
#endif
    ss->currentMove                   = Move::null();
    // null moveなので、王手中でも駒取りでもない履歴の番兵を使う。
    ss->continuationHistory           = &continuationHistory[0][0][NO_PIECE][0];
    ss->continuationCorrectionHistory = &continuationCorrectionHistory[NO_PIECE][0];
}

#if STOCKFISH
void Search::Worker::undo_move(Position& pos, const Move move) {
#else
void Search::YaneuraOuWorker::undo_move(Position& pos, const Move move) {
#endif
    pos.undo_move(move);
    accumulatorStack.pop();
}

#if STOCKFISH
void Search::Worker::undo_null_move(Position& pos) { pos.undo_null_move(); }
#else
void Search::YaneuraOuWorker::undo_null_move(Position& pos) { pos.undo_null_move(); }
#endif


// Reset histories, usually before a new game
// 履歴をリセットする。通常は新しいゲームの前に実行される。
#if STOCKFISH
void Search::Worker::clear() {
#else
void Search::YaneuraOuWorker::clear() {
#endif

    mainHistory.fill(-5);
    captureHistory.fill(-731);

    // Each thread clears its part of the dynamically-sized shared histories.
    // The constant-size continuation history is initialized by thread 0 of each NUMA node.
    // 各スレッドは、動的な共有履歴のうち自分の担当範囲を初期化する。
    // 固定サイズのcontinuation historyは、各NUMAノードの先頭スレッドだけが初期化する。
    sharedHistory.correctionHistory.clear_range(-5, numaThreadIdx, numaTotal);
    sharedHistory.pawnHistory.clear_range(-1292, numaThreadIdx, numaTotal);

    //     ほとんどの履歴エントリがいずれにせよ後で負になるため、
    //     開始値を「正しい」方向に少しシフトさせるため、負の数で埋めている。
    //     この効果は、深度が深くなるほど薄れるので、長時間思考させる時には
    //     あまり意味がないが、無駄ではないらしい。
    //     cf. Tweak history initialization : https://github.com/official-stockfish/Stockfish/commit/7d44b43b3ceb2eebc756709432a0e291f885a1d2

    // Initialize the shared continuation history once per NUMA node.
    // 共有continuation historyは、NUMAノードごとに先頭のスレッドだけが初期化する。
    if (numaThreadIdx == 0)
        for (bool inCheck : {false, true})
            for (StatsType c : {NoCaptures, Captures})
                for (auto& to : continuationHistory[inCheck][c])
                    for (auto& h : to)
                        h.fill(-553);

    ttMoveHistory = -40;

    for (auto& to : continuationCorrectionHistory)
        for (auto& h : to)
            h.fill(5);


	// 📝 lowPlyHistoryの初期化は、対局ごとではなく、局面ごと("go"のごと)に変更された。

    refreshTable.clear(network[numaAccessToken]);
}

#if !STOCKFISH
// qsearch<PV>()をTT hitなし扱いで単独呼び出しするためのヘルパー。
// qsearch内でStack::pvに構築されたPVをpvへ返すので、呼び出し側はこのPVをdo_move()して
// qsearchのleaf node局面を得られる。通常探索のinfo pv表示のようにTTを辿ってPVを延長しない。
Value YaneuraOuWorker::qsearch_pv(Position& pos, PVMoves& pv) {

    // 探索開始時と同様、初回evaluate()で差分更新を使わない状態に戻す。
    accumulatorStack.reset();

    nodes.store(0, std::memory_order_relaxed);
    selDepth = 0;
    lowPlyHistory.fill(105);
    pv.clear();

    // iterative_deepening()と同じ余白つきStack初期化。
    Stack  stack[MAX_PLY + 10] = {};
    Stack* ss                  = stack + 7;

    for (int i = 7; i > 0; --i)
    {
        (ss - i)->continuationHistory =
          &continuationHistory[0][0][NO_PIECE][0];
        (ss - i)->continuationCorrectionHistory = &continuationCorrectionHistory[NO_PIECE][0];
        (ss - i)->staticEval                    = VALUE_NONE;
        (ss - i)->currentMove                   = Move::none();
    }

    for (int i = 0; i <= MAX_PLY + 2; ++i)
        (ss + i)->ply = i;

    ss->pv          = &pv;
    ss->currentMove = Move::none();
    ss->staticEval  = VALUE_NONE;
    ss->ttPv        = false;
    ss->ttHit       = false;

    pos.set_ekr(main_manager()->search_options.enteringKingRule);

    return qsearch<PV, false>(pos, ss, -VALUE_INFINITE, VALUE_INFINITE);
}
#endif

// -----------------------
//      通常探索
// -----------------------

// 💡  search()は、最初、iterative_deepening()のなかから呼び出される。
//     これは仮想関数にはなっていないので、仮想関数呼び出しのoverheadはない。

// Main search function for both PV and non-PV nodes
// PV , non-PV node共用のメインの探索関数。

// cutNode : LMRで悪そうな指し手に対してreduction量を増やすnode

template<NodeType nodeType>
#if STOCKFISH
SYSV_ABI Value Search::Worker::search(
#else
SYSV_ABI Value Search::YaneuraOuWorker::search(
#endif
  Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, const bool cutNode) {
    // -----------------------
    //     nodeの種類
    // -----------------------

	// PV nodeであるか
	// 💡 root nodeは必ずPV nodeに含まれる。

    constexpr bool PvNode   = nodeType != NonPV;

	// root nodeであるか
    constexpr bool rootNode = nodeType == Root;

	// allNodeであるか。
    // 📝 allNodeとは、PvNodeでもなくcutNodeでもないnodeのこと。
    //     allNodeとは、ゲーム木探索で、全ての子ノードを評価する必要があるノードのこと。

    const bool     allNode  = !(PvNode || cutNode);

    // Dive into quiescence search when the depth reaches zero
    // 残り探索深さが1手未満であるなら現在の局面のまま静止探索を呼び出す
    if (depth <= 0)
        return qsearch<PvNode ? PV : NonPV>(pos, ss, alpha, beta);

    // Limit the depth if extensions made it too large
    // 拡張によって深さが大きくなりすぎた場合、深さを制限します

    depth = std::min(depth, MAX_PLY - 1);

	// 📝 次の指し手で引き分けに持ち込めてかつ、betaが引き分けのスコアより低いなら
    //     早期枝刈りが実施できる。
    // 🤔 将棋だとあまり千日手が起こらないので効果がなさげ。採用しない。

#if STOCKFISH
    // Check if we have an upcoming move that draws by repetition
    // 直近の手が繰り返しによる引き分けになるかを確認します

	if (!rootNode && alpha < VALUE_DRAW && pos.upcoming_repetition(ss->ply))
    {
        alpha = value_draw(nodes);
        if (alpha >= beta)
            return alpha;
    }
#endif

#if STOCKFISH
    assert(-VALUE_INFINITE <= alpha && alpha < beta && beta <= VALUE_INFINITE);
    assert(PvNode || (alpha == beta - 1));
    assert(0 < depth && depth < MAX_PLY);
#else
	ASSERT_LV3(-VALUE_INFINITE <= alpha && alpha < beta && beta <= VALUE_INFINITE);
    ASSERT_LV3(PvNode || (alpha == beta - 1));
    ASSERT_LV3(0 < depth && depth < MAX_PLY);
#endif
    // IIDを含め、PvNodeではcutNodeで呼び出さない。
    ASSERT_LV3(!(PvNode && cutNode));

	// -----------------------
    //     変数宣言
    // -----------------------

	// pv : このnodeからのPV line(読み筋)

    PVMoves   pv;

	// posKey       : このnodeのhash key

	Key        posKey;

    // move			: MovePickerから1手ずつもらうときの一時変数
    // excludedMove	: singular extemsionのときに除外する指し手
    // bestMove		: このnodeのbest move

	Move  move, excludedMove, bestMove;

	// extension	: 延長する深さ
	// newDepth		: 新しいdepth(残り探索深さ)

	Depth extension, newDepth;

    // bestValue	: このnodeのbestな探索スコア
    // value		: 探索スコアを受け取る一時変数
    // eval			: このnodeの静的評価値(の見積り)
    // maxValue     : table base probeに用いる。📌 将棋だと用いない。
    // probCutBeta  : prob cutする時のbetaの値。
#if STOCKFISH
	Value bestValue, value, eval, maxValue, probCutBeta;
#else
	Value bestValue, value, eval, probCutBeta;
#endif
	// givesCheck			: moveによって王手になるのか
	// improving			: 同じ手番の2ply前のstaticEvalより評価値が上がっているのか
	//   このフラグを各種枝刈りのmarginの決定に用いる
	//   cf. Tweak probcut margin with 'improving' flag : https://github.com/official-stockfish/Stockfish/commit/c5f6bd517c68e16c3ead7892e1d83a6b1bb89b69
	//   cf. Use evaluation trend to adjust futility margin : https://github.com/official-stockfish/Stockfish/commit/65c3bb8586eba11277f8297ef0f55c121772d82c
	// priorCapture         : 1つ前の局面は駒を取る指し手か？
	// opponentWorsening    : 相手の状況が悪化しているかのフラグ

	bool  givesCheck, improving, priorCapture, opponentWorsening;

	// capture              : moveが駒を捕獲する指し手であるか。駒を取らない成りは含めない。
    // ttCapture			: 置換表の指し手が駒を捕獲する指し手であるか

	bool  capture, ttCapture;

	// priorReduction       : 1手前の局面でのreductionの量
	// movedPiece           :  moveによって移動させる駒

	int   priorReduction;
    Piece movedPiece;

	// capturesSearched : このnodeで探索し、bestMoveに選ばれなかった捕獲手を探索順に格納する。
    // quietsSearched   : 同じ条件の駒を取らない手を格納する。駒を取らない歩成りもこちら。

    SearchedList capturesSearched;
    SearchedList quietsSearched;

	// -----------------------
    // Step 1. Initialize node
	// Step 1. ノードの初期化
    // -----------------------

	//     nodeの初期化

    ss->inCheck        = pos.checkers();
    priorCapture       = pos.captured_piece();
    Color us           = pos.side_to_move();
    ss->moveCount      = 0;
    bestValue          = -VALUE_INFINITE;
#if STOCKFISH
    maxValue      = VALUE_INFINITE;
    // 📝 将棋ではtable probe使っていないのでmaxValueは関係ない。
#else
    // やねうら王探索で追加した思考エンジンオプション
    auto& search_options = main_manager()->search_options;
#endif

    // 前回の反復深化で得たPV lineを辿っているか。
    // Stockfishと同様、このline上でIIRとquiet shallow pruningを抑制して、
    // 前回のPVを浅い枝刈りで壊しにくくしている。
    ss->followPV = rootNode
                || ((ss - 1)->followPV
                    && (static_cast<usize>(ss->ply - 1) < lastIterationIdxPV.size()
                        && (ss - 1)->currentMove == lastIterationIdxPV[ss->ply - 1]));

#if !STOCKFISH
// 🌈 evaluateをlazyにする拡張。
#if defined(USE_CLASSIC_EVAL) && defined(USE_LAZY_EVALUATE)
	// 📝 次のnodeに行くまでにevaluate()かevaluate_with_no_return()を呼び出すことを保証して
	//     evaluate内の差分計算を促さなければならない。
#if defined(EVAL_NNUE)
    // A supported multi-ply FT can defer the parent's accumulator update.
    // 複数手更新に対応するFTなら、親局面の累積器を事前に更新しなくてよい。
    bool evaluated = Eval::NNUE::kUseMultiPly;
#else
    bool evaluated = false;
#endif
    auto evaluate  = [&](Position& pos) {
        evaluated = true;
        return this->evaluate(pos);
    };
    auto do_move = [&](Position & pos, Move move, bool givesCheck, bool capture, Stack& ss) {
        if (!evaluated)
        {
            evaluated = true;
            #if defined(EVAL_NNUE)
            Eval::evaluate_with_no_return(network[numaAccessToken], pos, accumulatorStack, refreshTable);
#elif defined(EVAL_KPPT) || defined(EVAL_KPP_KKPT)
            Eval::evaluate_with_no_return(pos, accumulatorStack);
#else
            Eval::evaluate_with_no_return(pos);
#endif
        }
        this->do_move(pos, move, givesCheck, capture, ss);
    };

    auto do_null_move = [&](Position& pos, Stack* const ss) {
        if (!evaluated)
        {
            evaluated = true;
            #if defined(EVAL_NNUE)
            Eval::evaluate_with_no_return(network[numaAccessToken], pos, accumulatorStack, refreshTable);
#elif defined(EVAL_KPPT) || defined(EVAL_KPP_KKPT)
            Eval::evaluate_with_no_return(pos, accumulatorStack);
#else
            Eval::evaluate_with_no_return(pos);
#endif
        }
        this->do_null_move(pos, ss);
    };
#endif
#endif

	// 📌 Timerの監視


    // Check for the available remaining time
    // 残りの利用可能な時間を確認します
    // 💡 これはメインスレッドのみが行なう。
	if (is_mainthread())
        main_manager()->check_time(*this);


    // Used to send selDepth info to GUI (selDepth counts from 1, ply from 0)
	// selDepth情報をGUIに送信するために使用します（selDepthは1からカウントし、plyは0からカウントします）
    if (PvNode && selDepth < ss->ply + 1)
        selDepth = ss->ply + 1;

	// -----------------------
    //  RootNode以外での処理
    // -----------------------

    if (!rootNode)
    {
        // -----------------------
        // Step 2. Check for aborted search or immediate draw
        // Step 2. 探索の中断または即時の引き分けを確認する。

		// 探索の中断と、引き分けについてチェックする
        // 連続王手による千日手、および通常の千日手、優等局面・劣等局面。

        // 連続王手による千日手に対してdraw_value()は、詰みのスコアを返すので、rootからの手数を考慮したスコアに変換する必要がある。
        // そこで、value_from_tt()で変換してから返すのが正解。

        // 教師局面生成時には、これをオフにしたほうが良いかも知れない。
        // ただし、そのときであっても連続王手の千日手の判定は有効にしておく。

        // →　優等局面・劣等局面はrootより遡って判定しない。
        // (USIで出力する評価値がVALUE_SUPERIORになるのはちょっと嫌だし、
        // 　優等局面に突入するからと言って即詰みを逃がすのもちょっと嫌)
        // cf. https://github.com/yaneurao/YaneuraOu/issues/264

		// 最大手数を超えている、もしくは千日手、停止命令が来ている。

#if STOCKFISH
        if (threads.stop.load(std::memory_order_relaxed) || pos.is_draw(ss->ply)
            || ss->ply >= MAX_PLY)
            return (ss->ply >= MAX_PLY && !ss->inCheck) ? evaluate(pos) : value_draw(nodes);
#else

		auto draw_type = pos.is_repetition(ss->ply);
        if (draw_type != REPETITION_NONE)
        { 
            if (draw_type == REPETITION_DRAW)
				// 通常の千日手の時はゆらぎを持たせる。
				// 💡 引き分けのスコアvは abs(v±1) <= VALUE_MAX_EVALであることが保証されているので、
				//     value_from_tt()での変換は不要。
                return draw_value(draw_type, pos.side_to_move()) + value_draw(nodes);
            else
	            return value_from_tt(draw_value(draw_type, pos.side_to_move()), ss->ply);
        }

        if (threads.stop.load(std::memory_order_relaxed) || ss->ply >= MAX_PLY)
            return draw_value(REPETITION_DRAW, pos.side_to_move()) + value_draw(nodes);

        // 最後の許容手で詰ませた場合は、手数上限による引き分けより勝敗を優先する。
        // 例：上限256手なら、257手目の局面で合法手がなければ負け、それ以外は引き分け。
        // 256手目に合法手があっても、その手で相手を詰ませることがあるので確認が必要。
        // 連続王手の千日手などは上で判定済み。合法手生成は上限超過時にだけ行う。
        if (pos.game_ply() > search_options.max_moves_to_draw)
            return pos.is_mated() ? mated_in(ss->ply)
                                 : draw_value(REPETITION_DRAW, pos.side_to_move()) + value_draw(nodes);
#endif

		// -----------------------

        // Step 3. Mate distance pruning. Even if we mate at the next move our score
        // would be at best mate_in(ss->ply + 1), but if alpha is already bigger because
        // a shorter mate was found upward in the tree then there is no need to search
        // because we will never beat the current alpha. Equal and opposite logic applies
        // when being mated. In either case, return a fail-high score.
        // Step 3. 詰みまでの距離による枝刈り。次の手で詰ませても得られる値は
        // 高々mate_in(ss->ply + 1)である。上のノードでより短い詰みが見つかり、
        // alphaがそれ以上なら、現在のalphaを超えられないため探索する必要はない。
        // 詰まされる側にも符号を反転した同じ論理を適用し、fail-highスコアを返す。

		/*
		   📝 備考
        
			   rootから5手目の局面だとして、このnodeのスコアが5手以内で
			   詰ますときのスコアを上回ることもないし、
			   5手以内で詰まさせるときのスコアを下回ることもない。
			   そこで、alpha , betaの値をまずこの範囲に補正したあと、
			   alphaがbeta値を超えているならbeta cutする。
		*/

        alpha = std::max(mated_in(ss->ply), alpha);
        beta  = std::min(mate_in(ss->ply + 1), beta);
        if (alpha >= beta)
            return alpha;
    }

	// -----------------------
    //  探索Stackの初期化
    // -----------------------

	// rootからの手数
#if STOCKFISH
    assert(0 <= ss->ply && ss->ply < MAX_PLY);
#else
    ASSERT_LV3(0 <= ss->ply && ss->ply < MAX_PLY);
#endif

	// 前の指し手で移動させた先の升目
    // null moveのときはis_ok() == falseなのでSQ_NONEとする。
    Square prevSq  = ((ss - 1)->currentMove).is_ok() ? ((ss - 1)->currentMove).to_sq() : SQ_NONE;
    bestMove       = Move::none();
    priorReduction = (ss - 1)->reduction;
    (ss - 1)->reduction = 0;
    ss->statScore       = 0;
    (ss + 2)->cutoffCnt = 0;
    (ss + 1)->priorNMPFailHigh = 0;

    const auto correctionValue = correction_value(*this, pos, ss);

	// -----------------------
    // Step 4. Transposition table lookup
    // Step 4. 置換表の参照
    // -----------------------

	// このnodeで探索から除外する指し手。ss->excludedMoveのコピー。
    excludedMove                   = ss->excludedMove;

	/*
		📝
			excludedMoveがある(singular extension時)は、
			前回の全探索の置換表の値を上書きする部分探索のスコアは
			欲しくないので、excluded moveがある場合には異なるhash keyを用いて
			異なるTTEntryを読み書きすべきだと思うが、
			Stockfish 16で、同じTTEntryを用いるようになった。
			(ただしexcluded moveがある時に探索した結果はTTEntryにsaveしない)
			つまり、probeして情報だけ利用する感じのようだ。情報は使えるということなのだろうか…。

			posKey = excludedMove == Move::none() ? pos.hash_key() : pos.hash_key() ^ HASH_KEY(make_key(excludedMove));
			↑これは旧APIでの例。現在のPositionではhash_key()ではなくkey()を用いる。
			↑このときpos.key()のbit0を破壊することは許されないので、make_key()でbit0はクリアしておく。
			excludedMoveがMove::none()の時はkeyを変更してはならない。

			↓Stockfish 16で異なるTTEntryを使わないようになって次のように単純化された。
			   cf. https://github.com/official-stockfish/Stockfish/commit/8d3457a9966f8c744ab7f8536be408196ccd8af9
	*/

	/*
		📓
			excluded moveについて詳しく。

			singular extensionとは、置換表から拾ってきた指し手だけがすこぶるよろしい指し手である時、
			一本道の変化だから、この指し手はもっと延長してあげようということである。駒のただ捨てなどで
			指し手を引き伸ばすような水平線効果を抑える役割もある。(たぶん)

			だから、置換表の指し手を除外して同じnodeで探索しなおす必要がある。
			この時の探索における置換表に元あった指し手をexcluded moveと呼ぶ。

			つまり、この時の探索結果は、excluded moveを除外して得られた探索結果なので、
			同じTTEntry(置換表のエントリー)に書き出すのはおかしいわけである。

			だからexcluded moveがある時は、局面のhash keyを、このexcluded moveを
			考慮したhash keyに変更して別のTTEntryを用いるようにしていた。

			そのコードが上の pos.hash_key() ^ HASH_KEY(make_key(excludedMove)) の部分である。
			(make_keyはexcludedMoveをseedとする疑似乱数を生成する)

			ところが、これをStockfishの上のcommitは、廃止するというのである。

			メリットとしては、make_keyで全然違うTTEntryを見に行くとCPUのcacheにmiss hitするので、
			そこで遅くなるのだが、同じTTEntryを見に行くなら、間違いなくCPU cacheにhitするというものである。
			また、元エントリーの値のうち、staticEval(evaluate()した時の値)ぐらいは使えるんじゃね？ということである。

			デメリットとしては、この時の探索結果をそのTTEntryに保存してしまうとそれはexcluded moveがない時の
			探索結果としては正しくないので、このような保存はできないということである。
			それにより、次回も同じexcluded moveでsingular extensionする時に今回の探索結果が活用できない
			というのはある。

			そのどちらが得なのかということのようである。
	*/

    posKey                         = pos.key();
#if STOCKFISH
    auto [ttHit, ttData, ttWriter] = tt.probe(posKey);
#else
    auto [ttHit, ttData, ttWriter] = tt.probe(posKey, pos);
#endif

    // Need further processing of the saved data
    // 保存されていたデータのさらなる処理が必要です

	ss->ttHit    = ttHit;

	/*
		📝
			置換表の指し手
			置換表にhitしなければMove::none()
			RootNodeであるなら、(MultiPVなどでも)現在注目している1手だけがベストの指し手と仮定できるから、
			それが置換表にあったものとして指し手を進める。
	*/

    ttData.move  = rootNode ? rootMoves[pvIdx].pv[0] : ttHit ? ttData.move : Move::none();

	// 置換表上のスコア
    // 💡 置換表にhitしなければVALUE_NONE

    // singular searchとIIDとのスレッド競合を考慮して、ttValue , ttMoveの順で取り出さないといけないらしい。
    // cf. More robust interaction of singular search and iid : https://github.com/official-stockfish/Stockfish/commit/16b31bb249ccb9f4f625001f9772799d286e2f04

#if STOCKFISH
    ttData.value = ttHit ? value_from_tt(ttData.value, ss->ply, pos.rule50_count()) : VALUE_NONE;
#else
    ttData.value = ttHit ? value_from_tt(ttData.value, ss->ply) : VALUE_NONE;
#endif

#if !STOCKFISH
    // MOVE_WINは通常手として捕獲判定や履歴更新に渡さず、宣言勝ちを再確認する。
    if (ttData.move == Move::win())
    {
        if (!rootNode && excludedMove != Move::win() && pos.DeclarationWin() == Move::win())
            return mate_in(ss->ply + 1);

        // 成立しない終局マーカーの手・評価値は利用しない。
        ttData.move  = Move::none();
        ttData.value = VALUE_NONE;
        ttData.eval  = VALUE_NONE;
        ttHit = ss->ttHit = false;
    }
#endif

	// TTの成る手は、移動元か移動先が敵陣にあることを確認する。
	// legal_promote()はpseudo_legal()やlegal()全体を検査する関数ではない。
	ASSERT_LV3(pos.legal_promote(ttData.move));

    ss->ttPv     = excludedMove ? ss->ttPv : PvNode || (ttHit && ttData.is_pv);

	/*
		置換表の指し手がcaptureであるか。
		置換表の指し手がcaptureなら高い確率でこの指し手がベストなので、他の指し手を
		そんなに読まなくても大丈夫。なので、このnodeのすべての指し手のreductionを増やす。

		ここ、capture_or_promotion()とかcapture_or_pawn_promotion()とか色々変えてみたが、
		現在では、capture()にするのが良いようだ。[2022/04/13]
		→　捕獲する指し手で一番小さい価値上昇は歩の捕獲(+ 2*PAWN_VALUE)なのでこれぐらいの差になるもの
			歩の成り、香の成り、桂の成り　ぐらいは調べても良さそうな…。
		→ Stockfishでcapture_stage()になっているところはそれに倣うことにした。[2023/11/05]
	*/

    ttCapture    = ttData.move && pos.capture_stage(ttData.move);

    // At this point, if excluded, skip straight to step 6, static eval. However,
    // to save indentation, we list the condition in all code between here and there.
	// この時点で、除外された場合は、ステップ6の静的評価に直接進みます。
    // しかし、インデントを減らすために、ここからそこまでのコード内の条件をすべて記載しています。

	// 📝 補足
    //
    //    置換表にhitしなかった時は、PV nodeのときだけttPvとして扱う。
    //    これss->ttPVに保存してるけど、singularの判定等でsearchをss+1ではなくssで呼び出すことがあり、
    //    そのときにss->ttPvが破壊される。なので、破壊しそうなときは直前にローカル変数に保存するコードが書いてある。


	// -----------------------
    //     宣言勝ち
    // -----------------------

#if !STOCKFISH

	// 将棋にはtablebaseはないが、代わりに宣言勝ちというのがある。
    // 通常手をTTへ保存する前に、宣言勝ちを確認する。両方成立する局面もMOVE_WINとして保存する。

    // 🌈 以下は、やねうら王独自のコード 🌈

	// -----------------------
    //      宣言勝ちか？
    // -----------------------

	// TTに指し手がない場合とPV nodeでは宣言勝ちを確認する。
    // MOVE_WINのTT手は、この処理より前に再確認している。
    if (!ttData.move || PvNode)
    {
        // 💡 王手がかかってようがかかってまいが、宣言勝ちの判定は正しい。
        //     (トライルールのとき王手を回避しながら入玉することはありうるので)
        //     トライルールのときここで返ってくるのは16bitのmoveだが、置換表に格納するには問題ない。
        move = pos.DeclarationWin();
        if (move != Move::none())
        {
            bestValue = mate_in(
                ss->ply + 1);  // 1手詰めなのでこの次のnodeで(指し手がなくなって)詰むという解釈

            ASSERT_LV3(pos.legal_promote(move));
            // 点数制の宣言勝ちは終局マーカーとして保存する。トライルールの保存は従来どおり行わない。
            // 除外手探索の結果は、除外のない局面のTTへ書き込まない。
            if (!excludedMove && move == Move::win())
                ttWriter.write(posKey, value_to_tt(bestValue, ss->ply), ss->ttPv, BOUND_EXACT,
                               std::min(MAX_PLY - 1, depth + 6), move, VALUE_NONE,
                               tt.generation());

            return bestValue;
        }
        // このあと1手詰めも確認してから、通常手や静的評価をTTへ保存する。
    }


    // -----------------------
    //    1手詰みか？
    // -----------------------

	/*
		📝 root以外で、TTにヒットせず、除外手もなく、王手されていない場合に1手詰めを調べる。
			rootではRootMovesの扱いが必要なため、ここでは調べない。
			除外手探索では、除外する手を含めたmate_1ply()の結果をそのまま使えない。
	*/

	if (!rootNode && !ttHit
        && !excludedMove
    )
    {
        if (!ss->inCheck)
        {
            move = Mate::mate_1ply(pos);

            if (move != Move::none())
            {
                // Return the root-relative score, but store the position-relative score in TT.
                // 戻り値はルートからの詰み手数とし、TTには現在の局面からの手数へ変換して保存する。
                bestValue = mate_in(ss->ply + 1);

                ASSERT_LV3(pos.legal_promote(move));
                if (!excludedMove)
                    ttWriter.write(posKey, value_to_tt(bestValue, ss->ply), ss->ttPv, BOUND_EXACT,
                                    std::min(MAX_PLY - 1, depth + 6), move, VALUE_NONE,
                                    tt.generation());

				// ⚠ excludedMoveがあるときは置換表に書き出さないルールになっているので、
                //     この↑の条件式が必要なので注意。

				/*
				   📝 
                　	 【計測資料 39.】 mate1plyの指し手を見つけた時に置換表の指し手でbeta
					  cutする時と同じ処理をする。

                      兄弟局面でこのmateの指し手がよい指し手ある可能性があるので ここでttMoveでbeta
                      cutする時と同様の処理を行うと短い時間ではわずかに強くなるっぽいのだが
                      長い時間で計測できる差ではなかったので削除。

					💡
						1手詰めを発見した時に、save()でdepthをどのように設定すべきか問題について。

						即詰みは絶対であり、MAX_PLYの深さで探索した時の結果と同じであるから、
						以前はMAX_PLYにしていたのだが、よく考えたら、即詰みがあるなら上位ノードで
						枝刈りが発生してこのノードにはほぼ再訪問しないと考えられるのでこんなものが
						置換表に残っている価値に乏しく、また、MAX_PLYにしてしまうと、
						TTEntryのreplacement strategy上、depthが大きなTTEntryはかなりの優先度になり
						いつまでもreplacementされない。

						こんな情報、lostしたところで1手詰めならmate1ply()で一手も進めずに得られる情報であり、
						最優先にreplaceすべきTTEntryにも関わらずである。

						かと言ってDEPTH_NONEにするとtt->depth()が 0 になってしまい、枝刈りがされなくなる。
						そこで、depth + 6 ぐらいがベストであるようだ。
				*/

				return bestValue;
            }
        }
	}


#endif // STOCKFISH

	// -----------------------
    // Step 5. Static evaluation of the position
    // Step 5. 局面の静的評価
    // -----------------------

    Value unadjustedStaticEval = VALUE_NONE;

    // Skip early pruning when in check
    // 王手がかかっているときは、early pruning(早期枝刈り)をスキップする
    if (ss->inCheck)
        ss->staticEval = eval = (ss - 2)->staticEval;
    else if (excludedMove)
        unadjustedStaticEval = eval = ss->staticEval;
    /*
		📝  excludedMoveがあるときは、この局面の情報をTTに保存してはならない。
			 (同一局面で異なるexcludedMoveを持つ局面が同じhashkeyを持つので情報の一貫性がなくなる。)
			 ⇨ 異なるexcludedMoveに対して異なるhashkeyを持てばいいのだが
			   例: auto posKey = pos.key() ^ make_key(excludedMove); // make_keyは旧実装の関数
			 (以前のStockfishのバージョンではそのようにしていた)
			  現在のコードのほうが強いようで、そのコードは取り除かれた。
	*/
    else if (ss->ttHit)
    {
        // Never assume anything about values stored in TT
        // TTに格納されている値に関して何も仮定はしない

		// TTの静的評価を取り出す。記録がないなど無効な場合は評価関数を呼ぶ。
		// 枝刈りに使う値には、その後で補正履歴を適用する。

		unadjustedStaticEval = ttData.eval;
        if (!is_valid(unadjustedStaticEval))
            unadjustedStaticEval = evaluate(pos);
        ss->staticEval = eval = to_corrected_static_eval(unadjustedStaticEval, correctionValue);

        // ttValue can be used as a better position evaluation
        // ttValue は、より良い局面評価として使用できる

		/*
			📝 ttValueのほうがこの局面の評価値の見積もりとして適切であるならそれを採用する。

				1. ttValue > evaluate()でかつ、ttValueがBOUND_LOWERなら、真の値はこれより大きいはずだから、
				  evalとしてttValueを採用して良い。

				2. ttValue < evaluate()でかつ、ttValueがBOUND_UPPERなら、真の値はこれより小さいはずだから、
				  evalとしてttValueを採用したほうがこの局面に対する評価値の見積りとして適切である。
		*/

        if (is_valid(ttData.value)
            && (ttData.bound & (ttData.value > eval ? BOUND_LOWER : BOUND_UPPER)))
            eval = ttData.value;
    }
    else
    {
        unadjustedStaticEval = evaluate(pos);

        ss->staticEval = eval = to_corrected_static_eval(unadjustedStaticEval, correctionValue);

        // Static evaluation is saved as it was before adjustment by correction history
        // 静的評価は、補正履歴による調整が行われる前の状態で保存される。

		/*
		  📝 excludedMoveがある時は、これを置換表に保存するのは危ない。
              cf . Add / remove leaves from search tree ttPv : https://github.com/official-stockfish/Stockfish/commit/c02b3a4c7a339d212d5c6f75b3b89c926d33a800
              上の方にある else if (excludedMove) でこの条件は除外されている。
		*/

        ttWriter.write(posKey, VALUE_NONE, ss->ttPv, BOUND_NONE, DEPTH_UNSEARCHED, Move::none(),
                       unadjustedStaticEval, tt.generation());

		// どうせ毎node評価関数を呼び出すので、evalの値にそんなに価値はないのだが、mate_1ply()を
        // 実行したという証にはなるので意味がある。
    }

	// -----------------------
    //   evalベースの枝刈り
    // -----------------------

    // Set up the improving flag, which is true if current static evaluation is
    // bigger than the previous static evaluation at our turn (if we were in
    // check at our previous move we go back until we weren't in check) and is
    // false otherwise. The improving flag is used in various pruning heuristics.
    // Similarly, opponentWorsening is true if our static evaluation is better
    // for us than at the last ply.

	// improvingフラグを設定します。これは、現在の静的評価が前回の自分の手番での
    // 静的評価より大きい場合にtrueとなります（前回の手で王手を受けていた場合、
    // 王手を受けていない局面まで遡って評価します）。
    // それ以外の場合はfalseとなります。このimprovingフラグは、さまざまな枝刈り手法で使用されます。
	// 同様に、opponentWorsening は、現在の静的評価が
	// 1手前（前の手番）のときよりも自分にとって良くなっている場合に true になる。

	/*
		📝 improvingは、評価値が2手前の局面から上がって行っているのかのフラグ
		    上がって行っているなら枝刈りを甘くする。

		    王手中のstaticEvalは2手前から引き継ぐ。
		    VALUE_NONEを含む場合も特別扱いせず、下の比較式に従う。
	*/

    improving = ss->staticEval > (ss - 2)->staticEval;

	/*
		📝 opponentWorseningは、相手の状況が悪化しているかのフラグ。
	
		💡 ss->staticEval == - (ss-1)->staticEval であるのが普通だが、
		    左辺のほうが大きい(相手の評価値が悪化している)ならば、
		    相手の評価値が悪くなっていっていることを意味している。
	*/

    opponentWorsening = ss->staticEval > -(ss - 1)->staticEval;

	// 📝 1手前のreductionに応じた残りdepthの調整

    // Hindsight adjustment of reductions based on static evaluation difference
	// 静的評価値の差に基づいて、削減量を事後的に調整する。

    if (priorReduction >= 3 && !opponentWorsening)
        depth++;
    if (priorReduction >= 2 && depth >= 2 && ss->staticEval + (ss - 1)->staticEval > 166)
        depth--;

    // Step 6. At non-PV nodes we check for an early TT cutoff. Note that we
    //         always check the validity of the TT value because of access races.
    // Step 6. non-PVノードではTTによる早期カットを調べる。
    // アクセス競合が起こり得るため、TT値の妥当性を必ず確認する。

    if (!PvNode && !excludedMove && is_valid(ttData.value)
        && ttData.depth > depth - (ttData.value <= beta))
    {
        // Case A: TT entry can produce a cutoff
        // 十分な深さがあり、現在の窓に対するboundが正しければカットできる。
        if ((ttData.bound & (ttData.value >= beta ? BOUND_LOWER : BOUND_UPPER))
            && (cutNode == (ttData.value >= beta) || depth > 4))

    {
        // If the ttMove is quiet, update move sorting heuristics on TT hit
        // ttMoveがquietなら、TTヒット時に指し手の並び順に使う履歴を更新する。

        if (ttData.move && ttData.value >= beta)
        {
            // quietなTT手でfail highした場合、update_quiet_histories()で
            // main・low-ply・continuation・pawn historyを更新する。
            // killerやCounter Moveを登録していた頃とは更新対象が異なる。
            // MOVE_WINはTT読み出し直後に処理済みなので、通常手としてここへ渡さない。
            // TTの指し手取り違いに関する過去の調査:
            // https://yaneuraou.yaneu.com/2021/08/17/about-the-yaneuraou-bug-that-appeared-in-the-long-match/

            // Bonus for a quiet ttMove that fails high
            // fail highしたquietな(駒を取らない)ttMove(置換表の指し手)に対するボーナス

            if (!ttCapture)
                update_quiet_histories(pos, ss, *this, ttData.move,
                                       142 * depth);

            // Extra penalty for early quiet moves of the previous ply
            // 1手前の早い時点のquietの指し手に対する追加のペナルティ

            // 💡 1手前がMove::null()であることを考慮する必要がある。

            if (prevSq != SQ_NONE && (ss - 1)->moveCount < 5 && !priorCapture)
                update_continuation_histories(ss - 1, pos.piece_on(prevSq), prevSq, -2240);
        }

        // Partial workaround for the graph history interaction problem.
        // For high rule50 counts don't produce transposition table cutoffs.
        // グラフ履歴の相互作用問題に対する部分的な回避策。
        // チェスではrule50が大きい場合にTTカットを避ける。将棋にはこの条件を適用しない。

        // 🤔 以前の探索で比較したときはR10ぐらい弱くなるっぽかった。
        //     今回の探索では有効にし、検査を始める深さをSPSAで調整する。
#if STOCKFISH
        if (pos.rule50_count() < 96)
        {
#endif
#if STOCKFISH
            if (depth >= 7 && ttData.move && pos.legal(ttData.move)
                && !is_decisive(ttData.value))
#else
            if (depth >= 7 && ttData.move
                && pos.pseudo_legal(ttData.move, search_options.generate_all_legal_moves)
                && pos.legal(ttData.move)
                && !is_decisive(ttData.value))
#endif
            {
                pos.do_move(ttData.move);
                Key nextPosKey = pos.key();
#if STOCKFISH
                auto [ttHitNext, ttDataNext, ttWriterNext] = tt.probe(nextPosKey);
#else
                auto [ttHitNext, ttDataNext, ttWriterNext] = tt.probe(nextPosKey, pos);
#endif
                pos.undo_move(ttData.move);

                // Check that the ttValue after the tt move would also trigger a cutoff
                // TT手を指した後の保存値も、同じ方向のカットを支持するか確認する。
                if (!is_valid(ttDataNext.value))
                    return ttData.value;
                if ((ttData.value >= beta) == (-ttDataNext.value >= beta))
                    return ttData.value;
            }
            else
                return ttData.value;
#if STOCKFISH
        }
#endif
    }

        // Case B: No cutoff, but depth was sufficient, so the bound points the wrong way.
        // ケースB：カットにはならないが深さは十分なので、boundの向きが窓と逆である。
        else if (depth > 5)
        {
            assert(!(ttData.bound & (ttData.value >= beta ? BOUND_LOWER : BOUND_UPPER)));
            // If such a mismatch is the only reason cutoff failed, the TT entry is now useless
            // (*Scaler) This is very close to secondary aging, a known antiscaler. The depth
            // and window conditions seem to be key to decent scaling.
            // このboundの不一致だけがカットできない理由なら、TTエントリーは有用でなくなっている。
            // （*Scaler）これはスケールしにくいと知られるsecondary agingに近い処理である。
            // 深さと窓の条件が、スケーリングを保つために重要と考えられる。
            ttWriter.penalize(1);
        }
    }

    // Step 7. Tablebases probe
    // Step 7. 終盤データベースの照会。将棋では使用しない。

#if STOCKFISH
    if (!rootNode && !excludedMove && tbConfig.cardinality)
    {
        int piecesCount = pos.count<ALL_PIECES>();

        if (piecesCount <= tbConfig.cardinality
            && (piecesCount < tbConfig.cardinality || depth >= tbConfig.probeDepth)
            && pos.rule50_count() == 0 && !pos.can_castle(ANY_CASTLING))
        {
            TB::ProbeState err;
            TB::WDLScore   wdl = TB::probe_wdl(pos, &err);

            // Force check of time on the next occasion
            // 次の機会に必ず時間を確認する。
            if (is_mainthread())
                main_manager()->callsCnt = 0;

            if (err != TB::ProbeState::FAIL)
            {
                // Preferable over fetch_add to avoid locking instructions
                // ロック命令を避けるため、fetch_addよりこちらを使う。
                ++tbHits;

                int drawScore = tbConfig.useRule50 ? 1 : 0;

                Value tbValue = VALUE_TB - ss->ply;

                // Use the range VALUE_TB to VALUE_TB_WIN_IN_MAX_PLY to score
                // VALUE_TBからVALUE_TB_WIN_IN_MAX_PLYまでの範囲でスコアを付ける。
                value = wdl < -drawScore ? -tbValue
                      : wdl > drawScore  ? tbValue
                                         : VALUE_DRAW + 2 * wdl * drawScore;

                Bound b = wdl < -drawScore ? BOUND_UPPER
                        : wdl > drawScore  ? BOUND_LOWER
                                           : BOUND_EXACT;

                if (b == BOUND_EXACT || (b == BOUND_LOWER ? value >= beta : value <= alpha))
                {
                    ttWriter.write(posKey, value_to_tt(value, ss->ply), ss->ttPv, b,
                                   std::min(MAX_PLY - 1, depth + 6), Move::none(), VALUE_NONE,
                                   tt.generation());

                    return value;
                }

                if (PvNode)
                {
                    if (b == BOUND_LOWER)
                        bestValue = value, alpha = std::max(alpha, bestValue);
                    else
                        maxValue = value;
                }
            }
        }
    }
#endif

    // When in check, try the TT cutoff before skipping evaluation-based pruning.
    // 王手中もTTによるカットを試してから、静的評価に基づく枝刈りをスキップする。
    if (ss->inCheck)
        goto moves_loop;

    // Use static evaluation difference to improve quiet move ordering
    // 静的評価の差を利用して、静かな手の順序付けを改善します。

	/*
		📝 局面の静的評価値(eval)が得られたので、以下ではこの評価値を用いて各種枝刈りを行なう。
		    王手中、またはTTカットで探索を終了する場合は、ここでは履歴を更新しない。

			1手前が通常の指し手で、王手がかかっておらず、駒を取る指し手でもなかった場合に更新する。
			is_ok()はnull moveを含む特殊な指し手を除外する。
	*/


    if (((ss - 1)->currentMove).is_ok() && !(ss - 1)->inCheck && !priorCapture)
    {
#if STOCKFISH
        int evalDiff = std::clamp(-int((ss - 1)->staticEval + ss->staticEval), -191, 177) + 60;
        mainHistory[~us][((ss - 1)->currentMove).raw()] << evalDiff * 10;
        if (!ttHit && type_of(pos.piece_on(prevSq)) != PAWN
            && ((ss - 1)->currentMove).type_of() != PROMOTION)
            sharedHistory.pawn_entry(pos)[pos.piece_on(prevSq)][prevSq] << evalDiff * 14;
#else
        // やねうら王ではQ8化する。評価差と係数の積はQ16なので65536で割る。
        const int evalDiffQ8 =
          std::clamp(-int((ss - 1)->staticEval + ss->staticEval) * 256, -48896, 45312) + 15360;
        mainHistory[~us][((ss - 1)->currentMove).raw()] << evalDiffQ8 * 2560 / 65536;
        if (!ttHit && type_of(pos.piece_on(prevSq)) != PAWN
            && ((ss - 1)->currentMove).type_of() != PROMOTION)
            sharedHistory.pawn_entry(pos)[pos.piece_on(prevSq)][prevSq]
              << evalDiffQ8 * 3584 / 65536;
#endif
    }

	// -----------------------
    // Step 8. Razoring
    // If eval is really low, skip search entirely and return the qsearch value
    // Step 8. 評価値が低いノードの探索を省略する枝刈り。
    // -----------------------

    // 評価値が非常に低いallNodeでは通常探索を省き、qsearchの値を返す。
    // 詰み探索モードでは、この枝刈りを行わない。

    if (allNode && eval < alpha - 339 * depth && !seekMate)
        return qsearch<NonPV>(pos, ss, alpha, beta);

	// -----------------------
    // Step 9. Futility pruning: child node
    // The depth condition is important for mate finding. It should NOT be tuned.
    // Step 9. Futility枝刈り：子ノード
    // -----------------------

    // 深さの条件は詰みの発見に重要なので、調整対象にしてはならない。

	/*
		📝 このあとの残り探索深さによって、評価値が変動する幅はfutilityMarginだと見積れるので
			evalからこれを引いてbetaより大きいなら、beta cutが出来る。

			ただし、将棋の終盤では評価値の変動の幅は大きくなっていくので、進行度に応じたfutility marginが必要となる。
			過去にはgamePly()を進行度として使う案もあったが、現在の式は残り深さなどを用いる。

			Stockfish9までは、futility pruningを、root node以外に適用していたが、
			Stockfish10でnonPVにのみの適用に変更になった。
	*/

    if (!ss->ttPv && depth < (seekMate ? 6 : 19) && eval >= beta && (!ttData.move || ttCapture)
        && !is_loss(beta) && !is_win(eval))
    {
        Value futilityMult = std::min(45 + depth * 4, 87);
        futilityMult -= 20 * !ss->ttHit;

        Value futilityMargin = futilityMult * depth
                             - (2790 * improving + 316 * opponentWorsening) * futilityMult / 1024
                             + std::abs(correctionValue) / 187260;

        if (eval - futilityMargin >= beta)
#if STOCKFISH
            return (702 * beta + 322 * eval) / 1024;
#else
        {
            // Keep the weights complementary when tuning the blend.
            // SPSAでは重みの合計を1024に保ち、混合によって評価値の範囲が広がるのを防ぐ。
            const int betaWeight = 702;
            return (betaWeight * beta + (1024 - betaWeight) * eval) / 1024;
        }
#endif
    }

	// -----------------------
    // Step 10. Null move search with verification search
    // Step 10. 検証探索を伴うnull move探索
    // -----------------------

    // 静的評価などの条件を満たすcut nodeでは、1手パスしてもbeta以上になるか試す。
    if (cutNode
        && ss->staticEval + 50 * ss->priorNMPFailHigh >= beta - 13 * depth - 46 * improving + 390
        && !excludedMove
#if STOCKFISH
        && pos.non_pawn_material(us)
    // 💡 盤上にpawn以外の駒がある ≒ pawnだけの終盤ではない。
    // 🤔 将棋でもこれに相当する条件が必要かも。
#endif
        && ss->ply >= nmpMinPly
        // Limit dynamic NMP reductions in deeply negative windows.
        // 深い負の探索窓では、評価差に応じたNMPの過大な削減を避ける。閾値は将棋用に調整する。
#if STOCKFISH
        && beta >= -2028
#else
        && beta >= -2000
#endif
    )
    {
#if STOCKFISH
        assert((ss - 1)->currentMove != Move::null());
#else
        ASSERT_LV3((ss - 1)->currentMove != Move::null());
#endif

        // Null move dynamic reduction based on depth
        // Odd threads reduce one ply less
        // 残り深さに基づくnull moveの動的な削減量。
        // 奇数番号のスレッドでは、削減を1手少なくする。

        // Odd threads reduce one ply less; cap the evaluation margin's contribution near the root.
        // 奇数スレッドは1手浅く削減し、ルート付近では評価差による追加削減を制限する。
#if STOCKFISH
        Depth R = 7 + depth / 3 + std::clamp((ss->staticEval - beta) / 261, 0, ss->ply / 2)
                - int(threadIdx & 1);
#else
        // Scale the ply-dependent cap without tuning the basic reduction or its depth divisor.
        // 基本削減量と深さの除数を固定し、plyに応じた上限の強さだけを調整する。
        const int nmpPlyCapQ10 = 512;
        Depth R = 7 + depth / 3
                + std::clamp((ss->staticEval - beta) / 261, 0, ss->ply * nmpPlyCapQ10 / 1024)
                - int(threadIdx & 1);
#endif
        R -= seekMate * R / 2;

        // 💡  null moveなので、王手はかかっていなくて駒取りでもない。
        //     よって、continuationHistory[0(王手かかってない)][0(駒取りではない)][NO_PIECE][SQ_ZERO]
        //
        // 📃 王手がかかっている局面では ⇑の方にある goto moves_loop; によってそっちに行ってるので、
        //     ここでは現局面で手番側に王手がかかっていない = 直前の指し手(非手番側)は王手ではない ことがわかっている。
        //     do_null_move()は、この条件を満たす必要がある。

        do_null_move(pos, ss);

        Value nullValue = -search<NonPV>(pos, ss + 1, -beta, -beta + 1, depth - R, false);

        undo_null_move(pos);

        // Do not return unproven mate or TB scores
        // 証明されていないmate scoreやTB scoreはreturnで返さない。
        if (nullValue >= beta && !is_win(nullValue))
        {
            // 1手パスしてもbetaを上回りそうであることがわかったので
            // これをもう少しちゃんと検証しなおす。

            if (nmpMinPly || depth < 16)
            {
                ++ss->priorNMPFailHigh;
                return nullValue;
            }

            // Recursive verification is not allowed
            // 再帰的な検証は認めていない。
            ASSERT_LV3(!nmpMinPly);

            // Do verification search at high depths, with null move pruning
            // disabled until ply exceeds nmpMinPly.
            // 深い探索では、plyがnmpMinPlyを超えるまでnull move枝刈りを無効化し、検証探索を行う。
            nmpMinPly = ss->ply + 3 * (depth - R) / 4;

            // null moveせず、現在の局面をdepth - Rで再探索してbeta以上になるか検証する。
            //     cutNodeにしない。

            Value v = search<NonPV>(pos, ss, beta - 1, beta, depth - R, false);

            nmpMinPly = 0;

            if (v >= beta)
            {
                ++ss->priorNMPFailHigh;
                return nullValue;
            }
        }
    }

	// ここでimproving計算しなおす。

    improving |= ss->staticEval >= beta;

	// -----------------------
    // Step 11. Internal iterative reductions
    // At sufficient depth, reduce depth for PV/Cut nodes without a TTMove.
    // (*Scaler) Making IIR more aggressive scales poorly.
    // Step 11. 内部反復リダクション
    // -----------------------


    // 十分な探索深さがある場合、置換表（TTMove）に手がないPVノードやCutノードについては探索深さを削減する。
    //（*Scaler）IIR をよりアグレッシブにすると、スケーリング効率が悪化する。

    if (!ss->followPV && !allNode && depth >= 6 && !ttData.move)
        depth--;
        
	// -----------------------
    // Step 12. ProbCut
    // If we have a good enough capture (or queen promotion) and a reduced search
    // returns a value much above beta, we can (almost) safely prune the previous move.
    // Step 12. 浅い予備探索による確率的な枝刈り。
    // -----------------------


	// 十分に良い駒取り（またはクイーン昇格）があり、
    // (残り探索深さを)削減された探索でbetaを大幅に上回る値が返される場合、
    // 直前の手を（ほぼ）安全に枝刈りできます。

    // probCutに使うbeta値。
    probCutBeta = beta + 242 - 66 * improving;

    // If value from transposition table is lower than probCutBeta, don't attempt
    // probCut there
    // 置換表から得た値が probCutBeta より低い場合は、そこで probCut を試みない。
    if (depth >= 3 && !is_decisive(beta) && !(is_valid(ttData.value) && ttData.value < probCutBeta))
    {
#if STOCKFISH
        assert(probCutBeta < VALUE_INFINITE && probCutBeta > beta);
#else
        ASSERT_LV3(probCutBeta < VALUE_INFINITE && probCutBeta > beta);
#endif

#if STOCKFISH
        MovePicker mp(pos, ttData.move, probCutBeta - ss->staticEval, &captureHistory);
#else
        MovePicker mp(pos, ttData.move, probCutBeta - ss->staticEval, &captureHistory,
                      search_options.generate_all_legal_moves);
#endif

        Depth      probCutDepth = depth - (improving ? 5 : 3);

		// 💡 試行回数は2回(cutNodeなら4回)までとする。(よさげな指し手を3つ試して駄目なら駄目という扱い)
        //     cf. Do move-count pruning in probcut : https://github.com/official-stockfish/Stockfish/commit/b87308692a434d6725da72bbbb38a38d3cac1d5f

        while ((move = mp.next_move()) != Move::none())
        {
            ASSERT_LV3(move.is_ok());
            ASSERT_LV5(pos.pseudo_legal_s<true>(move) && pos.legal_promote(move) && pos.legal(move));

            if (move == excludedMove)
                continue;

            capture = pos.capture_stage(move);
            assert(capture);

            do_move(pos, move, pos.gives_check(move), capture, *ss);

            // Perform a preliminary qsearch to verify that the move holds
            // この指し手がよさげであることを確認するための予備的なqsearch

            value = -qsearch<NonPV>(pos, ss + 1, -probCutBeta, -probCutBeta + 1);

            // If the qsearch held, perform the regular search
            // qsearch が維持された場合、通常の探索を実行する

            if (value >= probCutBeta && probCutDepth > 0)
                value = -search<NonPV>(pos, ss + 1, -probCutBeta, -probCutBeta + 1, probCutDepth,
                                       !cutNode);

            undo_move(pos, move);

            if (value >= probCutBeta)
            {
                // Save ProbCut data into transposition table
                // ProbCutのdataを置換表に保存する。

				ttWriter.write(posKey, value_to_tt(value, ss->ply), ss->ttPv, BOUND_LOWER,
                               probCutDepth + 1, move, unadjustedStaticEval, tt.generation());

                if (!is_decisive(value))
                    return value - (probCutBeta - beta);
            }
        } // end of while
          // whileループの終わり。
    }

moves_loop:  // When in check, search starts here
			 // 王手がかかっている局面では、探索はここから始まる。

	// -----------------------
    // Step 13. A small ProbCut idea
    // Step 13. 小規模なProbCutの考え方
    // -----------------------

    probCutBeta = beta + 404;
    if ((ttData.bound & BOUND_LOWER) && ttData.depth >= depth - 4 && ttData.value >= probCutBeta
        && !is_decisive(beta) && is_valid(ttData.value) && !is_decisive(ttData.value) && !seekMate)
        return probCutBeta;

	// -----------------------
    // 🚀 moves loopに入る前の準備
    // -----------------------

    // contHist[i]は、i+1手前の指し手に対応するcontinuation historyを指す。
    // MovePickerの指し手の採点に使用する。

    const PieceToHistory* contHist[] = {
      (ss - 1)->continuationHistory, (ss - 2)->continuationHistory, (ss - 3)->continuationHistory,
      (ss - 4)->continuationHistory, (ss - 5)->continuationHistory, (ss - 6)->continuationHistory};


#if STOCKFISH
    MovePicker mp(pos, ttData.move, depth, &mainHistory, &lowPlyHistory, &captureHistory, contHist,
                  &sharedHistory, ss->ply);
#else
    MovePicker mp(pos, ttData.move, depth, &mainHistory, &lowPlyHistory, &captureHistory, contHist,
                  &sharedHistory, ss->ply, search_options.generate_all_legal_moves);
#endif

    value = bestValue;

	// 除外手やルートの探索対象外を除く、合法な候補手の数。枝刈りされた手も含む。
    int moveCount = 0;

	// -----------------------
    // Step 14. Loop through all legal moves until no moves remain
    // or a beta cutoff occurs.
    // Step 14. 合法手をすべてループし、手がなくなるか
    //          もしくはbetaカットオフが発生するまで繰り返します。
    // -----------------------

    // MovePickerが返す指し手は合法性を満たす。

    while ((move = mp.next_move()) != Move::none())
    {
        ASSERT_LV3(move.is_ok());
        ASSERT_LV5(pos.pseudo_legal_s<true>(move) && pos.legal_promote(move) && pos.legal(move));

        if (move == excludedMove)
            continue;

        // At root obey the "searchmoves" option and skip moves not listed in Root
        // Move List. In MultiPV mode we also skip PV moves that have been already
        // searched and those of lower "TB rank" if we are in a TB root position.

        // ルートで "searchmoves" オプションに従い、Root Move Listにリストされていない手をスキップします。
        // MultiPVモードでは、既に検索されたPVの手や、TBルート位置にいる場合のTBランクが低い手も
        // スキップします。

        // 💡 root nodeでは、rootMoves()の集合に含まれていない指し手は探索をスキップする。

        // 将棋ではpvLast == rootMoves.size()なので、終端はrootMoves.end()と同じ。
        if (rootNode && !std::count(rootMoves.begin() + pvIdx, rootMoves.begin() + pvLast, move))
            continue;

        // 除外手やrootの探索対象外を除いた候補を数える。後続の枝刈り前に加算する。
        ss->moveCount = ++moveCount;

// 🤔 Stockfish本家のこの読み筋の出力、細かすぎるので時間をロスする。しないほうがいいと思う。
#if STOCKFISH

        if (rootNode && is_mainthread() && nodes > NODES_LIMIT_OUTPUT)
            main_manager()->updates.onIter(
              {depth, UCIEngine::move(move, pos.is_chess960()), moveCount + pvIdx});
#endif

        // 💡 次のnodeのpvをクリアしておく。

        if (PvNode)
            (ss + 1)->pv = nullptr;

        // -----------------------
        //      extension
        //      探索の延長
        // -----------------------

        // 今回延長する残り探索深さ
        extension = 0;

        // 今回捕獲する駒
        capture    = pos.capture_stage(move);

        // 今回移動させる駒(移動後の駒)
        movedPiece = pos.moved_piece(move);

        // 今回の指し手で王手になるかどうか
        givesCheck = pos.gives_check(move);

        // Calculate new depth for this move
        // 今回の指し手に関して新しいdepth(残り探索深さ)を計算する。
        newDepth = depth - 1;

        // reduction()は1024倍した削減量を返す。
        int r = reduction(improving, depth, moveCount);

        // Decrease reduction for PvNodes
        // PVノードの削減量を小さくする。
        // この割引はaspiration windowの幅には依存しない。
        if (PvNode)
            r -= 532;

        // Increase reduction for ttPv nodes
        // (*Scaler) Larger values scale well.

        // ttPv ノードに対する減少量を増やす（*Scaler）
		// 大きな値のほうがスケールしやすい。

		// 📝
        //   短い持ち時間制限では、より小さい値、あるいは負の値のほうが望ましい
        //   長い持ち時間制限では、より大きい値のほうが望ましい

        if (ss->ttPv)
            r += 958;

        // -----------------------
        // Step 15. Pruning at shallow depths.
        // Depth conditions are important for mate finding.
        // Step 15. 浅い深さでの枝刈り
        // -----------------------

        // (残り探索)深さの条件は詰みを見つける上で重要である

        // 📊 【計測資料 7.】 浅い深さでの枝刈りを行なうときに王手がかかっていないことを条件に入れる/入れない

#if STOCKFISH
        if (!rootNode && pos.non_pawn_material(us) && !is_loss(bestValue))
#else
        if (!rootNode && !is_loss(bestValue))
#endif
        {
            // Skip quiet moves if movecount exceeds our threshold
            // movecountが閾値を超えた場合、quietの手をスキップします

            if (moveCount >= (3 + depth * depth) / (2 - improving))
                mp.skip_quiet_moves();

            // Reduced depth of the next LMR search
            // 次のLMR探索における減らさたあとの深さ

            // rは1024倍されているので注意。
            int lmrDepth = newDepth - r / 1024;

            if (capture || givesCheck)
            {
                Piece capturedPiece = pos.piece_on(move.to_sq());
                int   captHist = captureHistory[movedPiece][move.to_sq()][type_of(capturedPiece)];

                // Futility pruning for captures
                // 駒を取る指し手に対するfutility枝刈り

                if (!givesCheck && lmrDepth < 8)
                {
                    // 🤔 StockfishのPieceValue[]より、捕獲価値に成りの増分も加えた値のほうが、
                    //     より正確な評価ではないか？

                    Value futilityValue = ss->staticEval + 234 + 238 * lmrDepth
                                        + PieceValue[capturedPiece] + 117 * captHist / 1024;

                    if (futilityValue <= alpha)
                        continue;
                }

                // SEE based pruning for captures and checks.
                // Avoid pruning sacrifices of our last piece for stalemate.
                // 駒取りや王手に対するSEE（静的交換評価）に基づく枝刈り
				// ステイルメイト（引き分け）を狙うために、最後の駒を犠牲にする手の枝刈りは避ける

                int margin = 173 * depth + captHist * 33 / 1024;
#if STOCKFISH
				if ((alpha >= VALUE_DRAW || pos.non_pawn_material(us) != PieceValue[movedPiece])
#else
				// 🤔 pos.non_pawn_material(us) != PieceValue[movedPiece]に相当する条件は何だろう？
				//     歩以外の駒割がmovedPieceの駒割というのは、駒が盤上にたくさん残っている感じだろうか。

                if (alpha >= VALUE_DRAW
#endif
                    && !pos.see_ge(move, -margin))
                    continue;

            }
            else if (!ss->followPV || !PvNode)
            {
                int history = (961 * (*contHist[0])[movedPiece][move.to_sq()]
                               + 923 * (*contHist[1])[movedPiece][move.to_sq()]
                               + 1012 * sharedHistory.pawn_entry(pos)[movedPiece][move.to_sq()])
                            / 1024;

                // Continuation history based pruning
                // Continuation historyに基づいた枝刈り(historyの値が悪いものに関してはskip)

                if (history < -4346 * depth)
                    continue;

                history += 69 * mainHistory[us][move.raw()] / 32;

				// (*Scaler): Generally, lower divisors scale well
				// （*Scaler）一般に、除数が小さいほど長い持ち時間でスケールしやすい。

                lmrDepth += history / lmr_divisor(depth);

                Value futilityValue =
                  ss->staticEval + 112 * lmrDepth + 86 * (ss->staticEval > alpha) + 152;

                // Futility pruning: parent node
                // (*Scaler): Generally, more frequent futility pruning scales well

                // Futility枝刈り: 親ノード
                // (*Scaler): 一般的に、より頻繁な無駄枝刈りはよくスケールする

                // 📝 親nodeの時点で子nodeを展開する前にfutilityの対象となりそうなら枝刈りしてしまう。
                // 🤔 パラメーター調整の係数を調整したほうが良いのかも知れないが、
                // 　  ここ、そんなに大きなEloを持っていないので、調整しても…。

                if (!ss->inCheck && lmrDepth < 12 && futilityValue <= alpha)
                {
                    if (bestValue <= futilityValue && !is_win(futilityValue))
                        bestValue = futilityValue;
                    continue;
                }

                /*
				   ⚠ 以下のLMRまわり、棋力に極めて重大な影響があるので枝刈りを入れるかどうかを含めて慎重に調整すべき。
				       将棋ではseeが負の指し手もそのあと詰むような場合があるから、あまり無碍にも出来ないようだが…。
				*/

                // 📊【計測資料 20.】SEEが負の指し手を枝刈りする/しない

                lmrDepth = std::max(lmrDepth, 0);

                // Prune moves with negative SEE
                // 負のSEEを持つ指し手を枝刈りする
                // 💡 lmrDepthの2乗に比例するのでこのパラメーターの影響はすごく大きい。

                if (!pos.see_ge(move, -25 * lmrDepth * lmrDepth))
                    continue;
            }
        }

		// -----------------------
        // Step 16. Singular Extensions
        // Step 16. Singular extension（探索の延長）
        // -----------------------

        // Step 16. Singular Extensions
        //
        // We check for "only moves": if one move fails high on (alpha, beta) but all
        // others fail low on (alpha-s, beta-s), then that move is singular. Singular
        // moves are extended to better estimate the result of the (putatively)
        // forced line. If it's non-singular, we may do some pruning or reduction.
        //
        // Recursive excluded search is avoided. The `excludedMove` mechanism
        // was historically a hack and remains a bit fragile.
        //
        // (*Scaler) Generally, higher singularBeta (i.e closer to ttValue)
        // and lower extension margins scale well.
        // Step 16. Singular extension（特異な指し手の延長）。
        // ある1手が(alpha, beta)でfail highし、他のすべての手が(alpha-s, beta-s)でfail lowするかを調べる。
        // そのような手を延長し、ほぼ強制された手順をより正確に評価する。
        // 特異な手でなければ、枝刈りや深さ削減を行うことがある。
        // 再帰的な除外探索は避ける。excludedMoveの仕組みは歴史的な便法で、今も扱いに注意が必要である。
        // （*Scaler）一般に、singularBetaがttValueに近く、延長マージンが小さいほどスケールしやすい。
		/*
			📃 旧版Stockfishではmargin = 2 * depthだったが、
				将棋だと1手以外はすべてそれぐらい悪いことは多々あり、
				ほとんどの指し手がsingularと判定されてしまう。
				これでは効果がないので、1割ぐらいの指し手がsingularとなるぐらいの係数に調整する。
		
			💡 singular延長で強くなるのは、あるnodeで1手だけが特別に良い場合、
				相手のプレイヤーもそのnodeではその指し手を選択する可能性が高く、
				それゆえ、相手のPVもそこである可能性が高いから、そこを相手よりわずかにでも
				読んでいて詰みを回避などできるなら、その相手に対する勝率は上がるという理屈。

				いわば、0.5手延長が自己対戦で(のみ)強くなるのの拡張。
				そう考えるとベストな指し手のスコアと2番目にベストな指し手のスコアとの差に
				応じて1手延長するのが正しいのだが、2番目にベストな指し手のスコアを
				小さなコストで求めることは出来ないので…。

			📝 ifの条件式に !excludedMove があるのは、再帰的なsingular延長を除外するため。
		*/

		// singular延長をするnodeであるか。
        if (!rootNode && move == ttData.move && !excludedMove && depth >= 6 + ss->ttPv
            && is_valid(ttData.value) && !is_decisive(ttData.value) && (ttData.bound & BOUND_LOWER)
            && ttData.depth >= depth - 3 && !is_shuffling(move, ss, pos) && !seekMate)
        {
            /*
				💡 このnodeについてある程度調べたことが置換表によって証明されている。(ttMove == moveなのでttMove != Move::none())
				    (そうでないとsingularの指し手以外に他の有望な指し手がないかどうかを調べるために
					null window searchするときに大きなコストを伴いかねないから。)
			*/

            //  📍 このmargin値は評価関数の性質に合わせて調整されるべき。

            Value singularBeta =
              ttData.value - (947 * depth + 970 * (ss->ttPv && !PvNode) * depth) / 1024;
            Depth singularDepth = newDepth / 2;

            // 💡 move(ttMove)の指し手を以下のsearch()での探索から除外。

            ss->excludedMove = move;

            // 📝 局面はdo_move()で進めずにこのnodeから浅い探索深さで探索しなおす。
            //     浅いdepthでnull windowなので、すぐに探索は終わるはず。

            value = search<NonPV>(pos, ss, singularBeta - 1, singularBeta, singularDepth, cutNode);
            ss->excludedMove = Move::none();

            // 💡 置換表の指し手以外がすべてfail lowしているならsingular延長確定。
            //    (延長され続けるとまずいので何らかの考慮は必要)

            if (value < singularBeta)
            {
				int corrValAdj   = std::abs(correctionValue) / 201447;
                int doubleMargin = -2 + 191 * PvNode - 161 * !ttCapture - corrValAdj
                                 - 383 * ttMoveHistory / 32768 - (ss->ply > rootDepth) * 37;
                int tripleMargin = 70 + 267 * PvNode - 198 * !ttCapture + 79 * ss->ttPv - corrValAdj
                                 - (ss->ply > rootDepth) * 42;

                // 📝 2重延長を制限して探索の組合せ爆発を回避する必要がある。

                extension =
                    1 + (value < singularBeta - doubleMargin) + (value < singularBeta - tripleMargin);

                depth++;
            }

            // Multi-cut pruning
            // Our ttMove is assumed to fail high based on the bound of the TT entry,
            // and if after excluding the ttMove with a reduced search we fail high
            // over the original beta, we assume this expected cut-node is not
            // singular (multiple moves fail high), and we can prune the whole
            // subtree by returning a softbound.

            // マルチカット枝刈り
            // 私たちのttMoveはfail highすると想定されており、
            // 今、ttMoveなしの(この局面でttMoveの指し手を候補手から除外した)、
            // reduced search(探索深さを減らした探索)でもfail highしました。
            // したがって、この予想されるカットノードはsingular(1つだけ傑出した指し手)ではないと想定し、
            // 複数の手がfail highすると考え、softboundを返すことで全サブツリーを枝刈りすることができます。

            /*
				📓 訳注
            
				 cut-node  : αβ探索において早期に枝刈りできるnodeのこと。
							 つまり、searchの引数で渡されたbetaを上回ることがわかったのでreturnできる(これをbeta cutと呼ぶ)
							 できるようなnodeのこと。
            
				 softbound : lowerbound(下界)やupperbound(上界)のように真の値がその値より大きい(小さい)
							 ことがわかっているような値のこと。

			*/

            else if (value >= beta && !is_decisive(value))
            {
                ttMoveHistory << -396 - 102 * depth;

                if (!ss->inCheck && value > ss->staticEval)
                {
                    const int bonus =
                      std::clamp(int(value - ss->staticEval) * 704 / 1024,
                                 -CORRECTION_HISTORY_LIMIT / 4, CORRECTION_HISTORY_LIMIT / 4);
                    update_correction_history(pos, ss, *this, 1098 * bonus / 1024);
                }
                return value;
            }

            // Negative extensions
            // If other moves failed high over (ttValue - margin) without the
            // ttMove on a reduced search, but we cannot do multi-cut because
            // (ttValue - margin) is lower than the original beta, we do not know
            // if the ttMove is singular or can do a multi-cut, so we reduce the
            // ttMove in favor of other moves based on some conditions:

            // 負の延長
            // もしttMoveを使用せずに(ttValue - margin)以上で他の手がreduced search
            // (簡略化した探索)で高いスコアを出したが、(ttValue - margin)が元のbetaよりも
            // 低いためにマルチカットを行えない場合、
            // ttMoveがsingularかマルチカットが可能かはわからないので、
            // いくつかの条件に基づいて他の手を優先してttMoveを減らします：


            // If the ttMove is assumed to fail high over current beta or
            // if we are on a cutNode
            // ttMoveが現在のbetaを超えると見込まれる場合、またはcutNodeである場合。
            else if (ttData.value >= beta || cutNode)
                extension = -3;

        }

        // Count the move itself in the root effort.
        // ルートのeffortには、この着手自身による1ノードも含める。
        u64 nodeCount = rootNode ? u64(nodes) : 0;

		// -----------------------
        // Step 17. Make the move
        // Step 17. 指し手を進める
        // -----------------------

		// 指し手で1手進める
        do_move(pos, move, givesCheck, capture, *ss);

        // Add extension to new depth
        // 求まった延長する手数を新しいdepthに加算

		newDepth += extension;


        // Step 18. Compute and apply late moves reductions/extensions (LMR)
        // Step 18. 遅い指し手の削減量／延長量を計算し、適用する（LMR）
        // -----------------------

        // Decrease reduction for PvNodes (*Scaler)
        // Pv Nodesに対してreductionを減らす(*Scaler)

#if STOCKFISH
        if (ss->ttPv)
            r -= 3188 + PvNode * 986 + (is_valid(ttData.value) && ttData.value > alpha) * 889
               + (ttData.depth >= depth) * (834 + cutNode * 933);
#else

		if (ss->ttPv)
            r -= 3188 + PvNode * 986 + (ttData.value > alpha) * 889
               + (ttData.depth >= depth) * (834 + cutNode * 933);

#endif

        // These reduction adjustments have no proven non-linear scaling
        // これらの減少量調整には、非線形スケーリングの有効性が証明されていません

        // Base reduction offset to compensate for other tweaks
        // 他の調整を補償する、削減量の基準オフセット。
        r += 696;

        r -= moveCount * 70;
        r -= std::abs(correctionValue) / 25622;

        // Increase reduction for cut nodes
        // カットノードのreductionを増やす

		/*
			💡 cut nodeにおいてhistoryの値が悪い指し手に対してはreduction量を増やす。
			    PVnodeではIID時でもcutNode == trueでは呼ばないことにしたので、
			        if (cutNode)という条件式は暗黙に && !PvNode を含む。

			📊 【計測資料 18.】cut nodeのときにreductionを増やすかどうか。
		*/

        if (cutNode)
            r += 4267 + 1031 * !ttData.move;

        // Increase reduction if ttMove is a capture
        // ttMove が捕獲する指し手なら、reductionを増やす

        if (ttCapture)
            r += 1057;

        // Increase reduction if next ply has a lot of fail high
        // 次の手でfail highが多い場合、reductionを増やす

        if ((ss + 1)->cutoffCnt > 1)
            r += 257 + 1061 * ((ss + 1)->cutoffCnt > 2) + 1154 * allNode;

        // For first picked move (ttMove) reduce reduction
        // 最初に選ばれた指し手（ttMove）ではreductionを減らす

        else if (move == ttData.move)
            r -= 1909;

        if (capture)
            ss->statScore =
              (973 * int(PieceValue[pos.captured_piece()])
               + 124 * captureHistory[movedPiece][move.to_sq()][type_of(pos.captured_piece())])
              / 128;
        else
            ss->statScore =
              (2236 * mainHistory[us][move.raw()] + 1160 * (*contHist[0])[movedPiece][move.to_sq()]
               + 1082 * (*contHist[1])[movedPiece][move.to_sq()])
              / 1024;

        // Decrease/increase reduction for moves with a good/bad history
        // 良い/悪い履歴を持つ手に対して、reductionを減らす/増やす

        r -= ss->statScore * 429 / 4096;

        // Reduce less when a quiet move must recover a deficit against alpha.
        // quietな手ではalphaと評価値の差も削減量に反映する。決着値は除外する。
        if (!capture && !is_decisive(alpha))
            r += 3 * std::clamp(alpha - eval, -64, 96);

        // Scale up reductions for expected ALL nodes
        // ALLノードと見込まれるノードでは、削減量を増やす。
        if (allNode)
            r += r * 268 / (256 * depth + 286);

		// -----------------------
		/*
			📓 reduction(削減)とは、depthを減らした探索のこと。
		        late move(遅い指し手)とは、このnodeでMovePickerで生成されたのが、あとのほうの指し手のこと。
		        Late Move Reductionは、遅い指し手の削減を意味していて、LMRと略される。
		*/

        // When seeking a mate, reduce non-checking moves more and checking moves less
        // 詰み探索モードでは、王手でない手の削減を増やし、王手の削減を減らす。
        if (seekMate && r > 0)
            r += (givesCheck ? -r : r) / 4;

        // Apply the computed LMR
        // 計算したLMRを適用する。
        if (depth >= 2 && moveCount > 1)
        {
            /*
			  💡 depthを減らして探索させて、その指し手がfail highしたら元のdepthで再度探索する。
			      moveCountが大きいものなどは探索深さを減らしてざっくり調べる。
			      alpha値を更新しそうなら(fail highが起きたら)、full depthで探索しなおす。
			*/

            // In general we want to cap the LMR depth search at newDepth, but when
            // reduction is negative, we allow this move a limited search extension
            // beyond the first move depth. To avoid search explosion, extensions
            // are not allowed deep, relative to rootDepth, in the search tree.
            // LMR探索の深さは原則newDepthまでとするが、削減量が負なら、
            // 最初の手より限定的に深く探索することを許す。探索の膨張を避けるため、
            // ルート深さに対して十分深い位置では、この延長を認めない。
            Depth d =
              std::max(1, newDepth + std::min(-r / 1024, ss->ply < 2 * rootDepth ? 2 : 0)) + PvNode;

            ss->reduction = newDepth - d;
            value         = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, d, true);
            ss->reduction = 0;

            // Do a full-depth search when reduced LMR search fails high
            // (*Scaler) Shallower searches here don't scale well
            // (*Scaler) ここで浅く探索する変更は、長時間の対局条件で効果が伸びにくい。
            // 深さを減らした LMR 探索がfail highを出した場合は、full depth(元の探索深さ)で探索を行う

                    // (*Scaler) Shallower searches here don't scale well
            // (*Scaler) ここで浅く探索する変更は、長時間の対局条件で効果が伸びにくい。
            // （*Scaler）ここで浅い探索を増やしても(長い持ち時間では)うまくスケールしない

            if (value > alpha)
            {
                // Adjust full-depth search based on LMR results - if the result was
                // good enough search deeper, if it was bad enough search shallower.
                // LMRの結果に基づいて完全な探索深さを調整します -
                // 結果が十分に良ければ深く探索し、十分に悪ければ浅く探索します。

                const bool doDeeperSearch    = d < newDepth && value > bestValue + 58;
                const bool doShallowerSearch = value < bestValue + 8;

                newDepth += doDeeperSearch - doShallowerSearch;

                if (newDepth > d)
                    value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, newDepth, !cutNode);

                // Post LMR continuation history updates
                // LMR後のcontinuation historyの更新

                update_continuation_histories(ss, movedPiece, move.to_sq(), 1305);
            }
        }

		// -----------------------
        // Step 19. Full-depth search when LMR is skipped
        // Step 19. LMRを省略した場合の完全な探索
        // -----------------------

        else if (!PvNode || moveCount > 1)
        {
            // Increase reduction if ttMove is not present
            // ttMoveが存在しない場合、削減を増やします。

            if (!ttData.move)
                r += 1244;

            // If expected reduction is high, we reduce search depth here
            // 予想される削減量が大きい場合は、ここで探索深さを減らす。

			value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha,
                                   newDepth - (r > 5114) - (r > 5309 && newDepth > 2), !cutNode);
		}

        // Step 20. For PV nodes only, do a full PV search on the first move
        // or after a fail high, otherwise let the parent node fail low with
        // value <= alpha and try another move.
        // Step 20. PVノードでは、最初の手またはfail highした手について完全なPV探索を行う。
        // それ以外はvalue <= alphaのfail lowを親へ返し、親は別の手を試す。

		/*
		   📓 PV nodeにおいては、full depth searchがfail highしたならPV nodeとしてsearchしなおす。
               ただし、value >= betaなら、正確な値を求めることにはあまり意味がないので、
		       これはせずにbeta cutしてしまう。
		*/

        if (PvNode && (moveCount == 1 || value > alpha))
        {
            // 次のnodeのPVポインターはこのnodeのpvバッファを指すようにしておく。
            (ss + 1)->pv = &pv;
            (ss + 1)->pv->clear();

            // Extend 1-move PVs and moves from transposition table if we are
            // about to dive into qsearch. Decisive score handling improves
            // mate finding and retrograde analysis.
            // qsearchへ入る直前なら、1手だけの読み筋や置換表の手を延長する。
            // 決着値の扱いを考慮することで、詰みの発見や逆向きの解析を改善する。
            if ((rootNode && rootDepth >= 2)
                || (move == ttData.move
                    && ((is_valid(ttData.value) && is_decisive(ttData.value) && ttData.depth > 0)
                        || ttData.depth > 1)))
                newDepth = std::max(newDepth, 1);

			// 📝 full depthで探索するときはcutNodeにしてはいけない。
            value = -search<PV>(pos, ss + 1, -beta, -alpha, newDepth, false);
        }

		// -----------------------
        // Step 21. Undo move
        // Step 21. 指し手を戻す
        // -----------------------

		undo_move(pos, move);

#if STOCKFISH
        assert(value > -VALUE_INFINITE && value < VALUE_INFINITE);
#else
		ASSERT_LV3(value > -VALUE_INFINITE && value < VALUE_INFINITE);
#endif

		// -----------------------

        // Step 22. Check for a new best move
        // If a stop occurred, the value of the search cannot be trusted,
        // and we return immediately without updating the best move,
        // principal variation or transposition table.
        // Step 22. 新しい最善手を確認する。探索が停止された場合、その戻り値は信用できないため、
        // 最善手・PV・置換表を更新せず、直ちに戻る。

        if (threads.stop.load(std::memory_order_relaxed))
            return VALUE_ZERO;

		// -----------------------
        //  root node用の特別な処理
        // -----------------------

        if (rootNode)
        {
            RootMove& rm = *std::find(rootMoves.begin(), rootMoves.end(), move);

			/*
				📓
					effort           : このRootMoveのために探索したnode数
					averageScore     : この指し手のスコアの移動平均。
					meanSquaredScore : 符号付き二乗値score * abs(score)の移動平均。

					スコアの移動平均はaspiration windowの中心と幅に用いる。
					effortは最善手への探索集中度による時間配分などに用いる。
			*/

            // rootでこのRootMovesの指し手に対して探索したnode数を加算。
			rm.effort += nodes - nodeCount;

            u64 N      = nodes - nodeCount;
            u64 E_prev = std::max(u64(1), rm.effort - N);

            // Exponential moving average parameters for root move
            // ルート手の探索ノード数に応じて、スコアの指数移動平均の重みを変える。
            constexpr u64 Scale          = 32;
            constexpr u64 ChiNumerator   = 3;
            constexpr u64 ChiDenominator = 2;   // Chi = 3/2 = 1.5
            constexpr u64 MinWeight      = 12;  // 37.5% minimum weight
                                                // 重みの下限は37.5%。
            constexpr u64 MaxWeight      = 24;  // 75% maximum weight
                                                // 重みの上限は75%。

            u64 w     = std::clamp((Scale * N * ChiDenominator)
                                     / (N * ChiDenominator + ChiNumerator * E_prev),
                                   MinWeight, MaxWeight);
            u64 w_mss = std::min(w, u64(16));
            i64 v2    = i64(value) * std::abs(value);

            if (rm.averageScore == -VALUE_INFINITE)
                rm.averageScore = value;
            else
                rm.averageScore = Value((value * w + rm.averageScore * (Scale - w)) / Scale);

            if (rm.meanSquaredScore == -VALUE_INFINITE * VALUE_INFINITE)
                rm.meanSquaredScore = value * std::abs(value);
            else
                rm.meanSquaredScore =
                  Value((v2 * w_mss + int64_t(rm.meanSquaredScore) * (Scale - w_mss)) / Scale);

            // PV move or new best move?
            // PVの指し手か、新しいbest moveか？

            if (moveCount == 1 || value > alpha)
            {
                // 💡 root nodeにおいてPVの指し手または、α値を更新した場合、スコアをセットしておく。
                //    (iterationの終わりでsortするのでそのときに指し手が入れ替わる。)

                rm.score = rm.uciScore = value;
                rm.selDepth            = selDepth;
                rm.unset_inexact();

                if (value >= beta)
                {
                    rm.inexactLower = true;
                    rm.uciScore        = beta;
                }
                else if (value <= alpha)
                {
                    rm.inexactUpper = true;
                    rm.uciScore        = alpha;
                }

				// 📝 PVは変化するはずなのでいったんリセットしている。
                rm.pv.resize(1);

				// 📝 1手進めたのだから、何らかPVを持っているはず。
                ASSERT_LV3((ss + 1)->pv);

				// 📝 RootでPVが変わるのは稀なのでここがちょっとぐらい重くても問題ない。
                //     新しく変わった指し手の後続のpvをRootMoves::pvにコピーしてくる。

                for (Move pvMove : *(ss + 1)->pv)
                    rm.pv.push_back(pvMove);

                // We record how often the best move has been changed in each iteration.
                // This information is used for time management. In MultiPV mode,
                // we must take care to only do this for the first PV line.

				// 各イテレーションで最善手がどのくらいの頻度で変化したかを記録します。
                // この情報は時間管理に使用されます。MultiPV モードでは、
                // 最初の PV ラインに対してのみこれを行うよう注意する必要があります。

				// ⚠ !thisThread->pvIdx という条件を入れておかないとMultiPVで
                //     time managementがおかしくなる。

                if (moveCount > 1 && !pvIdx)
                    ++bestMoveChanges;
            }
            else
                // All other moves but the PV are set to the lowest value: this
                // is not a problem when sorting because the sort is stable and the
                // move position in the list is preserved -- just the PV is pushed up.

				// PV以外のすべての手は最低値に設定されます。
                // これはソート時に問題とならないです。
                // なぜなら、ソートは安定しており、リスト内の手の位置は保持されているからです
                // - PVだけが上に押し上げられます。

                rm.score = -VALUE_INFINITE;

				/*
					📓 root nodeにおいてα値を更新しなかったのであれば、この指し手のスコアを
						-VALUE_INFINITEにしておく。
						こうしておかなければ、stable_sort() しているにもかかわらず、
						前回の反復深化のときの値との 大小比較してしまい指し手の順番が
						入れ替わってしまうことによるオーダリング性能の低下がありうる。
				*/

        }

		// -----------------------
        //  alpha値の更新処理
        // -----------------------

        // If we have an alternative move equal in value to the current bestmove,
        // we sometimes promote it to bestmove by pretending it just exceeds
        // alpha (but not beta).
        // 現在の最善手と同じ評価値の別の手があるとき、betaは超えない範囲で
        // alphaをわずかに超えたことにし、ときどきその手を最善手へ昇格させる。

        int inc = (value == bestValue && ss->ply + 2 >= rootDepth && (int(nodes) & 14) == 0
                   && !is_win(std::abs(value) + 1));

        if (value + inc > bestValue)
        {
            bestValue = value;

            if (value + inc > alpha)
            {
                bestMove = move;

                // Update PV even in fail-high case

                // fail-highのときにもPVを更新する。

                if (PvNode && !rootNode)
                    ss->pv->update(move, (ss + 1)->pv);

                if (value >= beta)
                {
					// (*Scaler) Infrequent and small updates scale well
					// （*Scaler）まれで、小さな更新はスケールする。

                    ss->cutoffCnt += (extension < 2) || PvNode;
#if STOCKFISH
                    assert(value >= beta);  // Fail high
#else
                    ASSERT_LV3(value >= beta);  // Fail high
#endif

					/*
						📓 value >= beta なら fail high(beta cut)
							また、non PVであるなら探索窓の幅が0なのでalphaを更新した時点で、
							value >= betaが言えて、beta cutである。
					*/
                    break;
                }

                // Reduce other moves if we have found at least one score improvement
                // 少なくとも1つのスコアの改善が見られた場合、他の手(の探索深さ)を削減します。

                if (depth > 3 && depth < 12 && !is_decisive(value))
                    depth -= 3;

				ASSERT_LV3(depth > 0);
                alpha = value;  // Update alpha! Always alpha < beta
                                // alpha値を更新! つねに alpha < beta

				/*
					💬 このとき相手からの詰みがあるかどうかを
					    調べるなどしたほうが良いならここに書くべし。
				*/
            }
        }

        // If the move is worse than some previously searched move,
        // remember it, to update its stats later.

		// その手が以前に探索された他の手よりも悪い場合、
        // 後でその統計を更新するために記憶しておきます。

        // capturesSearched : 探索した、駒を捕獲する指し手
        // quietsSearched   : 探索した、駒を捕獲しない指し手
        if (move != bestMove && moveCount <= SEARCHEDLIST_CAPACITY)
            (capture ? capturesSearched : quietsSearched).push_back(move);
    } // end of while
      // whileループの終わり。

	// -----------------------
    // Step 23. Check for mate and stalemate, otherwise update best move and history stats
    // Step 23. 詰み・ステイルメイトを確認し、それ以外は最善手と履歴の統計を更新する
    // -----------------------

#if STOCKFISH
    assert(moveCount || !ss->inCheck || excludedMove || !MoveList<ALL>(pos).size());
#else
	// このStockfishのassert、合法手を生成しているので重すぎる。良くない。
    ASSERT_LV5(moveCount || !ss->inCheck || excludedMove || !MoveList<LEGAL_ALL>(pos).size());
#endif

    // Adjust best value for fail high cases
    // fail highの場合に最良値を調整する

    if (bestValue >= beta && !is_decisive(bestValue) && !is_decisive(alpha))
        bestValue = (bestValue * depth + beta) / (depth + 1);

    // All legal moves have been searched: if there are no legal moves, it
    // must be a mate or a stalemate (just a fail low score if we are in a
    // singular extension search).
    // すべての合法手を探索済みなので、合法手がなければ詰みかステイルメイトである。
    // singular extensionの除外探索中なら、単にfail lowのスコアを返す。
    // 将棋ではステイルメイトも負けとして扱う。
    // betaカットオフ時は全手を探索していないが、その場合moveCountは0ではない。

	// ⚠ Stockfishでは、ここのコードは以下のようになっているが、これは、
    //     自玉に王手がかかっておらず指し手がない場合は、stalemateで引き分けだから。

#if STOCKFISH
    if (!moveCount)
        bestValue = excludedMove ? alpha : ss->inCheck ? mated_in(ss->ply) : VALUE_DRAW;
#else
    // ⚠ ⇓ここ⇓、↑Stockfishのコード↑をそのままコピペしてこないように注意！

	// 🤔 (将棋では)合法手がない == 詰まされている なので、rootの局面からの手数で詰まされたという評価値を返す。
    //     ただし、singular extension中のときは、ttMoveの指し手が除外されているので単にalphaを返すべき。
    if (!moveCount)
        bestValue = excludedMove ? alpha : mated_in(ss->ply);
#endif

	// If there is a move that produces search value greater than alpha,
    // we update the stats of searched moves.
    // alphaよりも大きな探索値を生み出す手がある場合、探索された手の統計を更新します

	else if (bestMove)
    {
        // bestMoveがquietか捕獲手かに応じて、探索した手の履歴を更新する。

        update_all_stats(pos, ss, *this, bestMove, prevSq, quietsSearched, capturesSearched,
                         depth + (!ss->inCheck && ss->staticEval <= bestValue), ttData.move);
        if (!PvNode)
            ttMoveHistory << (bestMove == ttData.move ? 948 : -786);
    }

    // Bonus for the prior quiet move that caused the fail low
    // fail lowを引き起こした1手前のquiet手に対するボーナス

	/*
		📓 bestMoveがない == fail lowしているケースなので、
			fail lowを引き起こした前nodeでのcounter moveに対してボーナスを加点する。

		📊 【計測資料 15.】search()でfail lowしているときにhistoryのupdateを行なう条件
	*/
    else if (!priorCapture && prevSq != SQ_NONE)
    {
        int bonusScale = -235;
        bonusScale -= (ss - 1)->statScore / 109;
        bonusScale += std::min(59 * depth, 431);
        bonusScale += 200 * ((ss - 1)->moveCount > 8);
        bonusScale += 152 * (!ss->inCheck && bestValue <= ss->staticEval - 111);
        bonusScale += 153 * (!(ss - 1)->inCheck && bestValue <= -(ss - 1)->staticEval - 64);

        bonusScale = std::max(bonusScale, 0);

        // scaledBonus ranges from 0 to roughly 2.3M, overflows happen for
        // multipliers larger than 900
        // scaledBonusはおよそ0〜230万で、900を超える乗数では桁あふれが起きる。
        const int scaledBonus = std::min(148 * depth - 83, 1217) * bonusScale;

        update_continuation_histories(ss - 1, pos.piece_on(prevSq), prevSq,
                                      scaledBonus * 286 / 16384);

        mainHistory[~us][((ss - 1)->currentMove).raw()] << scaledBonus * 212 / 32768;

        if (type_of(pos.piece_on(prevSq)) != PAWN && ((ss - 1)->currentMove).type_of() != PROMOTION)
            sharedHistory.pawn_entry(pos)[pos.piece_on(prevSq)][prevSq] << scaledBonus * 329 / 8192;
    }

    // Bonus for the prior capture that caused the fail low
    // fail lowを引き起こした1手前の捕獲手に対するボーナス

    else if (prevSq != SQ_NONE)
    {
        assert(priorCapture);
        Piece capturedPiece = pos.captured_piece();
        assert(capturedPiece != NO_PIECE);
        captureHistory[pos.piece_on(prevSq)][prevSq][type_of(capturedPiece)] << 847;
    }

    // ⚠ 将棋ではtable probeを使っていないので、maxValueは使わない。
    //     ゆえにStockfishのここのコードは不要。(maxValueでcapする必要がない)
#if STOCKFISH
    if (PvNode)
        bestValue = std::min(bestValue, maxValue);
#endif

    // If no good move is found and the previous position was ttPv, then the previous
    // opponent move is probably good and the new position is added to the search tree.

	// bestValueが現在のalpha以下で、前の局面がttPvだった場合は、
    // 前の相手の手がおそらく良い手であり、新しい局面が探索木に追加される。
    // (ttPvをtrueに変更してTTEntryに保存する)

    if (bestValue <= alpha)
        ss->ttPv = ss->ttPv || (ss - 1)->ttPv;

	// -----------------------
    //  置換表に保存する
    // -----------------------

    // Step 24. Write gathered information in transposition table. Note that the
    // static evaluation is saved as it was before correction history.
    // Step 24. 得られた情報を置換表へ保存する。
    // 静的評価はcorrection historyで補正する前の値を保存する。

	/*
		📓 beta以上なら下界としてBOUND_LOWERを保存する。
			それ以外では、PV nodeでbestMoveがある場合にBOUND_EXACT、
			それ以外の場合にBOUND_UPPERを保存する。
	*/

    if (!excludedMove && !(rootNode && pvIdx))
        ttWriter.write(posKey, value_to_tt(bestValue, ss->ply), ss->ttPv,
                       bestValue >= beta    ? BOUND_LOWER
                       : PvNode && bestMove ? BOUND_EXACT
                                            : BOUND_UPPER,
                       moveCount != 0 ? depth : std::min(MAX_PLY - 1, depth + 6), bestMove,
                       unadjustedStaticEval, tt.generation());

    // Adjust correction history if the best move is not a capture and
    // the error direction matches whether we are above/below bounds.
    // 最善手がキャプチャ（駒取り）でない場合、
    // かつ誤差の方向が上限／下限を超えているかどうかと一致する場合には、
    // 補正履歴(correction history)を調整する。

    if (!ss->inCheck && !(bestMove && pos.capture(bestMove))
        && (bestValue > ss->staticEval) == bool(bestMove))
    {
        auto bonus =
          std::clamp(int(bestValue - ss->staticEval) * depth * (bestMove ? 12 : 19) / 128,
                     -CORRECTION_HISTORY_LIMIT / 4, CORRECTION_HISTORY_LIMIT / 4);

        update_correction_history(pos, ss, *this, 1057 * bonus / 1024);
    }

	// 👉 qsearch()内の末尾にあるassertの文の説明を読むこと。
    // The search is now complete
    // 探索が完了した。
#if STOCKFISH
    assert(-VALUE_INFINITE < bestValue && bestValue < VALUE_INFINITE);
#else
	ASSERT_LV3(-VALUE_INFINITE < bestValue && bestValue < VALUE_INFINITE);
#endif
    return bestValue;
}


// Quiescence search function, which is called by the main search function with
// depth zero, or recursively with further decreasing depth. With depth <= 0, we
// "should" be using static eval only, but tactical moves may confuse the static eval.
// To fight this horizon effect, we implement this qsearch of tactical moves.
// See https://www.chessprogramming.org/Horizon_Effect
// and https://www.chessprogramming.org/Quiescence_Search

// 静止探索。メイン探索の残り深さが0以下になると移行し、必要な手を再帰的に探索する。
// depth <= 0 の場合、本来は静的評価だけを使う「べき」だが、戦術的な手が静的評価を惑わせることがある。
// この地平線効果に対抗するため、戦術的な手だけを対象としたこの静止探索を実装している。
// 現在のqsearchにはdepth引数はなく、静止探索への移行後は再帰的に呼び出す。
// 詳細は https://www.chessprogramming.org/Horizon_Effect
// および https://www.chessprogramming.org/Quiescence_Search を参照。

#if STOCKFISH
template<NodeType nodeType>
Value Search::Worker::qsearch(Position& pos, Stack* ss, Value alpha, Value beta) {
#else
// PSV変換ではTTの読取無効化を再帰先にも引き継ぐ（f898bc64）。
template<NodeType nodeType, bool ReadTT>
Value Search::YaneuraOuWorker::qsearch(Position& pos, Stack* ss, Value alpha, Value beta) {
#endif

    // 将棋では持ち駒による連続王手が長く続くことがある。
    // 現在のMovePickerは、王手中は王手回避手を、それ以外は捕獲手を生成する。
    // 有効なTT手は非捕獲手でも先に調べ、千日手は探索側で判定する。

    // -----------------------
    //     変数宣言
    // -----------------------

    // PV nodeであるか。
    // 📝 ここがRoot nodeであることはないので、そのケースは考えなくて良い。

    static_assert(nodeType != Root);
    constexpr bool PvNode = nodeType == PV;

#if STOCKFISH
    assert(alpha >= -VALUE_INFINITE && alpha < beta && beta <= VALUE_INFINITE);
    assert(PvNode || (alpha == beta - 1));
#else
    ASSERT_LV3(alpha >= -VALUE_INFINITE && alpha < beta && beta <= VALUE_INFINITE);
    ASSERT_LV3(PvNode || (alpha == beta - 1));
#endif

    // 🤔 Stockfishではここで上記のように千日手に突入できるかのチェックがあるようだが
    //     将棋でこれをやっても強くならないので導入しない。
#if STOCKFISH
    // Check if we have an upcoming move that draws by repetition
    // 反復による引き分けとなる可能性のある次の手があるかを確認する

    // 💡 このコードの原理としては、次の一手で千日手局面に持ち込めるなら、
    //     少なくともこの局面は引き分けであるから、
    //     betaが引き分けのスコアより低いならbeta cutできるというもの。

    if (alpha < VALUE_DRAW && pos.upcoming_repetition(ss->ply))
    {
        alpha = value_draw(nodes);
        if (alpha >= beta)
            return alpha;
    }
#endif

    // PV求める用のbuffer
    // 💡 これnonPVでは使わないので、参照しておらず削除される。
    PVMoves pv;

    // make_move()のときに必要

    // この局面のhash key
	Key posKey;

    // move				: MovePickerからもらった現在の指し手
    // bestMove			: この局面でのベストな指し手
    Move move, bestMove;

    // bestValue		: best moveに対する探索スコア(alphaとは異なる)
    // value			: 現在のmoveに対する探索スコア
    // futilityBase		: futility pruningの基準となる値
    Value bestValue, value, futilityBase;

    // pvHit			: 置換表から取り出した指し手が、PV nodeでsaveされたものであった。
    // givesCheck		: MovePickerから取り出した指し手で王手になるか
    // capture          : 駒を捕獲する指し手か
    bool pvHit, givesCheck, capture;

    // このnodeで何手目の指し手であるか
    int moveCount;

    // -----------------------
    // Step 1. Initialize node
    // Step 1. ノードの初期化
    // -----------------------

    if (PvNode)
    {
        (ss + 1)->pv = &pv;
        ss->pv->clear();
    }

    bestMove                    = Move::none();
    ss->inCheck                 = pos.checkers();
    moveCount                   = 0;

#if !STOCKFISH
// 🌈 evaluateをlazyにする独自拡張。
#if defined(USE_CLASSIC_EVAL) && defined(USE_LAZY_EVALUATE)
#if defined(EVAL_NNUE)
    // A supported multi-ply FT can defer the parent's accumulator update.
    // 複数手更新に対応するFTなら、親局面の累積器を事前に更新しなくてよい。
    bool evaluated = Eval::NNUE::kUseMultiPly;
#else
    bool evaluated = false;
#endif
    auto evaluate  = [&](Position& pos) {
        evaluated = true;
        return this->evaluate(pos);
    };
    auto do_move = [&](Position& pos, Move move, bool givesCheck, bool capture, Stack& ss) {
        if (!evaluated)
        {
            evaluated = true;
            #if defined(EVAL_NNUE)
            Eval::evaluate_with_no_return(network[numaAccessToken], pos, accumulatorStack, refreshTable);
#elif defined(EVAL_KPPT) || defined(EVAL_KPP_KKPT)
            Eval::evaluate_with_no_return(pos, accumulatorStack);
#else
            Eval::evaluate_with_no_return(pos);
#endif
        }
        this->do_move(pos, move, givesCheck, capture, ss);
    };
#endif
#endif

#if !STOCKFISH
    // やねうら王探索で追加した思考エンジンオプション
    auto& search_options = main_manager()->search_options;
#endif

    // Used to send selDepth info to GUI (selDepth counts from 1, ply from 0)
    // selDepth情報をGUIに送信するために使用します（selDepthは1からカウントし、plyは0からカウントします）。

    if (PvNode && selDepth < ss->ply + 1)
        selDepth = ss->ply + 1;

    // -----------------------
    // Step 2. Check for an immediate draw or maximum ply reached
    // Step 2. 即座に引き分けになるか、最大のply(手数)に達していないかを確認します。
    // -----------------------

    // 千日手チェックは、MovePickerでcaptures(駒を取る指し手しか生成しない)なら、
    // 千日手チェックしない方が強いようだ。
    // ただし、MovePickerで、TTの指し手に対してもcapturesであるという制限をかけないと
    // TTの指し手だけで無限ループ(MAX_PLYまで再帰的に探索が進む)になり弱くなるので、注意が必要。

#if STOCKFISH
    if (pos.is_draw(ss->ply) || ss->ply >= MAX_PLY)
        return (ss->ply >= MAX_PLY && !ss->inCheck) ? evaluate(pos) : VALUE_DRAW;

#else

    // ⚠ Stockfishはis_draw()で千日手判定をしているが、
    //     やねうら王では劣等局面の判定があるので is_repetition()で判定しなくてはならない。

    // 🌈 やねうら王独自改良 🌈

    // 現局面の手番側のColor
    Color us = pos.side_to_move();

    auto draw_type = pos.is_repetition(ss->ply);
    if (draw_type != REPETITION_NONE)
    /*
			📓 なぜvalue_from_tt()が必要なのか？

			draw_value()では、優等局面、劣等局面の時にVALUE_MATE , -VALUE_MATEが返ってくる。
			これは1手詰めのスコアと同じ意味である。

			これは現在の手数に準じたスコアに変換する必要がある。
			すなわち、mate_in(VALUE_MATE, ss->ply), mated_in(VALUE_MATE, ss->ply)と同じスコアに
			なるように変換しなければならない。
			
			そのため、value_from_tt()が必要なのである。
	*/
    {
        if (draw_type == REPETITION_DRAW)
            // 通常の千日手の時はゆらぎを持たせる。
            // 💡 引き分けのスコアvは abs(v±1) <= VALUE_MAX_EVALであることが保証されているので、
            //     value_from_tt()での変換は不要。
            return draw_value(draw_type, pos.side_to_move()) + value_draw(nodes);
		else
	        return value_from_tt(draw_value(draw_type, us), ss->ply);
    }

    // TODO: qsearchで長い循環が生じた場合の扱いを検討する。
    // 以前は、16手以内の循環にならずにqsearchが16手以上続く場合、
    // 置換表の指し手による長い循環とみなして引き分けにする案があった。
    // 現在のqsearchはdepthを受け取らないため、判定方法の再検討が必要。

    if (ss->ply >= MAX_PLY)
        return draw_value(REPETITION_DRAW, us) + value_draw(nodes);

    // 本探索と同様、最後の許容手での詰みを手数上限の引き分けより優先する。
    // 通常の局面では追加の合法手生成を行わない。
    if (pos.game_ply() > search_options.max_moves_to_draw)
        return pos.is_mated() ? mated_in(ss->ply)
                             : draw_value(REPETITION_DRAW, us) + value_draw(nodes);

#endif

#if STOCKFISH
    assert(0 <= ss->ply && ss->ply < MAX_PLY);
#else
    ASSERT_LV3(0 <= ss->ply && ss->ply < MAX_PLY);
#endif

    // -----------------------
    // Step 3. Transposition table lookup
    // Step 3. 置換表のlookup
    // -----------------------

    posKey                         = pos.key();
#if STOCKFISH
    auto [ttHit, ttData, ttWriter] = tt.probe(posKey);
#else
    auto [ttHit, ttData, ttWriter] = tt.probe(posKey, pos);
#endif

#if !STOCKFISH
    if constexpr (!ReadTT)
        ttHit = false;
#endif

    // Need further processing of the saved data
    // 保存されたデータのさらなる処理が必要です

    ss->ttHit   = ttHit;
    ttData.move = ttHit ? ttData.move : Move::none();

#if STOCKFISH
    ttData.value = ttHit ? value_from_tt(ttData.value, ss->ply, pos.rule50_count()) : VALUE_NONE;
#else
    ttData.value = ttHit ? value_from_tt(ttData.value, ss->ply) : VALUE_NONE;
#endif
    pvHit = ttHit && ttData.is_pv;

    // 📌 やねうら王では置換表に先後間違えて書き出すバグを生じうるので、このassert追加する。
    ASSERT_LV3(pos.legal_promote(ttData.move));

    // At non-PV nodes we check for an early TT cutoff
    // non-PV nodeにおいて、置換表による早期枝刈りをチェックします

    /*
		📓 nonPVでは置換表の指し手で枝刈りする
		    PVでは置換表の指し手では枝刈りしない(前回evaluateした値は使える)
	*/

    // Can happen when !ttHit or when access race in probe()
    // TTにヒットしなかった場合や、読み出し中に他スレッドが値を書き換えた場合は無効値になり得る。
    if (!PvNode && ttData.depth >= DEPTH_QS && is_valid(ttData.value)
        && (ttData.bound & (ttData.value >= beta ? BOUND_LOWER : BOUND_UPPER)))
        /*
				💡 ↑ここは、↓この意味。
				&& (ttData.value >= beta ? (ttData.bound & BOUND_LOWER)
										 : (ttData.bound & BOUND_UPPER)))
			*/
        return ttData.value;
    /*
			📓 TTの深さがDEPTH_QS以上で値が有効な場合、
			    値がbeta以上なら下界、beta未満なら上界を持つエントリーでカットする。
			    BOUND_EXACTは下界と上界の両方を含むため、どちらでも使える。
		*/

#if !STOCKFISH
    // TTに通常手がなければ、PV・non-PVともに点数制の宣言勝ちを確認する。
    // non-PVの保存済み勝ちスコアは上のTTカットで返る。PVではMOVE_WINを再確認する。
    if (!ttData.move || ttData.move == Move::win())
    {
        move = pos.DeclarationWin();
        if (move == Move::win())
        {
            bestValue = mate_in(ss->ply + 1);
            ttWriter.write(posKey, value_to_tt(bestValue, ss->ply), pvHit, BOUND_EXACT,
                           DEPTH_QS, move, VALUE_NONE, tt.generation());
            return bestValue;
        }

        // トライルールが返す通常手は、ここでは終局マーカーとして扱わない。
        if (ttData.move == Move::win())
        {
            ttData.move  = Move::none();
            ttData.value = VALUE_NONE;
            ttData.eval  = VALUE_NONE;
            ttHit = ss->ttHit = false;
            pvHit = false;
        }
    }
    // PVではTT値だけでカットせず、1手詰めのスコアがある通常手を実際に探索する。
    const bool ttMate = PvNode && ttData.move.is_ok()
                     && ttData.value == mate_in(ss->ply + 1);

    // トライの勝ちは子局面の詰み判定では確認できないので、着手前に確認する。
    // 通常の入玉ルールではDeclarationWin()を追加で呼ばない。
    if (ttMate && search_options.enteringKingRule == EKR_TRY_RULE
        && pos.DeclarationWin() == ttData.move)
        return mate_in(ss->ply + 1);
#endif

    // -----------------------
    // Step 4. Static evaluation of the position
    // Step 4. この局面の静止評価
    // -----------------------

    Value unadjustedStaticEval = VALUE_NONE;
    if (ss->inCheck)
        /*
			📓	bestValueはalphaとは違う。
				王手がかかっているときは-VALUE_INFINITEを初期値として、
				すべての指し手を生成してこれを上回るものを探すので
				alphaとは区別しなければならない。
		*/
        bestValue = futilityBase = -VALUE_INFINITE;
    else
    {
        const auto correctionValue = correction_value(*this, pos, ss);

		if (ss->ttHit)
        {
            // Never assume anything about values stored in TT
            // TT（置換表）に保存されている値については、決して何も仮定しないこと。

			// 📝 置換表に評価値が格納されているとは限らないのでその場合は評価関数の呼び出しが必要。
            //     bestValueの初期値としてこの局面のevaluate()の値を使う。これを上回る指し手があるはずなのだが..。

            unadjustedStaticEval = ttData.eval;
            if (!is_valid(unadjustedStaticEval))
                unadjustedStaticEval = evaluate(pos);

#if !STOCKFISH
#if defined(USE_CLASSIC_EVAL) || defined(EVAL_SFNN)
			else if (PvNode) {
				// 🌈 やねうら王独自
				// TODO : SFNNでどうなのか検証すべき。
				unadjustedStaticEval = evaluate(pos);
			}
#endif
#endif

			ss->staticEval = bestValue =
				to_corrected_static_eval(unadjustedStaticEval, correctionValue);

			// ttValue can be used as a better position evaluation
            // ttValueは、より良い局面評価として使用できる

			/*
				📓 置換表に格納されていたスコアは、この局面で今回探索するものと同等か少しだけ劣るぐらいの
				    精度で探索されたものであるなら、それをbestValueの初期値として使う。
			
				    ただし、mate valueは変更しない方が良いので、!is_decisive(ttData.value) は、
				    そのための条件。
			*/

            if (is_valid(ttData.value) && !is_decisive(ttData.value)
                && (ttData.bound & (ttData.value > bestValue ? BOUND_LOWER : BOUND_UPPER)))
                bestValue = ttData.value;
        }
        else
        {
#if !STOCKFISH
            // -----------------------
            //  🌈 一手詰め判定
            // -----------------------

            // 王手されておらずTTにヒットしなかった場合に、1手詰めを調べる。
            // TTヒット時はここでmate_1ply()を呼ばない。

			ASSERT_LV3(!ss->inCheck && !ss->ttHit);
            if (true)
            {
                // ■ 備考
                //
                // ⇨ このqsearch()での1手詰めチェックは、いまのところ、入れたほうが良いようだ。
                //    play_time = b1000 ,  1631 - 55 - 1314(55.38% R37.54) [2016/08/19]
                //    play_time = b6000 ,  538 - 23 - 439(55.07% R35.33) [2016/08/19]

                // 1手詰めなのでこの次のnodeで(指し手がなくなって)詰むという解釈
                move = Mate::mate_1ply(pos);
                if (move != Move::none())
                {
                    bestValue = mate_in(ss->ply + 1);

                    if (true)
                    {
                        // 🤔 このnodeに再訪問することはまずないだろうから、
						//     置換表に保存する価値はない可能性があるが。
						// 💡 [2025/10/6] SPSAした結果、この処理は入れたほうが良いということがわかった。

                        // qsearchではss->ttPvを更新しないため、現在のTT情報から求めたpvHitを使う。
						ttWriter.write(posKey, value_to_tt(bestValue, ss->ply), pvHit, BOUND_EXACT, DEPTH_QS, move,
                                       unadjustedStaticEval, tt.generation());

                    }

                    return bestValue;
                }
            }
#endif

            unadjustedStaticEval = evaluate(pos);

            ss->staticEval = bestValue =
				to_corrected_static_eval(unadjustedStaticEval, correctionValue);

        }

        // Stand pat. Return immediately if static value is at least beta
        // Stand pat。静的評価値が少なくともベータ値に達している場合は直ちに返します

		/*
			📓 現在のbestValueは、この局面で何も指さないときのスコア。
			    recaptureすると損をする変化もあるのでこのスコアを基準に考える。

				王手がかかっていないケースにおいては、この時点での静的なevalの値が
				betaを上回りそうならこの時点で帰る。
		*/

        if (bestValue >= beta)
        {
            assert(!is_decisive(bestValue));
#if STOCKFISH
            bestValue = (478 * bestValue + 546 * beta) / 1024;
#else
            const int standPatWeight = 441;
            bestValue = (standPatWeight * bestValue + (1024 - standPatWeight) * beta) / 1024;
#endif

            if (!ss->ttHit)
                ttWriter.write(posKey, VALUE_NONE, false, BOUND_LOWER, DEPTH_UNSEARCHED,
                               Move::none(), unadjustedStaticEval, tt.generation());
            return bestValue;
        }

		/*
			📓 王手がかかっていなくてPvNodeでかつ、bestValueがalphaより
				大きいならそれをalphaの初期値に使う。
				王手がかかっているなら全部の指し手を調べたほうがいい。
		*/ 
		if (bestValue > alpha)
            alpha = bestValue;

        // 💡 futilityの基準となる値をbestValueにmargin値を加算したものとして、
        //     これを下回るようであれば枝刈りする。

        futilityBase = ss->staticEval + 316;

    }

	// -----------------------
    //     1手ずつ調べる
    // -----------------------

    const PieceToHistory* contHist[] = {(ss - 1)->continuationHistory};

	// 📓 取り合いの指し手だけ生成する
    //     searchから呼び出された場合、直前の指し手がMove::null()であることがありうる。
	//     この場合、SQ_NONEを設定する。

    Square prevSq = ((ss - 1)->currentMove).is_ok() ? ((ss - 1)->currentMove).to_sq() : SQ_NONE;

    // Initialize a MovePicker object for the current position, and prepare
    // to search the moves. We presently use two stages of move generator in
    // quiescence search: captures, or evasions only when in check.

	// 現在の局面に対して MovePicker オブジェクトを初期化し、指し手の探索を準備します。
    // 静止探索では、王手中は王手回避手を、それ以外は捕獲手を生成する。
    // 有効なTT手は、捕獲手でなくても指し手生成に先立って調べる。

#if STOCKFISH
    MovePicker mp(pos, ttData.move, DEPTH_QS, &mainHistory, &lowPlyHistory, &captureHistory,
                  contHist, &sharedHistory, ss->ply);
#else
    MovePicker mp(pos, ttData.move, DEPTH_QS, &mainHistory, &lowPlyHistory, &captureHistory,
                  contHist, &sharedHistory, ss->ply, search_options.generate_all_legal_moves);
#endif

	// -----------------------
    // Step 5. Loop through all legal moves until no moves remain
    // or a beta cutoff occurs.
    // Step 5. 合法手をすべてループ処理し、手が残らなくなるか、ベータカットオフが発生するまで続けます。
    // -----------------------

    while ((move = mp.next_move()) != Move::none())
    {
#if STOCKFISH
        assert(move.is_ok());
#else
		// MovePickerが返す指し手は合法手である。
        ASSERT_LV3(pos.pseudo_legal_s<true>(move) && pos.legal_promote(move));

        // MovePickerが返却前に合法性を確認済み。
        ASSERT_LV5(pos.legal(move));
#endif

		//  局面を進める前の枝刈り

        givesCheck = pos.gives_check(move);
        capture    = pos.capture_stage(move);

        moveCount++;

		// -----------------------
        // Step 6. Pruning
        // Step 6. 枝刈り
        // -----------------------

		/*
			📓 moveが王手にならない指し手であり、1手前で相手が移動した駒を
				取り返す指し手でもなく、今回捕獲されるであろう駒による評価値の上昇分を
			 加算してもalpha値を超えそうにないならこの指し手は枝刈りしてしまう。
		*/

#if STOCKFISH
        if (!is_loss(bestValue))
#else
        // TTに1手詰めとして保存された手は、非捕獲・手数・SEEなどで捨てずに確認する。
        if (!is_loss(bestValue) && !(ttMate && move == ttData.move))
#endif
        {
            // Futility pruning and moveCount pruning
            // futility枝刈りとmove countに基づく枝刈り

            if (!givesCheck && move.to_sq() != prevSq && !is_loss(futilityBase))
            {
				// 💡 MoveCountに基づく枝刈り
				// move.to_sq() != prevSq のときなので、つまりは、直前に動かされた駒を取り返す以外の指し手。
				// これを読み始めると組み合わせ爆発してしまうので3手目以降は調べない。(枝刈りする)

				if (moveCount > 2)
                    continue;

				/*
                    🤔 moveが成りの指し手なら、その成ることによる価値上昇分も
					    ここに乗せたほうが正しい見積りになるはず。
					📊 【計測資料 14.】 futility pruningのときにpromoteを考慮するかどうか。
				*/

                Value futilityValue = futilityBase + PieceValue[pos.piece_on(move.to_sq())];
                // 加算はint型のValueで行う。結果はalphaとの比較とbestValueの更新に使う。

                // If static eval + value of piece we are going to capture is
                // much lower than alpha, we can prune this move.

				// 静的評価値とキャプチャする駒の価値を合わせたものがalphaより大幅に低い場合、
                // この手を枝刈りすることができます。

				// 💡 ここ、わりと棋力に影響する。下手なことするとR30ぐらい変わる。

				if (futilityValue <= alpha)
                {
                    bestValue = std::max(bestValue, futilityValue);
                    continue;
                }

                // If static exchange evaluation is low enough, we can prune
                // 静的交換評価が十分に低ければ、この手を枝刈りできる。

				// 💡 futilityBaseはこの局面のevalにmargin値を加算しているのだが、
                //     それがalphaを超えないのは、悪い手だろうから枝刈りしてしまう。

				if (!pos.see_ge(move, alpha - futilityBase))
                {
                    bestValue = std::max(bestValue, std::min(alpha, futilityBase));
                    continue;
                }
            }

            // Skip non-captures
			// 駒取りではない指し手のskip

			if (!capture)
                continue;

            // Do not search moves with bad enough SEE values
            // SEEが十分悪い指し手は探索しない。

			/*
				🤔　無駄な王手ラッシュみたいなのを抑制できる？
					 これ-90だとPawnValue == 90なので歩損は許してしまう。

					 歩損する指し手は延長しないようにするほうがいいか？
					 captureの時の歩損は、歩で取る、同角、同角みたいな局面なのでそこにはあまり意味なさげ。
			*/

            if (!pos.see_ge(move, -74))
                continue;
        }

		// -----------------------
        // Step 7. Make and search the move
        // Step 7. 指し手で進め探索する
        // -----------------------

		// 📝 1手動かして、再帰的にqsearch()を呼ぶ

        do_move(pos, move, givesCheck, capture, *ss);

#if STOCKFISH
        value = -qsearch<nodeType>(pos, ss + 1, -beta, -alpha);
#else
        value = -qsearch<nodeType, ReadTT>(pos, ss + 1, -beta, -alpha);
#endif
        undo_move(pos, move);

#if STOCKFISH
        assert(value > -VALUE_INFINITE && value < VALUE_INFINITE);
#else
		ASSERT_LV3(value > -VALUE_INFINITE && value < VALUE_INFINITE);
#endif

        // -----------------------
		// Step 8. Check for a new best move
        // Step 8. 新しいbest moveをチェックする
        // -----------------------

		// bestValue(≒alpha値)を更新するのか

        if (value > bestValue)
        {
            bestValue = value;

            if (value > alpha)
            {
                bestMove = move;

                // Update pv even in fail-high case

                // fail-highの場合もPVは更新する。

                if (PvNode)
                    ss->pv->update(move, (ss + 1)->pv);

                if (value < beta)  // Update alpha here!
                                   // alpha値の更新はこのタイミングで良い。
				                   // 💡 なぜなら、このタイミング以外だと枝刈りされるから。(else以下を読むこと)
                    alpha = value;
                else
                    break;  // Fail high
                            // fail high（beta以上の値）。
            }
        }
    }

	// -----------------------

	// Step 9. Check for mate and stalemate
	// All legal moves have been searched. A special case: if we are
	// in check and no legal moves were found, it is checkmate.
	// Step 9. 詰みとステイルメイトを確認する。すべての合法手を探索済みであり、
	// 王手中に合法手が1手もなければ詰みである。

	/*
		📓 王手がかかっている状況ではすべての指し手を調べたということだから、これは詰みである。
		    どうせ指し手がないということだから、次にこのnodeに訪問しても、指し手生成後に詰みであることは
		    わかるわけだし、そもそもこのnodeが詰みだとわかるとこのnodeに再訪問する確率は極めて低く、
		    置換表に保存しても置換表を汚すだけでほとんど得をしない。(レアケースなのでほとんど損もしないが)
		 
		    ※　計測したところ、置換表に保存したほうがわずかに強かったが、有意差ではなさげだし、
		    Stockfish10のコードが保存しないコードになっているので保存しないことにする。

		📊 【計測資料 26.】 qsearchで詰みのときに置換表に保存する/しない。

		📝  王手されていないqsearch()では捕獲手しか生成しない。
		     有効なTT手は非捕獲手でも先に調べるが、moveCount==0でも詰みとは限らない。
		     王手中は回避手を生成するため、moveCount==0なら詰みとして返す。
		     王手中のbestValueはTTヒットの有無にかかわらず-VALUE_INFINITEで初期化する。
			 cf. https://yaneuraou.yaneu.com/2022/04/22/yaneuraous-qsearch-is-buggy/

		🤔
			 以前のStockfishは、ss->inCheck && bestValue == -VALUE_INFINITEを使っていた。
			 moveCountを使う書き方との計測では大差なかった。
			 cf. https://github.com/official-stockfish/Stockfish/commit/452f0d16966e0ec48385442362c94a810feaacd9
			 現在のStockfishは、moveCountが0で王手中なら詰みと判定している。
	*/


#if STOCKFISH
    if (!moveCount)
    {
        if (ss->inCheck)  // Checkmate!
                          // 詰み。
        {
            assert(!MoveList<ALL>(pos).size());
            return mated_in(ss->ply);  // Plies to mate from the root
                                       // ルートから詰みまでの手数。
        }

        // Only check for stalemate under specific conditions
        // 特定の条件を満たす場合にだけステイルメイトを確認する。
        Color us = pos.side_to_move();
        if (!(pawn_single_push_bb(us, pos.pieces(us, PAWN)) & ~pos.pieces())
            && !pos.non_pawn_material(us) && type_of(pos.captured_piece()) >= KNIGHT
            && !MoveList<ALL>(pos).size())
            bestValue = VALUE_DRAW;
    }
#else
	if (ss->inCheck && moveCount == 0)
    {
		// 💡 合法手は存在しないはずだから指し手生成してもすぐに終わるだろうから
        //     このassertはそんなに遅くはない。
        ASSERT_LV5(!MoveList<LEGAL_ALL>(pos).size());
		return mated_in(ss->ply);  // Plies to mate from the root
                                   // rootから詰みまでの手数。
    }
#endif

    if (!is_decisive(bestValue) && bestValue > beta)
        bestValue = (482 * bestValue + 542 * beta) / 1024;

    // Step 10. Save gathered info in transposition table. The static evaluation
    // is saved as it was before adjustment by correction history.
    // Step 10. 得られた情報を置換表へ保存する。
    // 静的評価はcorrection historyで補正する前の値を保存する。

	// 📝 詰みではなかったのでこの情報を書き出す。
    //   　qsearch()の結果は信用ならないのでBOUND_EXACTで書き出すことはない。

    ttWriter.write(posKey, value_to_tt(bestValue, ss->ply), pvHit,
                   bestValue >= beta ? BOUND_LOWER : BOUND_UPPER, DEPTH_QS, bestMove,
                   unadjustedStaticEval, tt.generation());

	/*
		📓 置換表には abs(value) < VALUE_INFINITEの値しか書き込まないし、この関数もこの範囲の値しか返さない。
		   しかし置換表が衝突した場合はそうではない。3手詰めの局面で、置換表衝突により1手詰めのスコアが
		   返ってきた場合がそれである。
	
		    ASSERT_LV3(abs(bestValue) <= mate_in(ss->ply));
		    ⇨ このnodeはrootからss->ply手進めた局面なのでここでss->plyより短い詰みがあるのはおかしいが、
		    この関数はそんな値を返してしまう。しかしこれは通常探索ならば次のnodeでの
		    mate distance pruningで補正されるので問題ない。
		    また、VALUE_INFINITEはint16_tの最大値よりMAX_PLY以上小さいなのでオーバーフローの心配はない。
	
		  よってsearch(),qsearch()のassertは次のように書くべきである。
	*/

    // The search is now complete
    // 探索が完了した。
#if STOCKFISH
    assert(-VALUE_INFINITE < bestValue && bestValue < VALUE_INFINITE);
#else
	ASSERT_LV3(-VALUE_INFINITE < bestValue && bestValue < VALUE_INFINITE);
#endif
    return bestValue;
}

// LMRのreductionの値を計算する。
#if STOCKFISH
int Search::Worker::reduction(bool i, Depth d, int mn) const {
    int reductionScale = reductions[d] * reductions[mn];
    return reductionScale + !i * reductionScale * 193 / 512 + 961;
}
#else
int Search::YaneuraOuWorker::reduction(bool i, Depth d, int mn) const {
    int reductionScale = reductions[d] * reductions[mn];
    return reductionScale + !i * reductionScale * 193 / 512 + 961;
}
#endif

// 📝 やねうら王では、下記のelapsed()は用いない。
//     やねうら王はTimer classを持っているので、そちらを用いる。
#if STOCKFISH
// elapsed() returns the time elapsed since the search started. If the
// 'nodestime' option is enabled, it will return the count of nodes searched
// instead. This function is called to check whether the search should be
// stopped based on predefined thresholds like time limits or nodes searched.

// elapsed() は探索開始から経過した時間を返す。ただし、'nodestime' オプションが有効な場合、
// 探索したノード数を代わりに返す。この関数は、時間制限や探索ノード数などの
// 事前に定めた閾値に基づいて探索を停止すべきかを確認するために呼び出される。

TimePoint Search::Worker::elapsed() const {
    return main_manager()->tm.elapsed([this]() { return threads.nodes_searched(); });
}

#endif

// Evaluate the current position of the game tree, from the point of view of
// the side to move.
// 手番側から見た、現在の探索木上の局面を評価する。
#if STOCKFISH
Value Search::Worker::evaluate(const Position& pos) {
#else
Value Search::YaneuraOuWorker::evaluate(const Position& pos) {
#endif

#if STOCKFISH
    return Eval::evaluate(network[numaAccessToken], pos, accumulatorStack, refreshTable);
#else
#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
    return Eval::evaluate(network[numaAccessToken], pos, accumulatorStack, refreshTable);
#elif defined(EVAL_KPPT) || defined(EVAL_KPP_KKPT)
    return Eval::evaluate(pos, accumulatorStack);
#else
	return Eval::evaluate(pos);
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)
#endif
}

namespace {

// Adjusts a mate or TB score from "plies to mate from the root" to
// "plies to mate from the current position". Standard scores are unchanged.
// The function is called before storing a value in the transposition table.

// メイトスコアまたはTB（テーブルベース）スコアを
// 「ルートからメイトまでの手数」から「現在の局面からメイトまでの手数」に調整する。
// 通常のスコアは変更しない。
// この関数は、トランスポジションテーブルに値を保存する前に呼び出される。

/*
	📓 詰みのスコアは置換表上は、このnodeからあと何手で詰むかというスコアを格納する。
	    しかし、search()の返し値は、rootからあと何手で詰むかというスコアを使っている。
	   (こうしておかないと、do_move(),undo_move()するごとに詰みのスコアをインクリメントしたりデクリメントしたり
	    しないといけなくなってとても面倒くさいからである。)

		なので置換表に格納する前に、この変換をしなければならない。
	    詰みにまつわるスコアでないなら関係がないので何の変換も行わない。

		ply : root node からの手数。
*/

Value value_to_tt(Value v, int ply) { return is_win(v) ? v + ply : is_loss(v) ? v - ply : v; }
// 🤔 これ足した結果がabs(x) < VALUE_INFINITEであることを確認すべきだと思う。

// Inverse of value_to_tt(): it adjusts a mate or TB score from the transposition
// table (which refers to the plies to mate/be mated from current position) to
// "plies to mate/be mated (TB win/loss) from the root". However, to avoid
// potentially false mate or TB scores related to the 50 moves rule and the
// graph history interaction, we return the highest non-TB score instead.

// value_to_tt() の逆の処理：トランスポジションテーブルから取得した
// メイトスコアまたはTB（テーブルベース）スコア（現在の局面からメイト/敗北までの手数を示す）を
// 「ルートからメイト/敗北（TB勝利/敗北）までの手数」に調整する。
// ただし、50手ルールやグラフ履歴との相互作用に関連する誤ったメイト/TBスコアを避けるため、
// 代わりに最大の非TBスコアを返す。
// この50手ルールとTBスコアの補正はStockfish側の処理で、将棋側では適用しない。

// 📓 value_to_tt()の逆関数
//     ply : root node からの手数。

#if STOCKFISH
Value value_from_tt(Value v, int ply, int r50c) {
#else
Value value_from_tt(Value v, int ply) {
#endif

    if (!is_valid(v))
        return VALUE_NONE;

    // Handle TB win or better
    // TB勝ち以上のスコアを扱う。
    if (is_win(v))
    {
		// 📌 将棋ではTablebase関係ないのでコメントアウト
#if STOCKFISH
        // Downgrade a potentially false mate score
        // 50手ルールにより成立しない可能性のある詰みスコアを下げる。
        if (is_mate(v) && VALUE_MATE - v > 100 - r50c)
            return VALUE_TB_WIN_IN_MAX_PLY - 1;

        // Downgrade a potentially false TB score
        // 50手ルールにより成立しない可能性のあるTBスコアを下げる。
        if (VALUE_TB - v > 100 - r50c)
            return VALUE_TB_WIN_IN_MAX_PLY - 1;
#endif

        return v - ply;
    }

    // Handle TB loss or worse
    // TB負け以下のスコアを扱う。
    if (is_loss(v))
    {
		// 📌 将棋ではTablebase関係ないのでコメントアウト

#if STOCKFISH
        // Downgrade a potentially false mate score
        // 50手ルールにより成立しない可能性のある被詰みスコアを上げる。
        if (is_mated(v) && VALUE_MATE + v > 100 - r50c)
            return VALUE_TB_LOSS_IN_MAX_PLY + 1;

        // Downgrade a potentially false TB score
        // 50手ルールにより成立しない可能性のあるTB負けスコアを上げる。
        if (VALUE_TB + v > 100 - r50c)
            return VALUE_TB_LOSS_IN_MAX_PLY + 1;
#endif
        return v + ply;
    }

    return v;
}

// -----------------------
//     Statsのupdate
// -----------------------

// Updates stats at the end of search() when a bestMove is found
// update_all_stats()は、bestmoveが見つかったときにそのnodeの探索の終端で呼び出される。

/*
	統計情報一式を更新する。
	prevSq           : 直前の通常手の移動先。null moveなどの特殊手ならSQ_NONE。
	quietsSearched   : このnodeで探索し、bestMoveに選ばれなかったquietな手、探索順
	capturesSearched : 同じ条件のcaptureの手、探索順
*/

#if STOCKFISH
void update_all_stats(const Position& pos,
                      Stack*          ss,
                      Search::Worker& workerThread,
                      Move            bestMove,
                      Square          prevSq,
                      SearchedList&   quietsSearched,
                      SearchedList&   capturesSearched,
                      Depth           depth,
                      Move            ttMove) {
#else
void update_all_stats(const Position&          pos,
                      Stack*                   ss,
                      Search::YaneuraOuWorker& workerThread,
                      Move                     bestMove,
                      Square                   prevSq,
                      SearchedList&            quietsSearched,
                      SearchedList&            capturesSearched,
                      Depth                    depth,
                      Move                     ttMove) {
#endif


    CapturePieceToHistory& captureHistory = workerThread.captureHistory;
    Piece                  movedPiece     = pos.moved_piece(bestMove);
    PieceType              capturedPiece;

    int bonus =
      std::min(133 * depth - 85, 1379) + 378 * (bestMove == ttMove)
      + 38 * (ss - 1)->statScore / 1024;
    int malus = std::min(968 * depth - 235, 2244);

    // Important: don't remove the cast to a 64-bit number else the multiplication
    // can overflow on 32-bit platforms which would change the bench signature
    // 64bit型へのキャストを削除すると、32bit環境の乗算であふれ、benchの結果が変わり得る。
    bonus += int(bonus * u64(quietsSearched.size() + capturesSearched.size()) / 256);


    /*
		📓 Stockfish 14ではcapture_or_promotion()からcapture()に変更された。[2022/3/23]
			Stockfish 16では、capture()からcapture_stage()に変更された。[2023/10/15]
	*/

    if (!pos.capture_stage(bestMove))
    {
        update_quiet_histories(pos, ss, workerThread, bestMove, bonus * 903 / 1024);

        // Decrease stats for all non-best quiet moves
        // 最善手以外のすべてのquiet手について履歴値を減らす。
        int actualMalus = malus * 1168 / 1024;
        for (Move move : quietsSearched)
        {
            actualMalus = actualMalus * 922 / 1024;
            update_quiet_histories(pos, ss, workerThread, move, -actualMalus);
        }
    }
    else
    {
        // Increase stats for the best move in case it was a capture move
        // 最善手が捕獲する指し手だった場合、その統計を増加させる

        capturedPiece = type_of(pos.piece_on(bestMove.to_sq()));
        captureHistory[movedPiece][bestMove.to_sq()][capturedPiece] << bonus * 1423 / 1024;
    }

    // Extra penalty for a quiet early move that was not a TT move in
    // previous ply when it gets refuted.

    // quietな初期の手が、前の手でトランスポジションテーブル（TT）の手ではなく、
    // かつ反証された場合に追加のペナルティを与えます。

    // 📝 (ss-1)->ttHit : 一つ前のnodeで置換表にhitしたか
    // null moveなどは、呼び出し側でprevSqをSQ_NONEにしている。

    if (prevSq != SQ_NONE && ((ss - 1)->moveCount == 1 + (ss - 1)->ttHit) && !pos.captured_piece())
        update_continuation_histories(ss - 1, pos.piece_on(prevSq), prevSq, -malus * 704 / 1024);

    // Decrease stats for all non-best capture moves
    // 最善の捕獲する指し手以外のすべての手の統計を減少させます

    for (Move move : capturesSearched)
    {
        // captureHistoryはMovePickerと同じく、moved_piece()が返す成り後の駒で表引きする。

        movedPiece    = pos.moved_piece(move);
        capturedPiece = type_of(pos.piece_on(move.to_sq()));
        captureHistory[movedPiece][move.to_sq()][capturedPiece] << -malus * 1380 / 1024;
    }
}


// Updates the continuation histories for the move pairs formed by
// the current move and the moves played in previous plies.

// 現在の指し手と過去のplyで指された手によって形成される指し手ペアについて、
// continuation historyを更新する。

/*
	📓 1手前に対する現在の指し手 ≒ counterMove  (応手)
		2手前に対する現在の指し手 ≒ followupMove (継続手)
		4手前に対する現在の指し手 ≒ followupMove (継続手)
		⇨　Stockfish 10で6手前も見るようになった。
		⇨　Stockfish 16で3手前も見るようになった。
*/
void update_continuation_histories(Stack* ss, Piece pc, Square to, int bonus) {
    static constexpr std::array<ConthistBonus, 5> conthist_bonuses = {
      {{1, 511}, {2, 345}, {3, 151}, {4, 257}, {6, 203}}};

    // Multipliers for positive history consistency
    // 正のcontinuation historyが続くほど更新量を増やす。
    constexpr int CMHCMultipliers[] = {95, 98, 113, 108, 123, 119};
    int positiveCount = 0;

    for (const auto [i, weight] : conthist_bonuses)
    {
        // Only update the first 2 continuation histories if we are in check
        // 王手中は1手前・2手前のcontinuation historyだけを更新する。
        if (ss->inCheck && i > 2)
            break;
        if (((ss - i)->currentMove).is_ok())
        {
            auto& historyEntry = (*(ss - i)->continuationHistory)[pc][to];
            if (historyEntry > 0)
                positiveCount++;

            int multiplier = CMHCMultipliers[positiveCount];
            historyEntry << bonus * weight * multiplier / 65536 + 73 * (i < 2);
        }
    }
}

// Updates move sorting heuristics
// 手のソートのヒューリスティックを更新します

// 💡 新しいbest moveが見つかったときに指し手の並べ替えheuristicsを更新する。
//     具体的には駒を取らない指し手のstat tables等を更新する。

// 📝  move      : これが良かった指し手

#if STOCKFISH
void update_quiet_histories(
  const Position& pos, Stack* ss, Search::Worker& workerThread, Move move, int bonus) {
#else
void update_quiet_histories(
  const Position& pos, Stack* ss, Search::YaneuraOuWorker& workerThread, Move move, int bonus) {
#endif

    Color us = pos.side_to_move();
    workerThread.mainHistory[us][move.raw()] << bonus;  // Untuned to prevent duplicate effort
														// 重複した処理を防ぐためにチューニングされていない

    if (ss->ply < LOW_PLY_HISTORY_SIZE)
        workerThread.lowPlyHistory[ss->ply][move.raw()] << bonus * 734 / 1024;

    update_continuation_histories(ss, pos.moved_piece(move), move.to_sq(), bonus * 795 / 1024);

	workerThread.sharedHistory.pawn_entry(pos)[pos.moved_piece(move)][move.to_sq()]
      << bonus * (bonus > -5 ? 1056 : 423) / 1024;
}

} // namespace

// 📌 Skill class、やねうら王ではサポートしない。
#if STOCKFISH
// When playing with strength handicap, choose the best move among a set of
// RootMoves using a statistical rule dependent on 'level'.
// Idea by Heinz van Saanen.

// 手加減が有効であるなら、best moveを'level'に依存する統計ルールに基づくRootMovesの集合から選ぶ。
// Heinz van Saanenのアイデア。
Move Skill::pick_best(const RootMoves& rootMoves, usize multiPV) {
    static PRNG rng(now());  // PRNG sequence should be non-deterministic
							 // 乱数ジェネレーターは非決定的であるべき。

    // With tablebases at the root, rootMoves are ordered by tbRank rather
    // than by score, so compute the score range explicitly to keep 'delta'
    // non-negative.
    // ルートでtablebaseを使う場合、rootMovesはスコアではなくtbRankの順なので、
    // deltaが負にならないようにスコアの範囲を明示的に計算する。
    Value topScore = rootMoves[0].score;
    Value minScore = rootMoves[0].score;
    for (usize i = 1; i < multiPV; ++i)
    {
        topScore = std::max(topScore, rootMoves[i].score);
        minScore = std::min(minScore, rootMoves[i].score);
    }
    int    delta    = std::min(topScore - minScore, int(PawnValue));
    int    maxScore = -VALUE_INFINITE;
    double weakness = 120 - 2 * level;

    // Choose best move. For each move score we add two terms dependent on
    // weakness. One is deterministic and bigger for weaker levels, and one
    // is random. Then we choose the move with the resulting highest score.
    // 最善手を選ぶ。各手のスコアに、弱さに応じた2つの項を加える。
    // 一方は決定的な項で、弱いレベルほど大きい。もう一方は乱数項である。
    // こうして得たスコアが最大の手を選ぶ。

	for (usize i = 0; i < multiPV; ++i)
    {
        // This is our magic formula
		// これが魔法の公式

		int push = int(weakness * int(topScore - rootMoves[i].score)
                       + delta * (rng.rand<unsigned>() % int(weakness)))
                 / 128;

        if (rootMoves[i].score + push >= maxScore)
        {
            maxScore = rootMoves[i].score + push;
            best     = rootMoves[i].pv[0];
        }
    }

    return best;
}
#endif


// Function to detect when we are out of available time and stop the search,
// and to print debug info.
// 使用可能な時間を使い切ったかを検出して探索を停止し、デバッグ情報も出力する。

#if STOCKFISH
void SearchManager::check_time(Search::Worker& worker) {
#else
void SearchManager::check_time(Search::YaneuraOuWorker& worker) {
#endif
    if (--callsCnt > 0)
        return;

    // When using nodes, ensure checking rate is not lower than 0.1% of nodes
    // ノード数を基準にする場合、チェック頻度がノード数の0.1%未満にならないようにする

    callsCnt = worker.limits.nodes ? std::min(512, int(worker.limits.nodes / 1024)) : 512;

    static TimePoint lastInfoTime = now();

    TimePoint elapsed = tm.elapsed([&worker]() { return worker.threads.nodes_searched(); });
    TimePoint tick    = worker.limits.startTime + elapsed;

    if (tick - lastInfoTime >= 1000)
    {
        lastInfoTime = tick;
        dbg_print();
    }

#if !STOCKFISH
    if (!heldPv.empty()
        && search_options.lastPvInfoTime + search_options.computed_pv_interval <= now())
    {
        for (auto& [info, pv] : heldPv)
        {
            info.pv = pv;
            updates.onUpdateFull(info);
        }
        heldPv.clear();
        search_options.lastPvInfoTime = now();
    }
#endif

    // We should not stop pondering until told so by the GUI
    // GUIから指示があるまで、ポンダリングを停止すべきではない
    // 💡 ponderフラグが立っていたら、"go ponder"の最中なので
    //     "stop"か"ponderhit"が来るまでは停止する必要がない。

    if (ponder)
        return;

    /*
				📓 time managementを行う時に、

					1. 今回使える最大時間(tm.maximum())を超過
					2. stopOnPonderhitがtrue
					3. movetimeを超過
					4. nodesが指定されていてそれを超過
					5. 🌈 終了時刻(tm.search_end)がTimeManagementによって設定されていてそれを超過

					しているなら探索を即座に停止させる。

				やねうら王の場合、3,4,5 は即座に停止させていいと思う。
				1. は、ponderhitしている場合、"go"からtm.maximum()を超過しているならば思考終了させて良いが、
				   そのとき、秒ぎりぎりまで思考したほうが得。(つまり、即座に停止させるのは少し損。)
				2.のケースも、秒ぎりぎりまでは思考したほうが得。

				🤔 ponderhitした時刻から計算して、秒単位で切り上げた時刻まで思考させたい。
			*/

#if STOCKFISH
    if ((worker.limits.use_time_management() && (elapsed > tm.maximum() || stopOnPonderhit))
        || (worker.limits.movetime && elapsed >= worker.limits.movetime)
        || (worker.limits.nodes && worker.threads.nodes_searched() >= worker.limits.nodes))
        worker.threads.stop = true;
#else
    {
        if (
          // 3.
          (worker.limits.movetime && elapsed >= worker.limits.movetime)
          // 4.
          || (worker.limits.nodes && worker.threads.nodes_searched() >= worker.limits.nodes)
          // 5.
          || (tm.search_end && tm.search_end <= elapsed))

            worker.threads.stop = true;

        else if (!tm.search_end && worker.limits.use_time_management() &&
				 // 1.
				 (elapsed > tm.maximum()
				 // 2
				  || stopOnPonderhit))
            tm.set_search_end(elapsed);
    }


#endif
}

// 📌 Tablebase関係の処理。将棋では用いないのでコメントアウト。
#if STOCKFISH
// Used to correct and extend PVs for moves that have a TB (but not a mate) score.
// Keeps the search based PV for as long as it is verified to maintain the game
// outcome, truncates afterwards. Finally, extends to mate the PV, providing a
// possible continuation (but not a proven mating line).
// TBスコア（詰みスコアではない）を持つ指し手のPVを修正・延長する。
// 探索で得たPVは、勝敗の結果を維持すると確認できる部分まで残し、それ以降は切り詰める。
// 最後に詰みに向けてPVを延長し、可能な継続手順を示す。
// ただし、詰みが証明された手順とは限らない。
void syzygy_extend_pv(const OptionsMap&         options,
                      const Search::LimitsType& limits,
                      Position&                 root,
                      RootMove&                 rootMove,
                      Value&                    v,
                      const usize               multiPV) {

    auto t_start      = std::chrono::steady_clock::now();
    int  moveOverhead = int(options["Move Overhead"]);
    bool rule50       = bool(options["Syzygy50MoveRule"]);

    // Do not use more than moveOverhead / 2 ms, if time management is active.
    // Under 'nodestime' the pos.do_move() calls come for free.
    // 時間管理中はMultiPV全体でmoveOverhead / 2ミリ秒以内に収める。
    // nodestimeでは、ここでのpos.do_move()は探索ノード数に加算されない。
    auto time_abort = [&t_start, &moveOverhead, &limits, &multiPV]() -> bool {
        auto t_end = std::chrono::steady_clock::now();
        return !limits.npmsec && limits.use_time_management()
            && 2 * multiPV * std::chrono::duration<double, std::milli>(t_end - t_start).count()
                 >= moveOverhead;
    };

    if (time_abort())
        return;

    // Walk the PV on a copy that is never undone: the PV may exceed the
    // MAX_HIST states a Position keeps.
    // PVはPositionが保持するMAX_HIST手分の状態を超えることがあるため、
    // 局面のコピー上で進め、undoは行わない。
    std::unique_ptr<Position> walker = std::make_unique<Position>();
    Position&                 pos    = *walker;
    pos.set(root.fen(), root.is_chess960());
    pos.copy_state_infos(root);

    // Step 0, do the rootMove, no correction allowed, as needed for MultiPV in TB
    // Step 0. TB内のMultiPVで必要なため、rootMoveを修正せずに指す。

    pos.do_move(rootMove.pv[0]);
    int ply = 1;

    // Step 1, walk the PV to the last position in TB with correct decisive score
    // Step 1. 正しい勝敗スコアを持つTB内の最後の局面まで、PVをたどる。
    while (usize(ply) < rootMove.pv.size())
    {
        Move& pvMove = rootMove.pv[ply];

        RootMoves legalMoves;
        for (const auto& m : MoveList<ALL>(pos))
            legalMoves.emplace_back(m);

        TB::Config config = TB::rank_root_moves(options, pos, legalMoves, false, time_abort);
        RootMove&  rm     = *std::find(legalMoves.begin(), legalMoves.end(), pvMove);

        if (legalMoves[0].tbRank != rm.tbRank)
            break;

        ply++;

        pos.do_move(pvMove);

        // Do not allow for repetitions or drawing moves along the PV in TB regime
        // TBで結果が確定しているPV内では、局面の反復や引き分けになる手を許さない。
        if (config.rootInTB && ((rule50 && pos.is_draw(ply)) || pos.is_repetition(ply)))
        {
            pos.undo_move(pvMove);
            ply--;
            break;
        }

        // Full PV shown will thus be validated and end in TB. If we cannot
        // validate the full PV in time, we do not show it.
        // 表示するPV全体は検証され、終盤データベースの局面で終わる。
        // 制限時間内にPV全体を検証できなければ、そのPVは表示しない。
        if (config.rootInTB && time_abort())
            break;
    }

    // Resize the PV to the correct part
    // 正しいと確認できた部分までPVを切り詰める。
    rootMove.pv.resize(ply);

    // Step 2, now extend the PV to mate, as if the user explored syzygy-tables.info
    // using top ranked moves (minimal DTZ), which gives optimal mates only for simple
    // endgames e.g. KRvK.
    // Step 2. syzygy-tables.infoで最上位の手（DTZ最小）をたどるように、PVを詰みまで延長する。
    // この方法で最適な詰み手順が得られるのは、KRvKなどの単純な終盤に限られる。
    while (!(rule50 && pos.is_draw(0)))
    {
        if (time_abort())
            break;

        RootMoves legalMoves;
        for (const auto& m : MoveList<ALL>(pos))
        {
            auto& rm = legalMoves.emplace_back(m);
            pos.do_move(m);
            // Give a score of each move to break DTZ ties restricting opponent
            // mobility, but not giving the opponent a capture.
            // DTZが同じ手の優先順位を決めるため、各手を採点する。
            // 相手の合法手を減らしつつ、相手に駒を取る手を与えないようにする。
            for (const auto& mOpp : MoveList<ALL>(pos))
                rm.tbRank -= pos.capture(mOpp) ? 100 : 1;
            pos.undo_move(m);
        }

        // Mate found
        // 詰みが見つかった。
        if (legalMoves.empty())
            break;

        // Sort moves according to their above assigned rank.
        // This will break ties for moves with equal DTZ in rank_root_moves.
        // 上で付けた順位に従って指し手を並べ替える。
        // rank_root_movesでDTZが同じ手の優先順位を、この順序で決める。
        std::stable_sort(
          legalMoves.begin(), legalMoves.end(),
          [](const Search::RootMove& a, const Search::RootMove& b) { return a.tbRank > b.tbRank; });

        // The winning side tries to minimize DTZ, the losing side maximizes it
        // 勝っている側はDTZを最小にし、負けている側は最大にする。
        TB::Config config = TB::rank_root_moves(options, pos, legalMoves, true, time_abort);

        // If DTZ is not available we might not find a mate, so we bail out
        // DTZを利用できないと詰みまで到達できない可能性があるため、打ち切る。
        if (!config.rootInTB || config.cardinality > 0)
            break;

        ply++;

        Move& pvMove = legalMoves[0].pv[0];
        rootMove.pv.push_back(pvMove);

        pos.do_move(pvMove);
    }

    // Finding a draw in this function is an exceptional case, that cannot happen when rule50 is false or
    // during engine game play, since we have a winning score, and play correctly
    // with TB support. However, it can be that a position is draw due to the 50 move
    // rule if it has been reached on the board with a non-optimal 50 move counter
    // (e.g. 8/8/6k1/3B4/3K4/4N3/8/8 w - - 54 106 ) which TB with dtz counter rounding
    // cannot always correctly rank. See also
    // https://github.com/official-stockfish/Stockfish/issues/5175#issuecomment-2058893495
    // We adjust the score to match the found PV. Note that a TB loss score can be
    // displayed if the engine did not find a drawing move yet, but eventually search
    // will figure it out (e.g. 1kq5/q2r4/5K2/8/8/8/8/7Q w - - 96 1 )
    // この関数で引き分けが見つかるのは例外的であり、rule50が無効なら起きない。
    // また、勝ちのスコアを持ち、TBを利用して正しく指している通常のエンジン対局中にも起きない。
    // ただし、最適でない50手カウンターの値を伴って到達した局面では、50手ルールで
    // 引き分けになることがある。DTZカウンターを丸めたTBでは、上記の局面例のように
    // その順位を常に正しく判定できるとは限らない。詳細は上記リンクを参照。
    // 見つかったPVに合わせてスコアを修正する。引き分けにする手がまだ見つかっていない間は
    // TBの負けスコアを表示する場合があるが、最終的には探索によって引き分けと判明する。
    if (pos.is_draw(0))
        v = VALUE_DRAW;

    // Inform if we couldn't get a full extension in time
    // 制限時間内にPVを最後まで延長できなかった場合は通知する。
    if (time_abort())
        sync_cout
          << "info string Syzygy based PV extension requires more time, increase Move Overhead as needed."
          << sync_endl;
}
#endif


#if STOCKFISH
void SearchManager::output_pv(Search::Worker&           worker,
#else
void SearchManager::output_pv(Search::YaneuraOuWorker&   worker,
#endif
                              const ThreadPool&         threads,
                              const TranspositionTable& tt,
                              Depth                     depth,
                              bool                      hold) {

#if !STOCKFISH
    heldPv.clear();
#endif

    const auto nodes     = threads.nodes_searched();
    auto&      rootMoves = worker.rootMoves;
    auto&      pos       = worker.rootPos;
    usize      multiPV   = std::min(usize(worker.options["MultiPV"]), rootMoves.size());
#if STOCKFISH
    u64        tbHits    = threads.tb_hits() + (worker.tbConfig.rootInTB ? rootMoves.size() : 0);
#endif

    for (usize i = 0; i < multiPV; ++i)
    {
        bool usePreviousScore = rootMoves[i].score == -VALUE_INFINITE;

        if (depth == 1 && usePreviousScore && i > 0)
            continue;

        Depth d = usePreviousScore ? std::max(1, depth - 1) : depth;
        Value v = usePreviousScore ? rootMoves[i].previousScore : rootMoves[i].uciScore;

        if (v == -VALUE_INFINITE)
            v = VALUE_ZERO;

#if STOCKFISH
        bool isTBScore = worker.tbConfig.rootInTB && !is_mate_or_mated(v);
        v              = isTBScore ? rootMoves[i].tbScore : v;

        // Potentially correct and extend the PV, and in exceptional cases v.
        // Previous PVs have already been extended. Inexact flags indicate an unreliable PV.
        // 必要に応じてPVを修正・延長し、例外的な場合には評価値も処理する。
        // 前回のPVはすでに延長済みであり、inexactフラグは信頼できないPVを示す。
        if (is_decisive(v) && !is_mate_or_mated(v) && !usePreviousScore
            && (!rootMoves[i].is_inexact() || isTBScore))
            syzygy_extend_pv(worker.options, worker.limits, pos, rootMoves[i], v, multiPV);
#endif

#if !STOCKFISH
        // A score from the previous iteration must use that iteration's PV too.
        // 前回の反復のスコアを表示するときは、PVもその反復のものを使う。
        // 最初の反復に入る前にstopされた場合は、前回PVがまだないので現在の合法手を使う。
        const auto& pvMoves = usePreviousScore && !rootMoves[i].previousPV.empty()
                                ? rootMoves[i].previousPV : rootMoves[i].pv;
#endif

        std::string pv;
#if STOCKFISH
        for (Move m : usePreviousScore ? rootMoves[i].previousPV : rootMoves[i].pv)
            pv += UCIEngine::move(m, pos.is_chess960()) + " ";
#else
		// 🌈 やねうら王では、consideration_modeのときは置換表からPVをかき集める。
        if (worker.main_manager()->search_options.consideration_mode)
        {
            Move      moves[MAX_PLY + 1];

            int       ply = 0;

            while (ply < MAX_PLY)
            {
                // 千日手はそこで終了。ただし初手はPVを出力。
                // 千日手がベストのとき、置換表を更新していないので
                // 置換表上はMove::none()がベストの指し手になっている可能性があるので早めに検出する。
                auto rep = pos.is_repetition(ply);
                if (rep != REPETITION_NONE && ply >= 1)
                {
                    // 千日手でPVを打ち切るときはその旨を表示
                    pv += to_usi_string(rep) + ' ';
                    break;
                }

                Move m;

                // まず、rootMoves.pvを辿れるところまで辿る。
                // rootMoves[i].pv[0]は宣言勝ちの指し手(Move::win())の可能性があるので注意。
                if (ply < int(pvMoves.size()))
                    m = pvMoves[ply];
                else
                {
                    // 次の手を置換表から拾う。
                    auto [ttHit, ttData, ttWriter] = tt.probe(pos.key(), pos);
                    // 置換表になかった
                    if (!ttHit)
                        break;

                    m = ttData.move;

                    // leaf nodeはわりと高い確率でMove::none()
                    if (m == Move::none())
                        break;

                    // 宣言勝ちは再確認し、下で終局マーカーを出力してPVを打ち切る。
                    if (m == Move::win())
                    {
                        if (pos.DeclarationWin() != Move::win())
                            break;
                    }
                    // 通常手はpseudo_legalとlegalを確認してから局面を進める。
                    else if (!(pos.pseudo_legal_s<true>(m) && pos.legal(m)))
                        break;
                }
                // leaf node末尾にMove::resign()があることはないが、
                // 詰み局面で呼び出されると1手先がmove resignなので、これでdo_move()するのは
                // 非合法だから、do_move()せずにループを抜ける。
                if (!m.is_ok())
                {
                    pv += USIEngine::move(m) + ' ';
                    break;
                }

                moves[ply] = m;
                pv += USIEngine::move(m) + ' ';

                pos.do_move(m);
                ++ply;
            }
            while (ply > 0)
                pos.undo_move(moves[--ply]);
		}
        else
            for (Move m : pvMoves)
                pv += USIEngine::move(m) + ' ';
#endif

        // Remove last whitespace
        // 最後の空白を削除する

        if (!pv.empty())
            pv.pop_back();

#if STOCKFISH
        auto wdl = worker.options["UCI_ShowWDL"] ? UCIEngine::wdl(v, pos) : "";
#endif
        // Scores cannot be both exact and inexact
        // 下界と上界のinexactフラグが同時に立つ状態は認めない。
        assert(!(rootMoves[i].inexactLower && rootMoves[i].inexactUpper));
        auto bound = rootMoves[i].inexactLower ? "lowerbound"
                   : rootMoves[i].inexactUpper ? "upperbound"
                                               : "";

        InfoFull info;

        info.depth    = d;
        info.selDepth = rootMoves[i].selDepth;
        info.multiPV  = i + 1;
#if STOCKFISH
        // StockfishではValueとPositionからScore型に変換する。
        info.score    = {v, pos};
        info.wdl      = wdl;
#else
        info.score = v;
#endif

#if STOCKFISH
        // TB and previous scores are exact, even though their flags may say otherwise
        // フラグが未確定値を示していても、TBと前回の反復のスコアは確定値として扱う。
        if (!(isTBScore || usePreviousScore))
#else
        if (!usePreviousScore)
#endif
            info.bound = bound;

        TimePoint time = std::max(TimePoint(1), tm.elapsed_time());
        info.timeMs    = time;
        info.nodes     = nodes;
        info.nps       = nodes * 1000 / time;
#if STOCKFISH
        info.tbHits    = tbHits;
#endif
        info.pv       = pv;
        info.hashfull = tt.hashfull();

#if !STOCKFISH
        if (hold)
            heldPv.emplace_back(info, pv);
        else
#endif
            updates.onUpdateFull(info);
    }
}

// Called in case we have no ponder move before exiting the search,
// for instance, in case we stop the search during a fail high at root.
// We try hard to have a ponder move to return to the GUI, otherwise
// in case of 'ponder on' we have nothing to think about.

// 探索を終了する前にponder moveがない場合に呼び出されます。
// 例えば、rootでfail highが発生して探索を中断した場合などです。
// GUIに返す予想手をできる限り見つける。
// 予想手がないと、ponderが有効でも次に考える指し手がなくなるためである。

#if STOCKFISH
bool RootMove::extract_ponder_from_tt(const TranspositionTable& tt, Position& pos) {
#else
// 🌈 やねうら王では、反復深化で見つかったponder候補の手も使う。
bool RootMove::extract_ponder_from_tt(const TranspositionTable& tt,
                                    Position&                 pos,
                                    Move                      ponder_candidate) {
#endif

#if STOCKFISH
    assert(pv.size() == 1 && pv[0] != Move::none());

#else
    ASSERT_LV3(pv.size() == 1);

    // 将棋では投了や宣言勝ちを返す場合もあるため、通常の指し手であることを確認する。
    // Move::resign()やMove::win()で局面を進めてはいけない。

    if (!pv[0].is_ok())
        return false;
#endif

    pos.do_move(pv[0]);

#if STOCKFISH
    if (!pos.is_draw(1))
    {
        auto [ttHit, ttData, ttWriter] = tt.probe(pos.key());
        if (ttHit && ttData.move && pos.legal(ttData.move))
            pv.push_back(ttData.move);
    }
#else
    auto [ttHit, ttData, ttWriter] = tt.probe(pos.key(), pos);

    // A TT hit may contain only a score, without a usable move.
    // TTにヒットしても、評価値だけで有効な指し手が登録されていない場合がある。
    if (ttHit && ttData.move.is_ok())
    {
        Move m = ttData.move;
        if (pos.pseudo_legal_s<true>(m) && pos.legal(m))
            pv.push_back(m);
    }
    // 置換表にもなかったので以前のiteration時のpv[1]をほじくり返す。
    // 🌈 やねうら王独自改良
    else if (ponder_candidate)
    {
        Move m = ponder_candidate;
        if (pos.pseudo_legal_s<true>(m) && pos.legal(m))
            pv.push_back(m);
    }
#endif

    pos.undo_move(pv[0]);
    return pv.size() > 1;
}

}  // namespace YaneuraOu

#if !STOCKFISH
using namespace YaneuraOu;
namespace {

// 自作のエンジンのentry point
void engine_main() {

	// ここで作ったエンジン
    auto engine = std::make_unique<YaneuraOuEngine>();

    // USIコマンドの応答部
    auto usi = std::make_unique<USIEngine>();
    usi->set_engine(*engine);  // エンジン実装を差し替える。
    usi->enqueue_startup_commands(CommandLine::g);

#if defined(__EMSCRIPTEN__)
    // 🌈 wasmではloop()が即座にreturnするので、インスタンスを保持したうえでJS側に制御を返す。
    //     以後のコマンドはusi_command()経由で実行される。
    wasm_keep_alive(std::move(engine), std::move(usi));
#else
    // USIコマンドの応答のためのループ
    usi->loop();
#endif
}

// このentry pointを登録しておく。
static EngineFuncRegister r(engine_main, "YaneuraOuEngine", 0);
}
#endif

#endif // defined(YANEURAOU_ENGINE)
