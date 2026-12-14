#include "../../config.h"

#if defined(YANEURAOU_ENGINE)
#if !STOCKFISH

#include "yaneuraou-engine.h"
#include "search_tuning.h"

#include <memory>
#include <sstream>
#include <vector>

#include "../../evaluate.h"
#include "../../usi.h"

namespace YaneuraOu {

using namespace Search;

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
              // 同じフォルダのファイルを書き換えただけでは読み直さない。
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
    // プロセス共通の値を、このEngineのオプション初期値に揃える。
    Eval::NNUE::FV_SCALE = int(options["FV_SCALE"]);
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

#if defined(ENABLE_SEARCH_TREE_SAMPLING) && (defined(EVAL_NNUE) || defined(EVAL_SFNN))
    // 空のファイル名または確率0では収集しない。
    options.add("SearchTreeSampleFile", Option(""));
    options.add("SearchTreeSampleRate", Option("0.0"));
    // 🌈 [パッチ] 書き出す局面の選び方。Random は本家と同じ。DepthLeaf は "go depth N" の最後の反復で
    //     N 手目に来た局面から、1 回の探索につき最大 SearchTreeSamplePerSearch 局面 (0 なら全部)。
    options.add("SearchTreeSampleMode", Option(std::vector<std::string>{"Random", "DepthLeaf"}, "Random"));
    options.add("SearchTreeSamplePerSearch", Option(1, 0, 1000000));
    // 🌈 [パッチ] DepthLeaf の候補の絞り込みと選び方 (yaneuraou-search.cpp の SearchTreeSampleMode の説明を参照)。
    options.add("SearchTreeSampleMaxStatic", Option(0, 0, 100000));
    options.add("SearchTreeSampleQuiet", Option(false));
    options.add("SearchTreeSampleWeight", Option(std::vector<std::string>{"Uniform", "Balanced"}, "Uniform"));
    options.add("SearchTreeSampleBalanceScale", Option(600, 1, 100000));
#endif // defined(ENABLE_SEARCH_TREE_SAMPLING) && (defined(EVAL_NNUE) || defined(EVAL_SFNN))

    options.add("DrawValueBlack", Option(-2, -30000, 30000));
    options.add("DrawValueWhite", Option(-2, -30000, 30000));

    // 投了スコア
    options.add("ResignValue", Option(99999, 0, 99999));

	// 📌 SearchOptionsが用いるオプションの追加

	searchOptions.add_options(options);

	// 📌 TimeManagementが用いるオプションの追加

    TimeManagement::add_options(options, 120);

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

    Search::register_tuning_options();


	// もしTUNE()マクロで新たにパラメーターを追加したなら、それを反映させる。
	Tune::init(options);
}

// "isready"のタイミングでの初期化処理。
void YaneuraOuEngine::isready() {

    wait_for_search_finished();
    if (apply_pending_numa_config())
        hashNeedsReallocation = true;

	// 🌈 やねうら王独自オプションの内容を設定などに反映させる。

#if defined(USE_CLASSIC_EVAL) || defined(EVAL_SFNN)
    // 📌 評価関数のパラメーターを読み込む。
    //     評価関数パラメーターの読み込み処理が必要。
#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
    if (networkNeedsReload)
    {
        // 旧Workerは待機済みだが、resize_threads()までは存在する。
        // Workerは個々のネットワーク複製ではなくnetworkコンテナーを参照し、
        // 読み替え後は再生成されてキャッシュも初期化される。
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
    // 局面と、共通Engineが保持する開始局面・手順を一緒に初期化する。
    Engine::set_position(StartSFEN, {});
#endif

	// 基底Engineのisready()もresize_threads()とreadyokを行う。
	// 通常探索はその間にTTの初期化などを行うため、ここで個別に実行する。

	// エンジン設定のスレッド数を反映させる。
    // 派生classのresize_threads()も呼び、TT初期化はこの後に一度だけ行う。
    deferHashClear = true;
    resize_threads();
    deferHashClear = false;

	// 派生classがresize_threads()をoverrideした場合も初期化を保証する。
    tt.clear(threads);

	// 定跡の読み込み
    book.read_book();

    Search::apply_tuning_values();


    sync_cout << "readyok" << sync_endl;
}

// スレッド数を反映させる関数
void YaneuraOuEngine::resize_threads() {
    // 通常探索用のWorkerと置換表を設定し直す。

    // ThreadPool::wait_for_search_finished()は補助Workerだけを待つため、
    // 共有表の再構築より前にメインWorkerを待つ。
    wait_for_search_finished();

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
    // Worker::clear()はネットワークを参照するため、未読み込みの間は生成を保留する。
    if (!network.get_if_initialized())
    {
        sync_cout << "info string resize_threads requires isready" << sync_endl;
        return;
    }
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

    hashNeedsReallocation |= threads.size() != usize(options["Threads"]);

    // Reductions lookup table indexed by depth or move number.
    // 深さまたは指し手番号を添字にするreductionsの参照表。
    // 全Workerで1つの表を共有する。SPSAの係数変更を反映するため、
    // 探索終了を待ってからWorker生成前に再構築する。別Engineの表とは共有しない。
    Search::initialize_reductions(reductions);


    // 📌 スレッド数のリサイズ

    threads.set(numaContext.get_numa_config(), {options, threads, tt, sharedHists, network,
                                                 reductions, book, searchOptions},
                updateContext);

	// 仮想handlerを通して置換表を割り当てる。初期化はネットワーク複製後に行い、
    // isready()での従来のNUMA配置と初期化順序を保つ。
    const bool wasHashClearDeferred = deferHashClear;
    deferHashClear = true;
	set_tt_size(options["USI_Hash"]);
    deferHashClear = wasHashClearDeferred;

    // 📌 NUMAの設定

    // スレッドの用いる評価関数パラメーターが正しいNUMAに属するようにする
    threads.ensure_network_replicated();

    // 外部からresize_threads()を直接呼んだ場合も、置換表を初期化する。
    if (!deferHashClear)
        tt.clear(threads);
}

YaneuraOuEngine::YaneuraOuEngine() :
    network(numaContext) {}

void YaneuraOuEngine::go(Search::LimitsType& limits) {
    ASSERT_LV3(limits.perft == 0);
    verify_network();
    threads.start_thinking(options, pos, limits);
}

void YaneuraOuEngine::stop() { threads.stop = true; }

void YaneuraOuEngine::wait_for_search_finished() {
    // isready前はスレッドがまだ生成されていないことがある。
    if (!threads.empty())
        threads.main_thread()->wait_for_search_finished();
}

std::vector<std::pair<usize, usize>> YaneuraOuEngine::get_bound_thread_count_by_numa_node() const {
    auto                                 counts = threads.get_bound_thread_count_by_numa_node();
    const NumaConfig&                    cfg    = numaContext.get_numa_config();
    std::vector<std::pair<usize, usize>> ratios;
    NumaIndex                            n = 0;
    for (; n < counts.size(); ++n)
        ratios.emplace_back(counts[n], cfg.num_cpus_in_numa_node(n));
    if (!counts.empty())
        for (; n < cfg.num_numa_nodes(); ++n)
            ratios.emplace_back(0, cfg.num_cpus_in_numa_node(n));
    return ratios;
}

std::string YaneuraOuEngine::thread_allocation_information_as_string() const {
    std::stringstream ss;

    usize threadsSize = threads.size();
    ss << "Using " << threadsSize << (threadsSize > 1 ? " threads" : " thread");

    auto boundThreadsByNodeStr = thread_binding_information_as_string();
    if (boundThreadsByNodeStr.empty())
        return ss.str();

    ss << " with NUMA node thread binding: ";
    ss << boundThreadsByNodeStr;

    return ss.str();
}

// 🌈 "ponderhit"に対する処理。
void YaneuraOuEngine::set_ponderhit(bool b) {

	// 📝 ponderhitしたので、やねうら王では、
    //     現在時刻をtimer classに保存しておく必要がある。
	// 💡 ponderフラグを変更する前にこちらを先に実行しないと
	//     ponderフラグを見てponderhitTimeを参照して間違った計算をしてしまう。
    if (!threads.empty())
    {
        auto* manager = threads.main_manager();
        manager->tm.ponderhitTime = now();
        manager->ponder = b;
    }
}

// 置換表の割り当て
void YaneuraOuEngine::set_tt_size(usize mb){
	wait_for_search_finished();
	tt.resize(mb, threads, hashNeedsReallocation);
    hashNeedsReallocation = false;
    if (!deferHashClear)
        tt.clear(threads);
}

// 置換表の使用率を返す。
// 🌈 やねうら王では派生class側でget_hashfull()を実装する。
int YaneuraOuEngine::get_hashfull(int maxAge) const
{
	return tt.hashfull(maxAge);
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
    if (threads.empty())
    {
        sync_cout << "info string eval requires isready" << sync_endl;
        return;
    }

    // NNUE/SFNNには両玉の位置を前提とする特徴量がある。
    if (pos.square<KING>(BLACK) == SQ_NB || pos.square<KING>(WHITE) == SQ_NB)
    {
        sync_cout << "Final evaluation: none (both kings required)" << sync_endl;
        return;
    }

    std::unique_ptr<Position> p = std::make_unique<Position>();
    p->set(pos.sfen());

    verify_network();

    // 王手されている局面の静的評価は探索では使わない。
    if (p->checkers())
    {
        sync_cout << "Final evaluation: none (in check)" << sync_endl;
        return;
    }

    const Value value = Eval::evaluate(*network, *p);
    sync_cout << "Final evaluation: " << USIEngine::to_cp(value)
              << " cp (side to move), " << value << " (internal units)" << sync_endl;
}

// 現在の局面の評価値を出力する。
Value YaneuraOuEngine::evaluate() const {
	// 読み込み前や片玉局面では、評価関数を呼び出せない。
    if (threads.empty() || pos.square<KING>(BLACK) == SQ_NB || pos.square<KING>(WHITE) == SQ_NB)
        return VALUE_NONE;
	verify_network();
    return Eval::evaluate(*network, pos);
}

std::unique_ptr<IEngine> make_engine() {
    return std::make_unique<YaneuraOuEngine>();
}

} // namespace YaneuraOu

#endif // !STOCKFISH
#endif // defined(YANEURAOU_ENGINE)
