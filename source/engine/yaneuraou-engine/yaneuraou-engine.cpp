#include "../../config.h"

#if defined(YANEURAOU_ENGINE)
#if !STOCKFISH

#include "yaneuraou-engine.h"

#include <algorithm>
#include <atomic>
#include <fstream>
#include <limits>
#include <sstream>
#include <vector>

#include "../../evaluate.h"
#include "../../extra/sfen_packer.h"
#include "../../usi.h"

namespace YaneuraOu {

// 探索パラメーターの生成コードはyaneuraou-search.cppに置く。
namespace Search {
void register_tuning_options();
void apply_tuning_values();
void initialize_reductions(std::array<int, MAX_MOVES>& reductions);
}

using namespace Search;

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

	searchOptions.add_options(options);

	// 📌 TimeManagementが用いるオプションの追加

    TimeManagement::add_options(options);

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
    pos.set(StartSFEN);
#endif

	// 📌 基本設定(base classのisready()を呼び出してやる)
	//Engine::isready();
	// 🤔 ttのclearに先立ち、ThreadPoolがスレッドを用意してくれていないといけない。

	// エンジン設定のスレッド数を反映させる。
    resize_threads();

	// 置換表のclear
	tt.clear(threads);

	// 定跡の読み込み
    book.read_book();

    Search::apply_tuning_values();


    sync_cout << "readyok" << sync_endl;
}

// スレッド数を反映させる関数
void YaneuraOuEngine::resize_threads() {
    // 通常探索用のWorkerと置換表を設定し直す。

    // 📌 探索の終了を待つ
    threads.wait_for_search_finished();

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

	// 置換表の割り当て
	set_tt_size(options["USI_Hash"]);

    // 📌 NUMAの設定

    // スレッドの用いる評価関数パラメーターが正しいNUMAに属するようにする
    threads.ensure_network_replicated();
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
    const auto counts = threads.get_bound_thread_count_by_numa_node();
    const auto& cfg = numaContext.get_numa_config();
    std::vector<std::pair<usize, usize>> ratios;
    NumaIndex n = 0;
    for (; n < counts.size(); ++n)
        ratios.emplace_back(counts[n], cfg.num_cpus_in_numa_node(n));
    if (!counts.empty())
        for (; n < cfg.num_numa_nodes(); ++n)
            ratios.emplace_back(0, cfg.num_cpus_in_numa_node(n));
    return ratios;
}

std::string YaneuraOuEngine::thread_allocation_information_as_string() const {
    const auto count = threads.size();
    auto result = "Using " + std::to_string(count) + (count > 1 ? " threads" : " thread");
    const auto binding = thread_binding_information_as_string();
    return binding.empty() ? result : result + " with NUMA node thread binding: " + binding;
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

// 🌈 qsearch_psvコマンド用。(教師データをqsearchのpv leafに置換するコマンド)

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
bool qsearch_psv_record(Worker& worker, PsvRecord& record, QSearchPsvStats& stats) {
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
                auto* worker = threads.begin()[threadId]->worker.get();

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

std::unique_ptr<IEngine> make_engine() {
    return std::make_unique<YaneuraOuEngine>();
}

} // namespace YaneuraOu

#endif // !STOCKFISH
#endif // defined(YANEURAOU_ENGINE)
