#include "engine.h"

#include <algorithm>
#include <cassert>
#include <filesystem>
#include <iosfwd>
#include <memory>
#include <ostream>
#include <sstream>
#include <string_view>
#include <utility>
#include <vector>

#if !STOCKFISH
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#endif

#include "evaluate.h"
#include "misc.h"
#if STOCKFISH
#include "nnue/network.h"
#include "nnue/nnue_common.h"
#endif
#include "numa.h"
#include "perft.h"
#include "position.h"
#include "search.h"
#if STOCKFISH
#include "shm.h"
#include "syzygy/tbprobe.h"
#endif
#include "types.h"
#include "usi.h"
#include "usioption.h"

#if !STOCKFISH
#include "extra/tools.h"
#include "book/book.h"
#endif

namespace YaneuraOu {

#if STOCKFISH
namespace NN = Eval::NNUE;
#endif

int MaxThreads = std::max(1024, 4 * int(get_hardware_concurrency()));

// The default configuration will attempt to group L3 domains up to 32 threads.
// This size was found to be a good balance between the Elo gain of increased
// history sharing and the speed loss from more cross-cache accesses (see
// PR#6526). The user can always explicitly override this behavior.

// デフォルトの設定では、L3 ドメインを最大 32 スレッドまでまとめようとします。
// このサイズは、履歴共有が増えることによる Elo の向上と、
// キャッシュをまたぐアクセスが増えることによる速度低下との
// バランスが良いことが確認されています（PR#6526 を参照）。
// ユーザーは、この挙動を明示的に上書きすることができます。

constexpr NumaAutoPolicy DefaultNumaPolicy = BundledL3Policy{32};

#if STOCKFISH
Engine::Engine(std::optional<std::filesystem::path> path) :
    binaryDirectory(path ? CommandLine::get_binary_directory(*path) : std::filesystem::path{}),
    numaContext(NumaConfig::from_system(DefaultNumaPolicy)),
    threads(),
    networkFile{std::nullopt, ""},
    network(numaContext, get_default_network()) {

    pos.set(StartFEN, false);

    options.add(  //
      "Debug Log File", Option("", [](const Option& o) {
          start_logger(path_from_utf8(std::string(o)));
          return std::nullopt;
      }));

    options.add(  //
      "NumaPolicy", Option("auto", [this](const Option& o) {
          if (!set_numa_config_from_option(o))
              return "NumaPolicy: invalid value '" + std::string(o) + "', keeping previous config.";
          return numa_config_information_as_string() + "\n"
               + thread_allocation_information_as_string();
      }));

    options.add(  //
      "Threads", Option(1, 1, MaxThreads, [this](const Option&) {
          resize_threads();
          return thread_allocation_information_as_string();
      }));

    options.add(  //
      "Hash", Option(16, 1, MaxHashMB, [this](const Option& o) {
          set_tt_size(o);
          return std::nullopt;
      }));

    options.add(  //
      "Clear Hash", Option([this](const Option&) {
          search_clear();
          return std::nullopt;
      }));

    options.add(  //
      "Ponder", Option(false));

    options.add(  //
      "MultiPV", Option(1, 1, MAX_MOVES));

    options.add("Skill Level", Option(20, 0, 20));

    options.add("Move Overhead", Option(10, 0, 5000));

    options.add("nodestime", Option(0, 0, 10000));

    options.add("UCI_Chess960", Option(false));

    options.add("UCI_LimitStrength", Option(false));

    options.add("UCI_Elo",
                Option(Stockfish::Search::Skill::LowestElo, Stockfish::Search::Skill::LowestElo,
                       Stockfish::Search::Skill::HighestElo));

    options.add("UCI_ShowWDL", Option(false));

    options.add(  //
      "SyzygyPath", Option("", [](const Option& o) {
          Tablebases::init(o);
          return std::nullopt;
      }));

    options.add("SyzygyProbeDepth", Option(1, 1, 100));

    options.add("Syzygy50MoveRule", Option(true));

    options.add("SyzygyProbeLimit", Option(7, 0, 7));

    options.add(  //
      "EvalFile", Option(EvalFileDefaultName, [this](const Option& o) {
          load_network(path_from_utf8(std::string(o)));
          return std::nullopt;
      }));

    threads.clear();
    threads.ensure_network_replicated();
    resize_threads();
}

#else
Engine::Engine() :
	numaContext(NumaConfig::from_system(DefaultNumaPolicy)),
	threads(),
    network(numaContext)
{

#if !defined(USE_CLASSIC_EVAL)
	// 局面は平手の開始局面にしておく。
	pos.set(StartSFEN);
	// ⚠ CLASSIC EVALは、Position::set()の途中でcompute_eval()を呼び出すので
	//     その時に評価関数の初期化がなされるが、その時点では評価関数の読み込みが
	//     完了していないので、アクセス違反で落ちる。
#endif

    // 派生クラスの初期化前なので、ここではスレッドを生成しない。
    // オプション登録と派生クラスの初期化後にresize_threads()で設定を反映する。
    // リソース設定を遅延反映するエンジンでは、isready()でまとめて反映する。

}

void Engine::usi()
{
#if STOCKFISH
    sync_cout << "id name " << engine_info(true) << "\n"
              << engine.get_options() << sync_endl;

    sync_cout << "uciok" << sync_endl;
#else
    sync_cout << "id name "
              << engine_info(get_engine_name(), get_engine_author(), get_engine_version(),
                             get_eval_name())
              << get_options() << sync_endl;

    sync_cout << "usiok" << sync_endl;
#endif
}

// どのエンジンでも共通で必要なエンジンオプションを生やす。
// NumaPolicy、USI_Ponder、Stochastic_Ponder、DepthLimit、NodesLimit、DebugLogFile。
void Engine::add_base_options() {

    // NumaPolicy
    //   Numaの割り当て方針
    //
    // none       : 単一のNUMAノード、スレッドバインディングなしを想定。
    // system     : システムから利用可能なNUMA情報を使用し、それに応じてスレッドをバインドします。
    // auto       : デフォルト;システムに基づいてsystemとnoneを自動的に選択。
    // hardware   : 基盤ハードウェアからのNUMA情報を使用し、それに応じてスレッドをバインドし、
    //				以前のアフィニティをオーバーライドします。
    //				すべてのスレッドを使用しない場合（Windows 10やChessBaseなどの特定のGUIなど）に使用してください。
    // [[custom]] : NUMAドメインごとに利用可能なCPUを正確に指定します。
    //				':'はNUMAノードを区切り、','はCPUインデックスを区切ります。
    //				CPUインデックスには「最初-最後」の範囲構文をサポートします。
    //				例:0-15,32-47:16-31,48-63
    //
    // 🔍  https://github.com/official-stockfish/Stockfish/wiki/UCI-&-Commands#numapolicy

    options.add(  //
      "NumaPolicy", Option("auto", [this](const Option& o) {
          // 注意: Stockfish def601ccにも残る挙動を維持している。
          // 不正値を拒否しても、Option::currentValueは元に戻らない。
          // NUMA構成自体は維持されるが、後のThreadPool::set()はその不正な文字列を読み、
          // none/auto以外としてバインドを有効にする場合がある。上流の修正時に見直す。
          if (!set_numa_config_from_option(o))
              return "NumaPolicy: invalid value '" + std::string(o) + "', keeping previous config.";
          return numa_config_information_as_string() + "\n"
               + thread_allocation_information_as_string();
      }));

    // ponderの有無
    // 📝 TimeManagementがこのoptionを持っていることを仮定している。
    // 🤔 思考Engineである以上はUSI_Ponderをサポートすべきだと思う。
    options.add(  //
      "USI_Ponder", Option(false, [this](const Option& o) {
          usi_ponder = o;
          return std::nullopt;
      }));

	// 確率的Ponder
	options.add(  //
      "Stochastic_Ponder", Option(false, [this](const Option& o) {
          stochastic_ponder = o;
		return std::nullopt;
	}));

    // 🤔 思考エンジンである以上、limits.depth, nodesには従うはずで、
    //     これを固定で制限する思考エンジンオプションはdefaultで生えてていいと思うんだよなー。

    // 探索深さ制限。0なら無制限。
    // 📝 "go"コマンドで、このオプションが指定されていたら、limits.depthのdefault値をこれに変更する。
    options.add(  //
      "DepthLimit", Option(0, 0, int_max));

    // 探索ノード制限。0なら無制限。
    // 📝 "go"コマンドで、このオプションが指定されていたら、limits.nodesのdefault値をこれに変更する。
    options.add(  //
      "NodesLimit", Option(0, 0, int64_max));

    // デバッグ用にログファイルへ書き出す。
    options.add(  //
      "DebugLogFile", Option("", [](const Option& o) {
          start_logger(path_from_utf8(std::string(o)));
          return std::nullopt;
      }));
}

void Engine::add_options() {

    // 📌 最低限のoptionを生やす。
    //     これが要らなければ、このEngine classを派生させて、add_optionsをoverrideして、
    //     このadd_options()を呼び出さないようにしてください。
    // ⚠ だとして、その時にもresize_threads()は呼び出して、スレッド自体は生成するようにしてください。

    options.add(  //
      // 📝 やねうら王では default threadを4に変更する。
      //     過去にdefault設定のまま対局させて「やねうら王弱い」という人がいたため。
      "Threads", Option(4, 1, MaxThreads, [this](const Option&) -> std::optional<std::string> {
          if (deferResourceOptions)
              return std::nullopt;
          resize_threads();
          return thread_allocation_information_as_string();
      }));

    // 基本オプションを生やす。
    add_base_options();

    // ここでは共通オプションの登録だけを行う。
    // スレッド生成・TT確保は各Engineの初期化経路で行い、
    // 遅延反映を使うエンジンではisready()で設定をまとめて反映する。
}

#endif

#if !STOCKFISH
// NumaConfig(numaContextのこと)を Options["NumaPolicy"]の値 から設定する。
bool Engine::set_numa_config_from_option(const std::string& o) {
    // 遅延反映を使うエンジンでは、検証済みのNUMA構成をisready()まで保持する。
    auto set_config = [this](NumaConfig&& config) {
        if (deferResourceOptions)
            pendingNumaConfig = std::move(config);
        else
            numaContext.set_numa_config(std::move(config));
    };

    if (o == "auto" || o == "system")
        set_config(NumaConfig::from_system(DefaultNumaPolicy));
    else if (o == "hardware")
        // Don't respect affinity set in the system.
        // システムで設定されたアフィニティーを考慮しない。
        set_config(NumaConfig::from_system(DefaultNumaPolicy, false));
    else if (o == "none")
        set_config(NumaConfig{});
    else
    {
        auto parsed = NumaConfig::from_string(o);
        if (!parsed.has_value())
            return false;
        set_config(std::move(*parsed));
    }

    if (deferResourceOptions)
        return true;

    // Force reallocation of threads in case affinities need to change.
    // アフィニティーの変更に備え、スレッドを再生成する。
    resize_threads();
    threads.ensure_network_replicated();
    return true;
}


// blocking call to wait for search to finish
// 探索の完了を待機する。(完了したらリターンする)
void Engine::wait_for_search_finished() {
#if !STOCKFISH
	// やねうら王では、まだスレッド初期化が終わっていない可能性がある。
	// スレッドが生成されていないとmain_thread()がないので、この場合、無視する。
    if (!threads.size())
        return;
#endif

	threads.main_thread()->wait_for_search_finished();
}

// "position"コマンドの下請け。
// sfen文字列 + movesのあとに書かれていた(USIの)指し手文字列から、現在の局面を設定する。
std::optional<PositionSetError> Engine::set_position(const std::string&              sfen,
                                                     const std::vector<std::string>& moves) {

	// Drop the old state and create a new one
	// 古い状態を破棄して新しい状態を作成する

	auto err = pos.set(sfen /*, options["UCI_Chess960"]*/ );
	if (err.has_value())
		return err;

#if !STOCKFISH
    std::vector<Move> moves0;
#endif

	for (const auto& move : moves)
	{
		auto m = USIEngine::to_move(pos, move);

		if (m == Move::none())
			return PositionSetError("Illegal move: " + move);

		if (m == Move::null())
			pos.do_null_move();
		else
			pos.do_move(m);

#if !STOCKFISH
		moves0.emplace_back(m);
#endif
	}

#if !STOCKFISH
	// 🌈 やねうら王では、ここに保存しておくことになっている。
    game_root_sfen = sfen;
	moves_from_game_root = std::move(moves0);
#endif

	return std::nullopt;
}



void Engine::isready()
{
	// エンジン設定のスレッド数を反映させる。
	resize_threads();

	sync_cout << "readyok" << sync_endl;
}

#endif // !STOCKFISH

#if STOCKFISH
std::variant<u64, PositionSetError>
Engine::perft(const std::string& fen, Depth depth, bool isChess960) {
#else
std::variant<u64, PositionSetError>
Engine::perft(const std::string& fen, Depth depth) {
#endif
	verify_network();

#if STOCKFISH
    return Benchmark::perft(fen, depth, isChess960);
#else
	return Benchmark::perft(fen, depth);
#endif
}


void Engine::go(Search::LimitsType& limits) {
	ASSERT_LV3(limits.perft == 0);
	//verify_network();

	threads.start_thinking(options, pos, limits);
}

void Engine::stop() { threads.stop = true; }

void Engine::search_clear() {
#if STOCKFISH
    wait_for_search_finished();

    tt.clear(threads);
    threads.clear();

    // TODO: does not work with multiple instances
    // TODO: 複数のインスタンスでは動作しない。
    Tablebases::init(options["SyzygyPath"]);  // Free mapped files
#else
	// benchコマンドから内部的に呼び出す。
    wait_for_search_finished();
    isready();
#endif
}

void Engine::set_on_update_no_moves(std::function<void(const Engine::InfoShort&)>&& f) {
    updateContext.onUpdateNoMoves = std::move(f);
}

void Engine::set_on_update_full(std::function<void(const Engine::InfoFull&)>&& f) {
    updateContext.onUpdateFull = std::move(f);
}

void Engine::set_on_iter(std::function<void(const Engine::InfoIter&)>&& f) {
    updateContext.onIter = std::move(f);
}

void Engine::set_on_bestmove(std::function<void(std::string_view, std::string_view)>&& f) {
    updateContext.onBestmove = std::move(f);
}

void Engine::set_on_start(std::function<void()>&& f) { updateContext.onStart = std::move(f); }

void Engine::set_on_verify_network(std::function<void(std::string_view)>&& f) {
#if STOCKFISH
    onVerifyNetwork = std::move(f);
#else
    // 将棋版のverify_network()は空実装のため、通知先を保存しない。
    (void) f;
#endif
}

#if STOCKFISH
void Engine::wait_for_search_finished() { threads.main_thread()->wait_for_search_finished(); }

std::optional<PositionSetError> Engine::set_position(const std::string&              fen,
                                                     const std::vector<std::string>& moves) {
    auto err = pos.set(fen, options["UCI_Chess960"]);
    if (err.has_value())
        return err;

    for (const auto& move : moves)
    {
        auto m = UCIEngine::to_move(pos, move);

        if (m == Move::none())
            return PositionSetError("Illegal move: " + move);

        pos.do_move(m);
    }

    return std::nullopt;
}

// modifiers

bool Engine::set_numa_config_from_option(const std::string& o) {
    if (o == "auto" || o == "system")
        numaContext.set_numa_config(NumaConfig::from_system(DefaultNumaPolicy));
    else if (o == "hardware")
        // Don't respect affinity set in the system.
        // システムで設定されたアフィニティーを考慮しない。
        numaContext.set_numa_config(NumaConfig::from_system(DefaultNumaPolicy, false));
    else if (o == "none")
        numaContext.set_numa_config(NumaConfig{});
    else
    {
        auto parsed = NumaConfig::from_string(o);
        if (!parsed.has_value())
            return false;
        numaContext.set_numa_config(std::move(*parsed));
    }

    // Force reallocation of threads in case affinities need to change.
    // アフィニティーの変更に備え、スレッドを再生成する。
    resize_threads();
    threads.ensure_network_replicated();
    return true;
}
#endif

#if !STOCKFISH
void Engine::set_on_update_string(std::function<void(std::string_view)>&& f) {
    updateContext.onUpdateString = std::move(f);
}

std::function<void(std::string_view, std::string_view)> Engine::get_on_bestmove() {
    return updateContext.onBestmove;
}
#endif

void Engine::resize_threads() {

	// 📌 探索の終了を待つ
	threads.wait_for_search_finished();

	// 📌 スレッド数のリサイズ

#if STOCKFISH
    threads.set(numaContext.get_numa_config(), {options, threads, tt, sharedHists, network},
                updateContext);
#else

	// 🌈  やねうら王ではここでWorkerFactoryを渡すように変更。
	//    これにより、生成Worker(Worker派生class)をEngine派生classで選択できる。

	// Engine派生classが"Threads"オプションを用意していない。
	// Engine派生class側のresize_threads()かThreadPool::set()が直接が呼び出されるべき。
	if (!options.count("Threads"))
        return;

	auto worker_factory = [&](Search::SharedState& sharedState, const Search::ThreadIds& ids)
		{ return make_unique_large_page<Search::Worker>(sharedState, ids); };

    threads.set(numaContext.get_numa_config(),
                {options, threads, tt, sharedHists, network}, /* これはSharedState 相当 */
				updateContext,
                options["Threads"],
				worker_factory);
#endif

	// 📌 置換表の再割り当て。

#if STOCKFISH
	// Reallocate the hash with the new threadpool size
	// 新しいスレッドプールのサイズに合わせてハッシュを再割り当てする
	set_tt_size(options["Hash"]);
	//  ⇨  EngineがTTを持っているとは限らないので、やねうら王ではこの部分を分離したい。
#endif

	// 📌 NUMAの設定

	// スレッドの用いる評価関数パラメーターが正しいNUMAに属するようにする
	threads.ensure_network_replicated();
}

void Engine::set_tt_size(usize mb) {
#if STOCKFISH
	wait_for_search_finished();
    tt.resize(mb, threads);
#else
    (void) mb;
#endif
    // 🌈 やねうら王ではEngine classはTTを持たない。派生class側で処理する。
}

void Engine::set_ponderhit(bool b) {
#if STOCKFISH
	threads.main_manager()->ponder = b;
#else
    (void) b;
#endif
    // 🌈 やねうら王ではThreadPool classはmain_managerを持たない。Engine派生class側で処理する。
}

// network related
#if STOCKFISH
void Engine::verify_network() const {
    const auto file = path_from_utf8(std::string(options["EvalFile"]));
    network->verify(onVerifyNetwork, networkFile, file);

    auto statuses = network.get_status_and_errors();
    for (usize i = 0; i < statuses.size(); ++i)
    {
        const auto [status, error] = statuses[i];
        std::string message        = "Network replica " + std::to_string(i + 1) + ": ";
        if (status == SystemWideSharedConstantAllocationStatus::NoAllocation)
            message += "No allocation.";
        else if (status == SystemWideSharedConstantAllocationStatus::LocalMemory)
            message += "Local memory.";
        else if (status == SystemWideSharedConstantAllocationStatus::SharedMemory)
            message += "Shared memory.";
        else
            message += "Unknown status.";

        if (error.has_value())
            message += " " + *error;

        onVerifyNetwork(message);
    }
}

std::unique_ptr<Eval::NNUE::Network> Engine::get_default_network() {

    auto network_ = std::make_unique<NN::Network>();

    network_->load(binaryDirectory, std::filesystem::path{}, networkFile);

    return network_;
}

void Engine::load_network(const std::filesystem::path& file) {
    network.modify_and_replicate(
      [this, &file](NN::Network& network_) { network_.load(binaryDirectory, file, networkFile); });
    threads.clear();
    threads.ensure_network_replicated();
}

void Engine::save_network(const std::optional<std::filesystem::path>& file) {
    network.modify_and_replicate(
      [&file, this](NN::Network& network_) { network_.save(networkFile, file); });
}
#else
// やねうら王探索部の評価関数読み込みはYaneuraOuEngine::isready()で行う。
// 基底Engineのverify_network()とsave_network()は何もしない。
#endif


// utility functions

void Engine::trace_eval() const {
	// 🌈 やねうら王では、Engine派生classで定義する。
#if STOCKFISH

    std::unique_ptr<Position> p = std::make_unique<Position>();
    p->set(pos.fen(), options["UCI_Chess960"]);

    verify_network();
	sync_cout << "\n" << Eval::trace(*p, *network) << sync_endl;
#endif
}

#if !STOCKFISH
Value Engine::evaluate() const { return VALUE_NONE; }
#endif

const OptionsMap& Engine::get_options() const { return options; }
OptionsMap&       Engine::get_options() { return options; }

// 現在の局面のsfen形式の表現を取得する。
#if STOCKFISH
std::string Engine::fen() const { return pos.fen(); }
#else
std::string Engine::sfen() const { return pos.sfen(); }
#endif

// 将棋では盤面を180°回転し、駒の先後・手駒・手番を入れ替える。
std::optional<PositionSetError> Engine::flip() { return pos.flip(); }

// 局面を視覚化した文字列を取得する。
std::string Engine::visualize() const {
    std::stringstream ss;
    ss << pos;
    return ss.str();
}

#if STOCKFISH
int Engine::get_hashfull(int maxAge) const { return tt.hashfull(maxAge); }
#else
int Engine::get_hashfull(int) const { return 0; }
#endif

std::vector<std::pair<usize, usize>> Engine::get_bound_thread_count_by_numa_node() const {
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

std::string Engine::get_numa_config_as_string() const {
    return numaContext.get_numa_config().to_string();
}

std::string Engine::numa_config_information_as_string() const {
    auto cfgStr = get_numa_config_as_string();
    return "Available processors: " + cfgStr;
}

std::string Engine::thread_binding_information_as_string() const {
    auto              boundThreadsByNode = get_bound_thread_count_by_numa_node();
    std::stringstream ss;
    if (boundThreadsByNode.empty())
        return ss.str();

    bool isFirst = true;

    for (auto&& [current, total] : boundThreadsByNode)
    {
        if (!isFirst)
            ss << ":";
        ss << current << "/" << total;
        isFirst = false;
    }

    return ss.str();
}

std::string Engine::thread_allocation_information_as_string() const {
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

#if !STOCKFISH
// --------------------
//  やねうら王独自拡張
// --------------------

namespace {

// 初期化中のKeep Alive送信を管理する。スコープを抜けると停止・joinする。
class KeepAliveThread {
   public:
    KeepAliveThread() :
        thread([this] {
            std::unique_lock<std::mutex> lk(mutex);
            thread_started = true;
            cv.notify_all();
            while (!cv.wait_for(lk, std::chrono::seconds(5), [this] { return thread_end; }))
            {
                sync_cout << sync_endl;  // 改行を送信する。

                // 定跡の読み込み部などで"info string.."で途中経過を出力する場合、
                // sync_cout ～ sync_endlを用いて送信しないと、この改行を送るタイミングとかち合うと
                // 変なところで改行されてしまうので注意。
            }
        }) {
        std::unique_lock<std::mutex> lk(mutex);
        cv.wait(lk, [this] { return thread_started; });
    }

    ~KeepAliveThread() {
        {
            std::lock_guard<std::mutex> lk(mutex);
            thread_end = true;
        }
        cv.notify_all();
        thread.join();
    }

    KeepAliveThread(const KeepAliveThread&)            = delete;
    KeepAliveThread& operator=(const KeepAliveThread&) = delete;

   private:
    std::mutex              mutex;
    std::condition_variable cv;
    // スレッドが起動したことを通知するためのフラグ
    bool                    thread_started = false;
    // このスコープを抜ける時に立つフラグ(スレッドを停止させる用)
    bool thread_end = false;
    // 定期的な改行送信用のスレッド。参照するフラグより後に構築する。
    std::thread thread;
};

}

// 💡 USIで"isready"に対して時間のかかる処理を実行したい時に用いる。
void Engine::run_heavy_job(std::function<void()> job) {
    // --- Keep Alive的な処理 ---

    // "isready"を受け取ったあと、"readyok"を返すまで5秒ごとに改行を送るように修正する。(keep alive的な処理)
    // →　これ、よくない仕様であった。
    // cf. USIプロトコルでisready後の初期化に時間がかかる時にどうすれば良いのか？
    //     http://yaneuraou.yaneu.com/2020/01/05/usi%e3%83%97%e3%83%ad%e3%83%88%e3%82%b3%e3%83%ab%e3%81%a7isready%e5%be%8c%e3%81%ae%e5%88%9d%e6%9c%9f%e5%8c%96%e3%81%ab%e6%99%82%e9%96%93%e3%81%8c%e3%81%8b%e3%81%8b%e3%82%8b%e6%99%82%e3%81%ab%e3%81%a9/
    // cf. isready後のkeep alive用改行コードの送信について
    //		http://yaneuraou.yaneu.com/2020/03/08/isready%e5%be%8c%e3%81%aekeep-alive%e7%94%a8%e6%94%b9%e8%a1%8c%e3%82%b3%e3%83%bc%e3%83%89%e3%81%ae%e9%80%81%e4%bf%a1%e3%81%ab%e3%81%a4%e3%81%84%e3%81%a6/

    // これを送らないと、将棋所、ShogiGUIでタイムアウトになりかねない。
    // ワーカースレッドを一つ生成して、そいつが5秒おきに改行を送信するようにする。
    // このあと重い処理を行うのでスレッドの起動が遅延する可能性があるから、先にスレッドを生成して、そのスレッドが起動したことを
    // 確認してから処理を行う。

    KeepAliveThread keep_alive;

    // --- Keep Alive的な処理ここまで ---

    // 評価関数の読み込みなど時間のかかるであろう処理はこのタイミングで行なう。
    // 起動時に時間のかかる処理をしてしまうと将棋所がタイムアウト判定をして、思考エンジンとしての認識をリタイアしてしまう。
    job();
}

// ----------------------------------------------
// 📌 Engineのentry pointを登録しておく仕組み 📌
// ----------------------------------------------

using EngineEntry = std::tuple<std::function<void()>, std::string, int>;

// エンジンの共通の登録先
// 📝 static EngineFuncRegister reg_a(engine_main_a, "EngineA", 1); のように登録する。
//     引数はエントリーポイント、エンジン名、優先度の順。engine/user-engine/user-search.cppも参照。
static std::vector<EngineEntry>& engineFuncs() {
	// 💡 関数のなかのstatic変数は最初に呼び出された時に初期化されることが保証されている。
	//     なので、初期化順の問題は発生しない。
	static std::vector<EngineEntry> funcs;
	return funcs;
}

// エンジンの登録用のヘルパー
EngineFuncRegister::EngineFuncRegister(std::function<void()> f, const std::string& engine_name, int priority)
{
	engineFuncs().push_back({ f , engine_name, priority });
}

// EngineFuncRegisterで登録されたEngineのうち、priorityの一番高いエンジンを起動する。
void run_engine_entry()
{
	auto& v = engineFuncs();
	// priorityの最大
	EngineEntry* m = nullptr;
	for (auto& entry : v)
	{
		//sync_cout << "info string engine name = " << std::get<1>(entry) << ", priority = " << std::get<2>(entry) << sync_endl;
		if (!m || std::get<2>(*m) < std::get<2>(entry))
		{
			m = &entry;
		}
	}

	// priority最大のentry pointを開始する。
	if (m == nullptr) {
		sync_cout << "Error: no engine entry point." << sync_endl;
		Tools::exit();
	}
	else {
		//sync_cout << "info string startup engine = " << std::get<1>(*m) << sync_endl;
		std::get<0>(*m)(); // このエンジンを実行
	}
}
#endif // !STOCKFISH


} // namespace YaneuraOu
