#include "../../config.h"

#if defined(YANEURAOU_ENGINE_DEEP)

#include "FukauraOuEngine.h"
#include "FukauraOuWorker.h"

#include <algorithm>
#include <filesystem>
#include <numeric>

#include "../../position.h"
#include "../../usi.h"
#include "../../misc.h"
#include "../../extra/generic_numa.h"
#include "../../extra/tools.h"

#include "dlshogi_searcher.h"
#include "UctSearch.h"

#include "../../eval/deep/nn.h"
#include "../../eval/deep/nn_types.h"

using namespace YaneuraOu;

namespace dlshogi {


FukauraOuEngine::FukauraOuEngine() :
    searcher({threads, options, updateContext, game_root_sfen, moves_from_game_root, book, searchOptions}) {}

FukauraOuEngine::~FukauraOuEngine() {
    // searcherを破棄する前に、探索を停止し、参照するWorkerを破棄する。
    stop();
    threads.shutdown();
    wait_for_search_finished();
}

void FukauraOuEngine::go(Search::LimitsType& limits) {
    wait_for_search_finished();
    if (threads.num_threads() == 0) {
        sync_cout << "info string FukauraOu is not ready to search; check initialization errors." << sync_endl;
        threads.stop = false;
        searcher.search_limits.ponder = limits.ponderMode;
        if (updateContext.onStart)
            updateContext.onStart();
        {
            std::lock_guard<std::mutex> lock(unavailableMutex);
            unavailablePending = true;
            unavailableInfinite = limits.infinite;
        }
        // onStart中にstop/ponderhitが届いた場合も、通知を取りこぼさない。
        if (threads.stop || (!limits.infinite && !searcher.search_limits.ponder))
            finish_unavailable_search(false);
        return;
    }
    for (std::size_t i = 0; i < threads.num_threads(); ++i) {
        threads.run_on_thread(i, [&, i] {
            auto& worker = static_cast<FukauraOuWorker&>(threads.worker(i));
            // GPS leaf用には開始局面以前の履歴をできるだけ維持する。
            // 保持上限に収まらない場合は従来どおり切り詰め、leaf側で不足を検出する。
            if (!(searcher.leaf_mate_table()
                  && worker.rootPos.copy_mate_history_from(pos, Position::MAX_HIST, 0)))
                worker.rootPos.copy_from(pos);
            worker.limits = limits;
        });
    }
    threads.wait_for_search_finished();
    threads.start_thinking();
}

void FukauraOuEngine::finish_unavailable_search(bool ponderHit) {
    {
        std::lock_guard<std::mutex> lock(unavailableMutex);
        if (!unavailablePending || (ponderHit && unavailableInfinite))
            return;
        unavailablePending = false;
        unavailableDelivering = true;
    }
    if (updateContext.onBestmove)
        updateContext.onBestmove("resign", "");
    {
        std::lock_guard<std::mutex> lock(unavailableMutex);
        unavailableDelivering = false;
    }
    unavailableCv.notify_all();
}

void FukauraOuEngine::stop() {
    threads.stop = true;
    finish_unavailable_search(false);
}

void FukauraOuEngine::wait_for_search_finished() {
    threads.wait_for_search_finished();
    std::unique_lock<std::mutex> lock(unavailableMutex);
    unavailableCv.wait(lock, [this] { return !unavailablePending && !unavailableDelivering; });
}

void FukauraOuEngine::resize_search_threads(std::size_t count) {
    Generic::resize_with_numa(threads, numaContext.get_numa_config(),
                              std::string(options["NumaPolicy"]), count, boundNodes);
    threads.set_workers([this](std::size_t i) {
        return std::make_unique<FukauraOuWorker>(
          i, FukauraWorkerSharedState{searcher, threads, updateContext, game_root_sfen, moves_from_game_root});
    });
}

std::vector<std::pair<usize, usize>> FukauraOuEngine::get_bound_thread_count_by_numa_node() const {
    return Generic::bound_thread_counts(numaContext.get_numa_config(), boundNodes);
}

std::string FukauraOuEngine::thread_allocation_information_as_string() const {
    return Generic::thread_allocation_information(threads.num_threads(),
                                                  thread_binding_information_as_string());
}

// NN関係のoptionを生やす。
void FukauraOuEngine::add_nn_options()
{
    OptionsMap& options = get_options();

    // 各GPU用のDNNモデル名と、そのGPU用のUCT探索のスレッド数と、そのGPUに一度に何個の局面をまとめて評価(推論)を行わせるのか。

    options.add("EvalDir", Option("eval"));

	// 使用するGPUの最大
	options.add("Max_GPU", Option(1, 1, 1024));

	// 無効化するGPU(カンマ区切りで)
	options.add("Disabled_GPU", Option(""));

    // RTX 3090で10bなら4、15bなら2で最適。
    options.add("UCT_Threads", Option(2, 0, 256));

#if defined(COREML)
    // Core MLでは、ONNXではなく独自形式のモデルが必要。
    options.add("DNN_Model", Option(R"(model.mlmodel)"));
#else
    options.add("DNN_Model", Option(R"(model.onnx)"));
#endif

    options.add("ModelArchitecture",
                Option(Eval::dlshogi::model_architecture_names(),
                       Eval::dlshogi::DEFAULT_MODEL_ARCHITECTURE));

#if defined(TENSOR_RT)
    // 通常時の推奨128 , 検討の時は推奨256。
    options.add("DNN_Batch_Size", Option(128, 1, 1024));
#elif defined(ONNXRUNTIME)
    // CPUを使っていることがあるので、default値、ちょっと少なめにしておく。
    options.add("DNN_Batch_Size", Option(32, 1, 1024));
#elif defined(COREML)
    // M1チップで8程度でスループットが飽和する。
    options.add("DNN_Batch_Size", Option(8, 1, 1024));
#endif
}

// ふかうら王のエンジンオプションを生やす
void FukauraOuEngine::add_options() {

	// NUMA設定とUCTスレッドの配置はisreadyで一緒に反映する。
    deferResourceOptions = true;

	// 全エンジン共通optionを生やす(ただしThreadsは不要)
    Engine::add_base_options();

	// 探索部と時間管理で用いるoptionを生やす。
    searchOptions.add_options(options);
    // GPUからの結果を待つ時間を考慮し、通常探索より既定値を大きくする。
    TimeManagement::add_options(options, 400);

	// NN関係のoptionを生やす。
    add_nn_options();

    // 定跡関係のoptionを生やす
    book.add_options(options);
}

// "Max_GPU","Disabled_GPU"と"UCT_Threads"の設定値から、各GPUのスレッド数の設定を返す。
std::vector<int> FukauraOuEngine::get_thread_settings() {

    // 無効時はGPUを使わないため、デバイスの検出も行わない。
    int thread_num = int(options["UCT_Threads"]);
    if (thread_num == 0)
        return {};

    int option_max_gpu = int(options["Max_GPU"]);

    // 設定された候補を先に無効化する。全候補が無効ならGPUの検出は不要。
    std::vector<int> thread_settings(option_max_gpu, thread_num);
    const std::string disabled_gpus = options["Disabled_GPU"];
    for (auto disabled : split(disabled_gpus, ","))
    {
        int d = StringExtension::to_int(std::string(disabled), 0);
        // 番号は1 originである。範囲外や変換できない値は従来どおり無視する。
        if (1 <= d && d <= option_max_gpu)
            thread_settings[d - 1] = 0;
    }
    if (std::none_of(thread_settings.begin(), thread_settings.end(), [](int n) { return n != 0; }))
        return {};

    // GPUのデバイス数を取得する
    int device_count = Eval::dlshogi::NN::get_device_count();

	// 取得できなかった時は-1が返るので、その時はオプション設定に従う。
    if (device_count == -1)
        device_count = option_max_gpu;

    // GPUの最大数
    int max_gpu = std::min(option_max_gpu, device_count);

    // 実際に存在するGPUまでに絞る。
    thread_settings.resize(max_gpu);

    return thread_settings;
}

void FukauraOuEngine::disable_search_threads() {
    threads.shutdown();
    boundNodes.clear();
}

void FukauraOuEngine::init_gpu() {
    // 📝 GPUの数に応じてthreadの確保を行うのでthreadの確保はこのタイミングで行われる。

    auto& options = get_options();

    // 各GPUのスレッド設定。無効化されているdeviceは0。
    auto thread_settings = get_thread_settings();

    // 無効時はモデルの読み込みや検証を行わず、前回の探索スレッドを破棄する。
    const size_t totalThreadNum = std::accumulate(thread_settings.begin(), thread_settings.end(), 0);
    if (totalThreadNum == 0)
    {
        sync_cout << "info string Error! : total threads = 0 " << sync_endl;
        disable_search_threads();
        return;
    }

    // DNNのbatch sizeの設定。
    int dnn_batch_size = int(options["DNN_Batch_Size"]);

    // 評価関数モデルのPATH。
    auto eval_dir      = options["EvalDir"];
    auto abs_eval_path = CommandLine::get_binary_directory() / path_from_utf8(std::string(eval_dir));
    auto model_name    = options["DNN_Model"];
    auto model_path    = abs_eval_path / path_from_utf8(std::string(model_name));
    std::string model_architecture = options["ModelArchitecture"];

    if (!Eval::dlshogi::set_model_architecture(model_architecture))
    {
        sync_cout << "info string Error! : unknown ModelArchitecture = " << model_architecture << sync_endl;
        disable_search_threads();
        return;
    }

    const auto& input_spec = Eval::dlshogi::input_feature_spec();
    sync_cout << "info string ModelArchitecture = " << input_spec.architecture
              << ", input1 = " << input_spec.features1_channels
              << ", input2 = " << input_spec.features2_channels
              << sync_endl;

    // modelファイルが存在することは事前に確認しておく。
    std::error_code model_error;
    if (!std::filesystem::is_regular_file(model_path, model_error))
    {
        sync_cout << "info string Error! : " << model_path << " file not found" << sync_endl;
        disable_search_threads();
        return;
    }

    std::string model_fingerprint;
    if (!Eval::dlshogi::NN::fingerprint_model_file(model_path.u8string(), model_fingerprint))
    {
        sync_cout << "info string Error! : cannot read model file for fingerprint: " << model_path << sync_endl;
        disable_search_threads();
        return;
    }

    // UCT探索に加え、終了条件を監視するスレッドを1本用意する。
    resize_search_threads(totalThreadNum + 1);
    searcher.InitGPU(model_path.u8string(), model_architecture, thread_settings, dnn_batch_size, model_fingerprint);
}


// "isready"コマンド応答。
void FukauraOuEngine::isready() {

    wait_for_search_finished();
    apply_pending_numa_config();

    // -----------------------
    // 評価関数テーブルの初期化(起動時でも良い)
    // -----------------------
    Eval::dlshogi::init();

    // -----------------------
    //   定跡の読み込み
    // -----------------------

    book.read_book();

    // -----------------------
    //   GPUの初期化
    // -----------------------

	init_gpu();

    if (threads.num_threads() == 0) {
        searcher.SetPvMateSearch(0, 0);
        // USIにはreadyokを返す。設定を修正すれば次のisreadyで再初期化できる。
        Engine::isready();
        return;
    }

    // -----------------------
    //   探索部の初期化
    // -----------------------

	// 探索部の初期化
	searcher.InitializeUctSearch();

	// PV lineの詰み探索の設定
	searcher.SetPvMateSearch(int(options["PV_Mate_Search_Threads"]), int(options["PV_Mate_Search_Nodes"]));

	// 🤔 "isready"に対してnode limit = 1 , batch_size = 128 で探索したほうがいいかも。(dlshogiはそうなっている)

	// 基底classのisready()の呼び出し。
	Engine::isready();
}

// 🌈 "ponderhit"に対する処理。
void FukauraOuEngine::set_ponderhit(bool b) {

	// 📝 ponderhitしたので、やねうら王では、
    //     現在時刻をtimer classに保存しておく必要がある。
	// 💡 ponderフラグを変更する前にこちらを先に実行しないと
	//     ponderフラグを見てponderhitTimeを参照して間違った計算をしてしまう。
    searcher.search_limits.time_manager.ponderhitTime = now();

	searcher.search_limits.ponder           = b;
    if (!b)
        finish_unavailable_search(true);
}

// エンジン名の変更。
std::string FukauraOuEngine::get_engine_name() const { return "FukauraOu"; }

// エンジン作者名の変更
std::string FukauraOuEngine::get_engine_author() const { return "Tadao Yamaoka , yaneurao"; }

#if defined(YANEURAOU_DUAL_ENGINE)
// DUAL_ENGINEは現在、ONNX RuntimeのCPU版ふかうら王を組み込む。
std::string FukauraOuEngine::get_eval_name() const { return "ORT_CPU-" EVAL_DEEP; }
#endif // defined(YANEURAOU_DUAL_ENGINE)


} // namespace dlshogi

#if !defined(YANEURAOU_DUAL_ENGINE)
namespace YaneuraOu {

std::unique_ptr<IEngine> make_engine() {
    return std::make_unique<dlshogi::FukauraOuEngine>();
}

} // namespace YaneuraOu

#endif // !defined(YANEURAOU_DUAL_ENGINE)


#endif // defined(YANEURAOU_ENGINE_DEEP)
