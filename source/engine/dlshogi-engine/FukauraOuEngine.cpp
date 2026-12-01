#include "../../config.h"

#if defined(YANEURAOU_ENGINE_DEEP)

#include "FukauraOuEngine.h"
#include "FukauraOuWorker.h"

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
    searcher(threads, options, updateContext, game_root_sfen, moves_from_game_root) {}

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
        return std::make_unique<FukauraOuWorker>(i, searcher, threads, updateContext,
                                                game_root_sfen, moves_from_game_root);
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

	// 探索部で用いるoptionを生やす。
    searcher.add_options(options);

	// NN関係のoptionを生やす。
    add_nn_options();

    // 定跡関係のoptionを生やす
    searcher.book.add_options(options);
}

// "Max_GPU","Disabled_GPU"と"UCT_Threads"の設定値から、各GPUのスレッド数の設定を返す。
std::vector<int> FukauraOuEngine::get_thread_settings() {

    // 無効時はGPUを使わないため、デバイスの検出も行わない。
    int thread_num = int(options["UCT_Threads"]);
    if (thread_num == 0)
        return {};

    int option_max_gpu = int(options["Max_GPU"]);

    // GPUのデバイス数を取得する
    int device_count = Eval::dlshogi::NN::get_device_count();

	// 取得できなかった時は-1が返るので、その時はオプション設定に従う。
    if (device_count == -1)
        device_count = option_max_gpu;

    // GPUの最大数
    int max_gpu = std::min(option_max_gpu, device_count);

    // スレッド設定
    std::vector<int> thread_settings;

    // GPUの数だけスレッド数を設定
    thread_settings.assign(max_gpu, thread_num);

    for (auto&& disabled : split(std::string(options["Disabled_GPU"]), ","))
    {
        int d = StringExtension::to_int(std::string(disabled), 0);
        if (d == 0)
            // 🤔 これ、parse失敗した警告を出しておいたほうがいいか？
            continue;

        // 番号は1 originである。
        if (1 <= d && d <= max_gpu)
            // 無効化するGPU番号に対応するスレッド数を0に設定する。
            thread_settings[d - 1] = 0;
    }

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

    // UCT探索に加え、終了条件を監視するスレッドを1本用意する。
    resize_search_threads(totalThreadNum + 1);
    searcher.InitGPU(model_path.u8string(), model_architecture, thread_settings, dnn_batch_size);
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

    searcher.book.read_book();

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


#if 0

// 探索結果を返す。
//   Threads.start_thinking(pos, states , limits);
//   Threads.main()->wait_for_search_finished(); // 探索の終了を待つ。
// のようにUSIのgoコマンド相当で探索したあと、rootの各候補手とそれに対応する評価値を返す。
void GetSearchResult(std::vector < std::pair<Move, float>>& result)
{
	// root node
	Node* root_node = searcher.search_limits.current_root;

	// 子ノードの数
	ChildNumType num = root_node->child_num;

	// 返し値として返す用のコンテナ
	result.clear();
	result.reserve(num);

	for (ChildNumType i = 0; i < num; ++i)
	{
		auto& child = root_node->child[i];
		Move m = child.move;
		// move_count == 0であって欲しくはないのだが…。
		float win = child.move_count == 0 ? child.nnrate : (float)child.win / child.move_count;
		result.emplace_back(std::pair<Move, float>(m, win));
	}
}

// 訪問回数上位の訪問回数自体を格納しておく構造体
struct TopVisited
{
	// n : 訪問回数の上位n個のPVを格納する
	TopVisited(size_t n_) : n(n_)
	{
		// n個は格納するはずなので事前に確保しておく。
		tops.reserve(n);
	}

	// 現在の上位N番目(ビリ)の訪問回数
	NodeCountType nth_nodes() const {
		if (tops.size() == 0)
			return 0;
		return tops.back();
	}

	// 訪問回数としてmを追加する。
	// topsには上位N個が残る。
	void append(NodeCountType m)
	{
		// 要素数が足りていないなら末尾にダミーの要素を追加しておく。
		if (tops.size() < n)
			tops.push_back(0);
			
		// 下位から順番にmがinsertできるところを探す。その間、要素を後ろにスライドさせていく。
		for(size_t i = tops.size() - 1 ; ; --i)
		{
			auto c = (i == 0) ?  std::numeric_limits<NodeCountType>::max() : tops[i - 1];

			// topsを後ろから見ていって、mを超える要素があればその一つ手前に挿入すれば良い。
			// これは必ず見つかる。
			// なぜなら、i == 0のとき c = max となるから、これよりmが大きいことはなく、
			// そこで必ずこの↓ifが成立する。
			if (c >= m)
			{
				// 挿入するところが見つかった。
				ASSERT_LV3(i < tops.size() );
				tops[i] = m;
				break;
			}

			// 要素をひとつ後ろにスライドさせる。
			tops[i] = c;
		}
	}

	// 保持している要素の個数を返す。
	size_t size() const { return tops.size(); }

private:
	// 現在のtop N
	std::vector<NodeCountType> tops;

	// 上位n個を格納する。
	size_t n;
};

// 訪問回数上位n位の、訪問回数を取得するためのDFS(Depth First Search)
//   node : 探索開始node
//   tv   : 訪問回数上位 n
//   ply  : rootからの手数
void dfs_for_node_visited(Node* node, TopVisited& tv , int ply, bool same_color)
{
	// rootではない偶数局面で、その訪問回数が現在のn thより多いならそれを記録する。
	if (   ply != 0
		&& (ply % 2) == (same_color ? 0 : 1)
		&& node->move_count > tv.nth_nodes()
		)
		tv.append(node->move_count);

	// 子ノードの数
	ChildNumType num = node->child_num;
	for (int i = 0; i < num; ++i)
	{
		auto& child = node->child[i];
		NodeCountType move_count = child.move_count;

		// n番目を超えているのでこの訪問回数を追加する。
		if (move_count > tv.nth_nodes())
			// このnodeを再帰的に辿る必要がある。
			// 超えていないものは辿らない、すなわち枝刈りする。
			dfs_for_node_visited(node->child_nodes[i].get(), tv , ply + 1, same_color);
	}
}

// 訪問回数上位n位の、訪問回数を取得するためのDFS(Depth First Search)
//   node  : 探索開始node
//   tv    : 訪問回数上位 n
//   ply   : rootからの手数
//   sfens : 訪問回数上位 n のnodeまでのroot nodeからの手順文字列(先頭にスペースが入る)
//		→　これは返し値
//   pv    : rootから現在の局面までの手順
void dfs_for_sfen(Node* node, TopVisited& tv , int ply , bool same_color, SfenNodeList& snlist , std::vector<Move>& pv)
{
	// rootではない偶数局面で、その訪問回数が現在のn thより多いならそれを記録する。
	if (   ply != 0
		&& (ply % 2) == (same_color ? 0 : 1)
		&& node->move_count >= tv.nth_nodes()
		&& snlist.size() < tv.size()
		)
	{
		std::string pv_string;

		// PV手順をUSIの文字列化して連結する。(先頭にスペースが入る)
		for(auto m : pv)
			pv_string += " " + to_usi_string(m);
		snlist.emplace_back(SfenNode(pv_string, node->move_count));
	}

	// 子ノードの数
	ChildNumType num = node->child_num;
	for (int i = 0; i < num; ++i)
	{
		auto& child = node->child[i];

		NodeCountType move_count = child.move_count;
		Move          m          = child.move;

		// n番目以上なのでこの訪問回数を追加する。
		if (   move_count >= tv.nth_nodes()
			&& node->child_nodes          != nullptr
			&& node->child_nodes[i].get() != nullptr)
		{
			// このnodeを再帰的に辿る必要がある。
			// move_count以下のものは辿らない、すなわち枝刈りする。
			pv.push_back(m);
			dfs_for_sfen(node->child_nodes[i].get(), tv , ply + 1, same_color, snlist, pv);
			pv.pop_back();
		}
	}
}

// 訪問回数上位 n 個の局面のsfen文字列を返す。文字列の先頭にスペースが入る。
void GetTopVisitedNodes(size_t n, SfenNodeList& snlist, bool same_color)
{
	// root node
	Node* root_node = searcher.search_limits.current_root;

	// n番目の訪問回数xをまずDFSで確定させて、
	// そのあとx以上の訪問回数を持つ偶数node(rootと同じ手番を持つnode)を列挙すれば良い。

	TopVisited tv(n);
	dfs_for_node_visited(root_node, tv , 0, same_color);

	// n番目まで訪問回数が確定したので、再度dfsして局面を取り出す。

	std::vector<Move> pv;
	dfs_for_sfen        (root_node, tv , 0, same_color, snlist, pv);

	// 上位n個(同じ訪問回数のものがあると溢れてる可能性があるのでsortして上位n個を取り出す。)
	std::sort(snlist.begin(), snlist.end());

	if (snlist.size() > n)
		snlist.resize(n);
}

// 探索したノード数を返す。
// これは、ThreadPool classがnodes_searched()で返す値とは異なる。
//  →　そちらは、Position::do_move()した回数。
// こちらは、GPUでevaluate()を呼び出した回数
u64 nodes_visited()
{
	return (u64)searcher.search_limits.nodes_searched;
}

// USIの"gameover"に対して呼び出されるハンドラ。
void gameover_handler(const std::string& cmd)
{
	// dlshogiのゲームオーバーのハンドラを呼び出す。
	searcher.GameOver();
}

#endif

} // namespace dlshogi

#if !defined(YANEURAOU_DUAL_ENGINE)
namespace YaneuraOu {

std::unique_ptr<IEngine> make_engine() {
    return std::make_unique<dlshogi::FukauraOuEngine>();
}

} // namespace YaneuraOu

#endif // !defined(YANEURAOU_DUAL_ENGINE)


#endif // defined(YANEURAOU_ENGINE_DEEP)
