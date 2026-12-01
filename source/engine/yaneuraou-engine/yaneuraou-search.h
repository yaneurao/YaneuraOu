#ifndef YANEURAOU_SEARCH_H_INCLUDED
#define YANEURAOU_SEARCH_H_INCLUDED

#include "../../config.h"

#if defined (YANEURAOU_ENGINE)

#include <array>
#include <functional>
#include <memory>
#include <string_view>

#include "../../engine.h"
#include "../../nnue/network.h"
#include "../../search.h"
#include "../../thread.h"
#include "../../tt.h"
#include "../../book/book.h"
#include "../../nnue/nnue_accumulator.h"

namespace YaneuraOu {

namespace Search {

class Worker;

// 🌈 やねうら王 探索部の設定
//     エンジンオプションで設定した設定値
struct SearchOptions
{
    SearchOptions();

    // この構造体メンバーに対応するエンジンオプションを生やす
    void add_options(OptionsMap& options);

    // この手数で引き分けとなる。256なら256手目を指したあとに引き分け。
    // 📝 options["MaxMovesToDraw"]の設定値。
    int max_moves_to_draw;

    // PVの出力の抑制のために前回出力時間からの間隔を指定できる。単位は[ms]
    // 📝 options["PvInterval"]の設定値。
    // ⚠ 探索中は、こちらの値を使うのではなく、computed_pv_intervalを使う。
    TimePoint pv_interval;

    // 検討モード用のPVを出力するのか
    // 📝 options["ConsiderationMode"]の設定値。
    bool consideration_mode;

    // fail low/highの時にPVを出力するか。
    // 📝 options["OutputFailLHPV"]の設定値。
    bool output_fail_lh_pv;

    // 合法手を生成する時に全合法手を生成するのか(歩の不成など)
    // エンジンオプションのGenerateAllLegalMovesの値がこのフラグに反映される。
    // 📝 options["GenerateAllLegalMoves"]の設定値。
    bool generate_all_legal_moves;

    // 入玉ルール設定
    // 📝 options["EnteringKingRule"]の値。
    EnteringKingRule enteringKingRule;

    // 📌 ここ以降は、SearchManagerで用いるメンバ変数 📌

    // 前回のPV出力した時刻。PVが詰まるのを抑制するためのもの。
    // lastPvInfoTime       : 出力した時のnow()の値。
    // computed_pv_interval : 実際のPVの出力間隔[ms]。
    //                      📝 options["PvInterval"]とoptions["ConsiderationMode"]から決定したもの。
    //                      ⚠ "go infinite"された時や、ConsiderationMode == trueなら、0 が設定される。
    TimePoint lastPvInfoTime;
    TimePoint computed_pv_interval;
};

#if !STOCKFISH
// 残り時間チェックなどを行う探索manager。
// 💡 Stockfishの同名のclassとほぼ同じ内容。Stockfishのsearch.hにあるSearchManagerを参考にすること。
// 🤔 YaneuraOuEngineの1インスタンスに対して、SearchManagerが1インスタンスあれば良いので、
//     やねうら王では、YaneuraOuEngineのメンバーとして持たせることにする。
// SearchManager manages the search from the main thread. It is responsible for
// keeping track of the time, and storing data strictly related to the main thread.
// SearchManagerはメインスレッドの探索を管理する。
// 時間の追跡と、メインスレッド専用のデータの保持を担当する。
// やねうら王では補助Workerもsearch_optionsやincreaseDepthを参照する。
// 時間管理やPV出力など、メインスレッド専用の状態も同じインスタンスに含まれる。
class SearchManager {
   public:
    SearchManager(const UpdateContext& updateContext) :
        updates(updateContext) {}

    // 指し手をGUIに返す時刻になったかをチェックする。
    void check_time(Worker& worker);

    // 現在のPV(読み筋)をUpdateContext::onUpdateFull()で登録する。
    // tt      : このスレッドに属する置換表
    // depth   : 反復深化のiteration深さ。
    void output_pv(Search::Worker&   worker,
                   const ThreadPool&         threads,
                   const TranspositionTable& tt,
                   Depth                     depth);

    // 🌈 start_searching()より前にUI threadからWorkerを経由して呼ばれる。
    //     ponderフラグなどの初期化はここで行う。
    void pre_start_searching(Worker& worker);

    /*
		📓 持ち時間管理

		tm                 :     持ち時間制御用。
		originalTimeAdjust :     持ち時間制御のためのパラメーター。やねうら王では使用しない。
		callsCnt           :     main threadが一定のnode数を探索するごとにcheck_time()を呼び出したいので、そのためのカウンター。
	*/
    TimeManagement tm;
    int callsCnt;

    // "go ponder"実行中であるかのフラグ
    // 💡 "ponderhit"が来るとfalseになる。
    // 📓 "ponderhit"をUI threadが受信 → Engine::set_ponderhit() → YaneuraOuEngine::set_ponderhit()
    //     という流れでこのフラグが変更される。
    std::atomic_bool ponder;

    std::array<Value, 4> iterValue;

    // 💡 timeReductionは読み筋が安定しているときに時間を短縮するための係数。
    //     ここで保存しているのは、前回の反復深化のiterationの時のtimeReductionの値。
    double previousTimeReduction;

    // 前回の探索時のbestScore,bestAverageScore。
    // 📝 aspiration searchの初期値として用いる。
    Value bestPreviousScore;
    Value bestPreviousAverageScore;

    // ("go ponder"で思考を開始していて)次に"ponderhit"を受信したら
    // 探索を即座に終了させていいところまで探索が進んでいるフラグ。
    bool stopOnPonderhit;

    const UpdateContext& updates;

    // 🌈 やねうら王独自 🌈

    /*
		 📓 やねうら王では探索ごとの制御状態として、
			 increaseDepthをThreadPoolではなくSearchManagerが持っている。
	*/
    std::atomic<bool> increaseDepth;

    // やねうら王探索部で用いるオプション一覧
    SearchOptions search_options;

    // ponder用の指し手
    // 📝 やねうら王では、ponderの指し手がないとき、一つ前のiterationのときのPV上の(相手の)指し手を用いるという独自仕様。
    //     Stockfish本家もこうするべきだと思う。
    Move ponder_candidate;

    // 前回のgamePly。今回と手番が異なるかを検出するのに用いる。
    // 📝 Stochastic Ponderの場合、手番が異なることになる。
    //     この時、bestPreviousScore、bestPreviousAverageScoreを反転させる必要がある。
    int lastGamePly;
};
#endif // !STOCKFISH

/*
   やねうら王 Engine(やねうら王の通常探索部)

   📓 Stockfishから拡張して、やねうら王はエンジンを自由に差し替えられるようになっているので、
      自分のEngineを定義するには、Engine classから派生させる。

      このclassがStockfishのEngine classに相当する。
      エンジン共通で必要なものは、IEngine/Engine(これが、それぞれエンジンのinterfaceとエンジン基底class)に移動させた。
*/
class YaneuraOuEngine: public Engine {
   public:
    // 📌 StockfishのEngine classに合わせる 📌

    // 📝 やねうら王ではIEngineの型別名を継承するため、再宣言しない。
#if STOCKFISH
    using InfoShort = Search::InfoShort;
    using InfoFull  = Search::InfoFull;
    using InfoIter  = Search::InfoIteration;
#endif

    YaneuraOuEngine();
    ~YaneuraOuEngine() override { stop(); wait_for_search_finished(); }

    void go(LimitsType& limits) override;

#if !STOCKFISH
    void stop() override { threads.stop = true; }
    void wait_for_search_finished() override {
        // isready前はスレッドがまだ生成されていないことがある。
        if (!threads.empty())
            threads.main_thread()->wait_for_search_finished();
    }

    std::vector<std::pair<usize, usize>> get_bound_thread_count_by_numa_node() const override {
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

    std::string thread_allocation_information_as_string() const override {
        const auto count = threads.size();
        auto result = "Using " + std::to_string(count) + (count > 1 ? " threads" : " thread");
        const auto binding = thread_binding_information_as_string();
        return binding.empty() ? result : result + " with NUMA node thread binding: " + binding;
    }
#endif // !STOCKFISH

    // 局面・オプション・NUMA・更新通知は基底Engineが保持する。
    // 起動ディレクトリはCommandLine::gから取得する。
#if STOCKFISH
    Position     pos;

    OptionsMap options;
    ThreadPool threads;
#else
    // 評価関数、置換表とスレッドプールは通常探索エンジンが所有する。
    Eval::NetworkStorage network;
    TranspositionTable tt;
    ThreadPool* get_threads() override { return &threads; }
    const ThreadPool* get_threads() const override { return &threads; }
#endif
#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
    const Eval::NNUE::Network* get_network() const override { return &*network; }
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

	// historyの集めたやつ。
    std::map<NumaIndex, SharedHistories>  sharedHists;

    // 🌈 やねうら王独自 🌈

    // 思考エンジンの追加オプションを設定する。
    virtual void add_options() override;

    // "isready"のタイミングでの初期化処理。
    virtual void isready() override;

    // "ponderhit"に対するhandler。
    virtual void set_ponderhit(bool b) override;

    // Threadのresizeするときのevent。
    virtual void resize_threads() override;

    // 置換表のresize event。
    virtual void set_tt_size(size_t mb) override;

	// 置換表の使用率を返す。
    virtual int get_hashfull(int maxAge) const override;

    // USI拡張コマンド "qsearch_psv" の実体。
    // .psv(PsvRecord列)の各局面をqsearch PVのleaf nodeで置換して書き出す。
    virtual bool qsearch_psv(const std::string& inputPath,
                             const std::string& outputPath,
                             size_t             workerCount,
                             std::string&       message) override;

	// 現在の局面の評価値の詳細を出力する。
    virtual void trace_eval() const override;

	// 現在の局面の評価値を出力する。
    virtual Value evaluate() const override;

    // StockfishのThreadPool::clear()にあったもの。
    void clear();

    // 定跡の指し手を選択するモジュール
    Book::BookMoveSelector book;

    // 探索manager
    // 📝 やねうら王では、Engine派生classがSearchMangerを持っている。
    Search::SearchManager manager;

    // Stockfishとの互換性のために用意。
    Search::SearchManager* main_manager() { return &manager; }

   private:
    // Worker間で共有するが、別EngineのSPSA設定とは独立したreductions表。
    std::array<int, MAX_MOVES> reductions{};

    // NUMA/スレッド構成を変更した場合、同サイズのTTも再配置する。
    bool hashNeedsReallocation = false;
#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
    bool networkNeedsReload = true;
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#if !STOCKFISH
   public:
    // Workerが参照する探索状態より先にWorkerを破棄するため、最後に宣言する。
    ThreadPool threads;
#endif // !STOCKFISH
};

// やねうら王の探索Worker
// 💡 このclassのコードは、Stockfishのsearch.hにあるWorker classを参考にすること。
// Search::Worker is the class that does the actual search.
// It is instantiated once per thread, and it is responsible for keeping track
// of the search history, and storing data required for the search.
// Search::Workerは実際の探索を担当するクラスで、スレッドごとに1つ生成される。
// 探索履歴と探索に必要なデータを保持する。
// やねうら王では、この役割をWorkerが担う。
class Worker {
   private:
    LimitsType limits;
    RelaxedAtomic<u64> nodes;

   public:
    Position rootPos;
    RootMoves rootMoves;

   private:
    usize threadIdx, numaThreadIdx, numaTotal;
    NumaReplicatedAccessToken numaAccessToken;
    const OptionsMap& options;
    ThreadPool& threads;
    TranspositionTable& tt;

   public:
    bool is_mainthread() const { return threadIdx == 0; }
   public:
    // 共有状態とスレッド識別情報を受け取る。
    Worker(SharedState& sharedState, usize threadId, usize numaThreadId, usize numaTotalThreads,
           NumaReplicatedAccessToken token);

    // Reset histories, usually before a new game.
    // 通常は新しい対局の前に、履歴をリセットする。
    void clear();

    // Called when the program receives the UCI 'go' command.
    // It searches from the root position and outputs the "bestmove".
    // goコマンドを受信したときに呼び出され、ルート局面から探索してbestmoveを出力する。
    // やねうら王ではUSIのgoを扱う。補助スレッドでは探索のみを行う。
    void start_searching();

    // 評価関数のパラメーターが各NUMAにコピーされているようにする。
    void ensure_network_replicated();

    // qsearch<PV>()をTT hitなし扱いで行い、この呼び出し中に得られたPVを返す。
    // 返されたPVを進めた局面が、qsearchで到達したleaf nodeになる。
    Value qsearch_pv(Position& pos, PVMoves& pv);

    // 📌 Stockfishのsearch.hで定義されているWorkerが持っているメンバ変数 📌

	// Public because they need to be updatable by the stats
    // stats によって更新可能である必要があるため、public

    // 指し手の並べ替えに使うWorkerごとの履歴。continuation historyは下記の共有テーブルを参照する。
    ButterflyHistory mainHistory;
    LowPlyHistory    lowPlyHistory;

    CapturePieceToHistory captureHistory;

    CorrectionHistory<Continuation> continuationCorrectionHistory;

    TTMoveHistory    ttMoveHistory;
    SharedHistories& sharedHistory;
    // 添字は[inCheck][capture_stage]。実体はNUMAノード内で共有する。
    ContinuationHistory (&continuationHistory)[2][2];
    const std::array<int, MAX_MOVES>& reductions;

   private:
    // 反復深化
    // 💡 並列探索のentry point。
    //     start_searching()から呼び出される。
    bool iterative_deepening();

    // 📌 do_move～undo_move
    // 📝 do_move()は、Worker::nodesをインクリメントする。
    //     do_null_move()は、nodesはインクリメントしない。
    // 💡 givesCheckはこの指し手moveで王手になるか。
    //     givesCheckとcapture_stage()の結果を呼び出し元から渡し、再計算を避ける。

    void
    do_move(Position& pos, const Move move, const bool givesCheck, const bool capture, Stack& ss);
    void do_null_move(Position& pos, Stack* const ss);

	void undo_move(Position& pos, const Move move);
    void undo_null_move(Position& pos);

	// 探索本体
    // This is the main search function, for both PV and non-PV nodes
    // これは PV ノードおよび非 PV ノードの両方に対応するメインの探索関数
    // 💡 最初、iterative_deepening()のなかから呼び出される。
    template<NodeType nodeType>
    SYSV_ABI Value search(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, const bool cutNode);

    // 静止探索
    // Quiescence search function, which is called by the main search
    // メイン探索から呼ばれる静止探索関数
    // 💡 search()から、残りdepthが小さくなった時に呼び出される。
#if STOCKFISH
    template<NodeType nodeType>
#else
    // PSV変換用のTT読取無効化。通常探索は既定のtrueを使う。
    template<NodeType nodeType, bool ReadTT = true>
#endif
    Value qsearch(Position& pos, Stack* ss, Value alpha, Value beta);

	// LMRのreductionの値を計算する。
    // ⚠ この関数は、Stockfish 17(2024.11)で、1024倍して返すことになった。
    //   i     : improving , 評価値が2手前から上がっているかのフラグ。
    //                       上がっていないなら悪化していく局面なので深く読んでも仕方ないからreduction量を心もち増やす。
    //   d     : depth
    //   mn    : move_count
    //   dは探索深さ、mnは指し手番号。
    int reduction(bool i, Depth d, int mn) const;

	// Pointer to the search manager, only allowed to be called by the main thread
    // 検索マネージャへのポインタ。メインスレッドからのみ呼び出すことが許可されています。

#if STOCKFISH
    SearchManager* main_manager() const {
        assert(threadIdx == 0);
        assert(manager.get() != nullptr);
        return manager.get();
    }
#else
    // 💡 メインWorkerだけでなく、補助Workerも共有オプションなどを参照する。
    SearchManager* main_manager() const { return &manager; }
#endif

	// 時間経過。
	// 💡 やねうら王では、SearchManagerがTimeManagement tmを持っていて、
	//     このclassがelapsed()を持っているのでそちらを用いる。
#if STOCKFISH
    TimePoint elapsed() const;
#endif

	// 評価関数
    Value evaluate(const Position& pos);

    // MultiPVの時の現在探索中のPVのindexと、PVの末尾
    usize pvIdx, pvLast;

    // nodes           : 探索node数は共通状態側にある。
    // tbHits          : tablebaseにhitした回数。将棋では使わない。
    // bestMoveChanges : bestMoveが反復深化のなかで変化した回数
    RelaxedAtomic<u64> /* nodes, tbHits,*/ bestMoveChanges;

    // selDepth : 選択探索の深さ。
    // 💡depthとPV lineに対するUSI infoで出力するselDepth。
    int selDepth, nmpMinPly;

#if STOCKFISH
	// 探索開始局面
	// 📝 やねうら王でも、これらはWorker自身が上で保持している。
    Position  rootPos;

    RootMoves rootMoves;
#endif

    // 現在探索中、または最後に開始した反復深化の深さ。
    Depth rootDepth;
    // 詰みを探すために一部の枝刈りを緩めるモード。
    bool seekMate = false;

    // 現在のMultiPV候補について、前回の反復深化で得たPV。
    // 次の反復深化でこのPV lineを辿っている間は、IIRとquiet shallow pruningを抑制する。
    PVMoves lastIterationIdxPV;

#if STOCKFISH
	// 📓 やねうら王でも、これらはWorker自身が上で保持している。
	// threadIdx     : threadのindex(0からの連番), 0がmain thread
	// numaThreadIdx : NUMA内のthread index。
	// numaTotal     : NUMA内のtotal thread数。numaTotalThreads。
	// 📑この3つはコンストラクタで渡されたもの

	usize                     threadIdx, numaThreadIdx, numaTotal;
    NumaReplicatedAccessToken numaAccessToken;
#endif


#if STOCKFISH
	// やねうら王では、これらはWorker自身が上で保持している。

    // The main thread has a SearchManager, the others have a nullptr
    // メインスレッドはSearchManagerを持ち、他のスレッドはnullptrを持つ。
    std::unique_ptr<SearchManager> manager;

    // 📝 tablebaseは将棋では使わない。
    Tablebases::Config tbConfig;

    const OptionsMap&                                        options;
    ThreadPool&                                              threads;
    TranspositionTable&                                      tt;

#endif

	// 💡 やねうら王では、SearchManagerは、NullObject patternをやめて、単に参照で持つ。
    // 🤔 Stockfishも、main threadからしか呼び出さないのだから、これでいいと思うのだが…。
    SearchManager& manager;

	// start_searching()より前にUI threadから呼び出される。
    // 📝 より詳しい説明は、Worker::pre_start_searching()のコメントを読むこと。
    void pre_start_searching();

#if STOCKFISH
    // NNUE評価関数のパラメーターをNUMAノードごとに複製する。
    const LazyNumaReplicatedSystemWide<Eval::NNUE::Network>& network;
#else
    const Eval::NetworkStorage& network;
    using Dirties = Eval::NNUE::Dirties;
#endif

    // Used by NNUE
    // NNUEで使用する。旧評価関数では共通ヘッダーが対応する実装を選ぶ。
    // accumulatorStackは評価用の累積値、refreshTableはFinnyキャッシュを保持する。
    Eval::NNUE::AccumulatorStack  accumulatorStack;
    Eval::NNUE::AccumulatorCaches refreshTable;

#if STOCKFISH
    friend class Stockfish::ThreadPool;
#else
    // 🌈 以下、やねうら王独自追加 🌈

    // このエンジンのWorkerが共有する定跡。
    Book::BookMoveSelector& book;
#endif

	friend class SearchManager;
#if !STOCKFISH
    friend class YaneuraOu::ThreadPool;
#endif // !STOCKFISH
};

} // namespace Search

} // namespace YaneuraOu

#endif // defined(YANEURAOU_ENGINE)
#endif // YANEURAOU_SEARCH_H_INCLUDED
