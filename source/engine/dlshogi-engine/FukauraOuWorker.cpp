#include "../../config.h"

#if defined(YANEURAOU_ENGINE_DEEP)

#include "FukauraOuWorker.h"

#include "dlshogi_searcher.h"
#include "../../extra/generic_thread.h"
#include "../../extra/tools.h"

using namespace YaneuraOu;

namespace dlshogi {

// 🌈 やねうら王フレームワークと、dlshogiの橋渡しを行うコード 🌈

FukauraOuWorker::FukauraOuWorker(std::size_t threadIdx,
                                DlshogiSearcher& searcher,
                                Generic::ThreadPool& threads,
                                Search::UpdateContext& updates,
                                std::string& gameRootSfen,
                                std::vector<Move>& movesFromGameRoot) :
    threadIdx(threadIdx), searcher(searcher), threads(threads), updates(updates),
    gameRootSfen(gameRootSfen), movesFromGameRoot(movesFromGameRoot) {}

void FukauraOuWorker::pre_start_searching() {

	// 入玉ルールを反映させる必要がある。
    rootPos.set_ekr(searcher.search_options.enteringKingRule);

    if (is_mainthread())
    {
        // 🌈 Stockfishでthread.cppにあった初期化の一部はSearchManager::pre_start_searching()に移動させた。
        searcher.search_limits.ponder = limits.ponderMode;

        // goの準備中に時間管理も初期化し、後からponderhitの時刻を上書きしない。
        // Stochastic Ponderの再探索は、受信時刻を保持したlimits.startTimeを使う。
        searcher.SetLimits(rootPos, limits);
    }
}


// "go"コマンドに対して呼び出される。
void FukauraOuWorker::start_searching()
{
    if (!is_mainthread())
    {
        parallel_search();
        return;
    }

    updates.onStart();

    // 開始局面の手番をglobalに格納しておいたほうが便利。
    searcher.search_limits.root_color = rootPos.side_to_move();

    // "position"コマンドが送られずに"go"がきた。
    if (gameRootSfen.empty())
        gameRootSfen = StartSFEN;

    Move ponderMove;
    Move move = searcher.UctSearchGenmove(rootPos, gameRootSfen, movesFromGameRoot, ponderMove);

    // ponder中であれば、呼び出し元で待機しなければならない。

    // 最大depth深さに到達したときに、ここまで実行が到達するが、
    // まだThreads.stopが生じていない。しかし、ponder中や、go infiniteによる探索の場合、
    // USI(UCI)プロトコルでは、"stop"や"ponderhit"コマンドをGUIから送られてくるまでbest moveを出力してはならない。
    // それゆえ、単にここでGUIからそれらのいずれかのコマンドが送られてくるまで待つ。
    // "stop"が送られてきたらThreads.stop == trueになる。
    // "ponderhit"が送られてきたらThreads.ponder == falseになるので、それを待つ。(stopOnPonderhitは用いない)
    // "go infinite"に対してはstopが送られてくるまで待つ。
    // ちなみにStockfishのほう、ここのコードに長らく同期上のバグがあった。
    // やねうら王のほうは、かなり早くからこの構造で書いていた。最近のStockfishではこの書き方に追随した。
    while (!threads.stop && (searcher.search_limits.ponder || limits.infinite))
    {
        //	こちらの思考は終わっているわけだから、ある程度細かく待っても問題ない。
        // (思考のためには計算資源を使っていないので。)
        Tools::sleep(1);

        // Stockfishのコード、ここ、busy waitになっているが、さすがにそれは良くないと思う。
    }


    std::string bestmove = to_usi_string(move);
    std::string ponder;
    if (ponderMove)
        ponder = to_usi_string(ponderMove);

    updates.onBestmove(bestmove, ponder);
}

void FukauraOuWorker::parallel_search()
{
	// searcherが、このスレッドがどのインスタンスの
	// UCTSearcher::ParallelUctSearch()を呼び出すかを知っている。

	// このrootPosはスレッドごとに用意されているからコピー可能。
	
	searcher.parallel_search(rootPos, threadIdx);
}

std::uint64_t FukauraOuWorker::nodes_searched() const {
    // 全Workerで共有するカウンターなので、メインWorkerから一度だけ返す。
    return is_mainthread() ? searcher.search_limits.nodes_searched.load(std::memory_order_relaxed) : 0;
}

FukauraOuWorker::~FukauraOuWorker()
{
	// searcherでの探索は終了しているはずなのでここでは何もしない。
}


} // namespace dlshogi

#endif // defined(YANEURAOU_ENGINE_DEEP)
