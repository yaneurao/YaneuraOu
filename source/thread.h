#ifndef THREAD_H_INCLUDED
#define THREAD_H_INCLUDED

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "memory.h"
#include "misc.h"
#include "numa.h"
#include "search.h"
#include "thread_native.h"
#if !STOCKFISH
#if !defined(YANEURAOU_DIRECT_WORKER)
#include "extra/legacy_worker.h"
#endif // !defined(YANEURAOU_DIRECT_WORKER)
#endif // !STOCKFISH

namespace YaneuraOu {

class OptionsMap;
class Position;
#if defined(YANEURAOU_DIRECT_WORKER)
namespace Search { class Worker; class YaneuraOuEngine; }
#endif // defined(YANEURAOU_DIRECT_WORKER)
#if STOCKFISH
using Value = int;
// Stockfish参照用の宣言。将棋版ではtypes.hのValueを使う。
#endif

// --------------------
// スレッドの属するNumaを管理する
// --------------------

// Sometimes we don't want to actually bind the threads, but the recipient still
// needs to think it runs on *some* NUMA node, such that it can access structures
// that rely on NUMA node knowledge. This class encapsulates this optional process
// such that the recipient does not need to know whether the binding happened or not.

// 時にはスレッドを実際にバインドしたくない場合もありますが、
// 受け手側は、それが 何らかの NUMAノード上で実行されていると認識する必要があります。
// これは、NUMAノードに関する情報を必要とする構造体にアクセスするためです。
// このクラスは、このバインドが行われたかどうかを受け手が知る必要がないように、
// このオプションのプロセスをカプセル化します。

class OptionalThreadToNumaNodeBinder {
   public:
    OptionalThreadToNumaNodeBinder(NumaIndex n) :
        numaConfig(nullptr),
        numaId(n) {}

    OptionalThreadToNumaNodeBinder(const NumaConfig& cfg, NumaIndex n) :
        numaConfig(&cfg),
        numaId(n) {}

    /*
     📝 OptionalThreadToNumaNodeBinder binder(numaId);
         に対してbinder() とやるとこのoperatorが呼び出されて、
         NumaReplicatedAccessTokenがもらえる。

         そのあと (void) (network[numaAccessToken]); とやると、
         必要に応じてそのNUMAノード用のnetworkが初期化される。
         (やねうら王探索では、Search::Worker::ensure_network_replicated()で行う)

         LazyNumaReplicatedSystemWideのoperator[]でensure_present()が呼び出され、
         未作成ならNumaConfig::execute_on_numa_node()でノード上の共有領域を用意する。
    */
    NumaReplicatedAccessToken operator()() const {
        if (numaConfig != nullptr)
            // このスレッドを適切なNUMAで実行できるようにOSレベルでbindする。
            return numaConfig->bind_current_thread_to_numa_node(numaId);
        else
            return NumaReplicatedAccessToken(numaId);
    }

   private:
    const NumaConfig* numaConfig;
    NumaIndex         numaId;
};


// --------------------
// 探索時に用いるスレッド
// --------------------

// Abstraction of a thread. It contains a pointer to the worker and a native thread.
// After construction, the native thread is started with idle_loop()
// waiting for a signal to start searching.
// When the signal is received, the thread starts searching and when
// the search is finished, it goes back to idle_loop() waiting for a new signal.

// (探索用の)スレッドの抽象化です。これはワーカーへのポインタとネイティブスレッドを含みます。
// 構築後、ネイティブスレッドは idle_loop() で開始され、開始信号を待ちます。
// 信号を受け取るとスレッドは検索を開始し、検索が終了すると再び idle_loop() に戻り、新しい信号を待ちます。
// ⇨  探索時に用いる、それぞれのスレッド。これを探索用スレッド数だけ確保する。
//    メインスレッドも同じThreadクラスを使い、スレッド番号0として扱う。

class Thread {
public:

	// SharedState   : 探索で使うTTやOptionsMap、historyなどが入った構造体。
	// threadIdx     : ThreadPoolで何番目のthreadであるか。この値は、idx(スレッドID)となる。
	// numaThreadIdx : NUMA内で何番目のthreadであるか。
	// numaTotal     : NUMA内は何個のthreadがあるか。
#if STOCKFISH
    Thread(Search::SharedState&,
           std::unique_ptr<Search::SearchManager>,
           usize,
           usize,
           usize,
           OptionalThreadToNumaNodeBinder);
#else
#if defined(YANEURAOU_DIRECT_WORKER)
    Thread(Search::SharedState&,
           Search::YaneuraOuEngine& engine,
           usize,
           usize,
           usize,
           OptionalThreadToNumaNodeBinder);
#else
    // やねうら王では、SearchManagerの代わりにfactoryでWorker派生クラスを生成する。
    Thread(Search::SharedState&,
           Search::WorkerFactory factory,
           usize,
           usize,
           usize,
           OptionalThreadToNumaNodeBinder);
#endif // defined(YANEURAOU_DIRECT_WORKER)
#endif
	virtual ~Thread();

	// スレッド起動後、この関数が呼び出される。
	void idle_loop();

	// ------------------------------
	//      同期待ちのwait等
	// ------------------------------

	// workerに探索を開始させる。
	// 📝 "go"コマンドに対して呼び出される。
	void start_searching();

	// このクラスが保持している探索で必要なテーブル(historyなど)をクリアする。
	// ThreadPool::clear()から呼ばれ、Workerのスレッド上でclear()を実行する。
	void clear_worker();

	// jobを実行する。jobは引数fで渡す。
	void run_custom_job(std::function<void()> f);

	// 評価関数パラメーターが、このthreadが属するNUMAにも配置されているかを確かめて、
	// 配置されていなければ、評価関数パラメーターをコピーする。
    void ensure_network_replicated();

	// Thread has been slightly altered to allow running custom jobs, so
	// this name is no longer correct. However, this class (and ThreadPool)
	// require further work to make them properly generic while maintaining
	// appropriate specificity regarding search, from the point of view of an
	// outside user, so renaming of this function is left for whenever that happens.

	// スレッドはカスタムジョブを実行できるように少し変更されたため、
	// この名前（関数名）はもはや正確ではありません。
	// ただし、このクラス（および ThreadPool）は、外部の利用者から見て
	// 探索に関する適切な特異性を維持しつつ、真に汎用的にするための
	// さらなる作業が必要なため、この関数のリネームはその作業が
	// 実施される時まで保留されています。

	// 探索またはカスタムジョブが終了して、スレッドが待機状態になるのを待つ。
	// 💡 searchingフラグがfalseになるのを待つ。

	void   wait_for_search_finished();

	// Threadの自身のスレッド番号を返す。0 origin。
	// コンストラクタで渡したthread_idが返ってくる。
	usize id() const { return idx; }

	// 実行しているworker
#if STOCKFISH
    LargePagePtr<Search::Worker> worker;
#else
#if defined(YANEURAOU_DIRECT_WORKER)
    LargePagePtr<Search::Worker> worker;
#else
    LargePagePtr<Search::WorkerBase> worker;
#endif // defined(YANEURAOU_DIRECT_WORKER)
#endif

	// 実行しているjob
	std::function<void()>           jobFunc;

   private:
	// exitフラグやsearchingフラグの状態を変更するときのmutex
	std::mutex                mutex;

	// idle_loop()で待機しているときに待つ対象
	std::condition_variable   cv;

	// thread id。main threadなら0。slaveなら1から順番に値が割当てられる。
    usize idx, idxInNuma, totalNuma;

	// exit      : このフラグが立ったら終了する。
	// searching : 探索またはカスタムジョブが未完了であることを表す。起動時の同期待ちのため事前にtrueにしてある。
	bool                      exit = false, searching = true;  // Set before starting std::thread
															   // std::threadが始まる前にセットされる

	// stack領域を増やしたstd::thread
	// Workerは、このthreadに割り当てて実行する。
	NativeThread              stdThread;

	// このスレッドおよび評価関数パラメーターが、どのNUMAに属するか。
	NumaReplicatedAccessToken numaAccessToken;
};

// 思考で用いるスレッドの集合体

// ThreadPool struct handles all the threads-related stuff like init, starting,
// parking and, most importantly, launching a thread. All the access to threads
// is done through this class.

// ThreadPool構造体は、スレッドの初期化、起動、待機、
// そして最も重要なスレッドの実行など、スレッドに関するすべての処理を扱います。
// スレッドへのすべてのアクセスは、このクラスを通して行われます。

class ThreadPool {
public:
	ThreadPool() {}

	~ThreadPool() {
		// destroy any existing thread(s)
		// 存在するthreadを解体する

		if (threads.size() > 0)
		{
			main_thread()->wait_for_search_finished();

			threads.clear();
		}
	}

	ThreadPool(const ThreadPool&) = delete;
	ThreadPool(ThreadPool&&) = delete;

	ThreadPool& operator=(const ThreadPool&) = delete;
	ThreadPool& operator=(ThreadPool&&) = delete;

	// mainスレッドに思考を開始させる。
	void   start_thinking(const OptionsMap&, Position&, Search::LimitsType);

	// 指定したthreadIdのthreadで、jobとしてfを実行する。
	void   run_on_thread(usize threadId, std::function<void()> f);

	// 指定したthreadIdのthreadが、jobを実行終わるのを待つ。
	void   wait_on_thread(usize threadId);

	// このThreadPoolが保持しているthread数
	usize num_threads() const;

	// set()で生成したスレッドの初期化
    // 💡 各ThreadのWorkerに対してclear()が呼び出される。
    void clear();

	// requested_threadsの数になるように、スレッド数を変更する。
    // 💡 各ThreadのWorkerに対してclear()が1度以上呼び出されることは保証されている。
#if STOCKFISH
    void  set(const NumaConfig& numaConfig,
              Search::SharedState,
              const Search::SearchManager::UpdateContext&);
#else
#if defined(YANEURAOU_DIRECT_WORKER)
    void set(const NumaConfig& numaConfig,
             Search::SharedState,
             const Search::UpdateContext&,
             Search::YaneuraOuEngine& engine);
#else
    void set(const NumaConfig& numaConfig,
             Search::SharedState,
             const Search::UpdateContext&,
             usize                       requested_threads,
             const Search::WorkerFactory& worker_factory);
#endif // defined(YANEURAOU_DIRECT_WORKER)
#endif
    /*
	   💡 Stockfishでは、
            Search::SharedState,
            const Search::SearchManager::UpdateContext&
         を渡しているが、やねうら王ではこれらを分離する。

		 また、Stockfishでは、options["Threads"]から生成するスレッド数を決めているが、
         やねうら王では、DL系でこのエンジンオプションからスレッド数を決めたくないので
         ここに柔軟性を持たせる。
    
       📝 set()は既存のスレッドを破棄してから、要求された数のスレッドを生成する。
           各ThreadはWorker派生classを保持するため、その生成にWorkerFactoryを使う。
    
       Engineやその派生classのresize_threads()のほか、ふかうら王からも直接呼び出される。
    */

#if STOCKFISH
	Search::SearchManager* main_manager();
#else
	// 📝 やねうら王では、SearchManagerはEngine派生classが持つように変更した。
#endif

	// mainスレッドを取得する。これはthis[0]がそう。
    Thread* main_thread() const { return threads.front().get(); }

	// 今回、goコマンド以降に各Workerが数えた探索ノード数の合計。
    // 通常探索ではSearch::Worker::do_move()で加算する。
    // Position::do_move()の全呼び出しを数えるわけではない。
    // ※　dlshogiエンジンで、探索ノード数が知りたい場合は、
    // 　dlshogi::nodes_visited()を呼び出すこと。
    u64 nodes_searched() const;

#if STOCKFISH
	// 💡 tablebaseにhitした回数。将棋では使わない。
	u64               tb_hits() const;

#endif

#if STOCKFISH
    Thread* get_best_thread() const;
#else
#if defined(YANEURAOU_ENGINE)
    Thread* get_best_thread() const;
#endif // defined(YANEURAOU_ENGINE)
#endif

	// メイン以外のすべてのスレッドのstart_searching()を呼び出す。(並列探索の開始)
    // 💡 このmethodはmainスレッドで呼び出す。
    void start_searching();

	// start_searching()で開始したメイン以外のスレッドの探索終了を待つ。
    // メインスレッドの終了待ちにはThread::wait_for_search_finished()を使う。
    void wait_for_search_finished() const;


    // 各スレッドのNUMAノード。bindしない設定では空。
    std::vector<usize> get_bound_thread_to_numa_node() const;
    std::vector<usize> get_bound_thread_count_by_numa_node() const;
    // bind先のNUMAノード数。bindしない場合は1を返す。
    usize numa_nodes() const;

	// 評価関数パラメーターがいま実行しているNUMAに配置されているようにする。
    void ensure_network_replicated();

	// stop          : 探索の停止フラグ
	// increaseDepth : aspiration searchでdepthが増えていっているかのフラグ
	//                 🤔 このフラグはSearchManagerに移動

#if STOCKFISH
    std::atomic_bool stop, increaseDepth;
#else
    std::atomic_bool stop;
#endif

#if !STOCKFISH
    // Threadの所有権はThreadPoolが管理し、外部にはThreadへの参照だけを返す。
    Thread&       at(usize index) { return *threads.at(index); }
    const Thread& at(usize index) const { return *threads.at(index); }
#endif

    // 読み取り専用の走査にはcbegin()/cend()を使う。
    auto cbegin() const noexcept { return threads.cbegin(); }
    auto begin() noexcept { return threads.begin(); }
    auto end() noexcept { return threads.end(); }
    auto cend() const noexcept { return threads.cend(); }
    auto size() const noexcept { return threads.size(); }
    auto empty() const noexcept { return threads.empty(); }

   private:

    // 抱えているすべてのThread。生成・破棄はThreadPool内で行う。
    std::vector<std::unique_ptr<Thread>> threads;

	// 各threadに対応するNUMAのindex
    std::vector<NumaIndex>               boundThreadToNumaNode;

	// 各Threadが持つWorkerの指定されたメンバー変数を足し合わせて返す。
	// 💡 nodesの集計に用いる。
#if STOCKFISH
    u64 accumulate(RelaxedAtomic<u64> Search::Worker::* member) const {
#else
#if defined(YANEURAOU_DIRECT_WORKER)
    u64 accumulate(RelaxedAtomic<u64> Search::Worker::* member) const {
#else
    u64 accumulate(RelaxedAtomic<u64> Search::WorkerBase::* member) const {
#endif // defined(YANEURAOU_DIRECT_WORKER)
#endif
        u64 sum = 0;
        for (auto&& th : threads)
            sum += (th->worker.get()->*member).load(std::memory_order_relaxed);
        return sum;
    }
};

} // namespace YaneuraOu

#endif // #ifndef THREAD_H_INCLUDED
