#ifndef GENERIC_THREAD_H_INCLUDED
#define GENERIC_THREAD_H_INCLUDED

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace YaneuraOu::Generic {

class Worker;

// 各エンジンのWorkerを所有し、その処理をスレッドごとに実行するためのプール。
// resize、shutdown、run_on_thread、wait_on_threadは制御側のスレッドから呼び出す。
// 現在の待機処理はWasmのブラウザメインスレッドには対応していない。
class ThreadPool {
   public:
    ThreadPool();
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // 既存のジョブに停止を通知し、終了を待ってスレッドを作り直す。
    // initializeは各スレッド上で呼ばれ、resizeは全初期化の完了後に戻る。
    void resize(std::size_t count, const std::function<void(std::size_t)>& initialize = {});

    // 停止を通知し、ジョブを待ってWorkerとスレッドを破棄する。再呼び出し可能。
    // Workerは制御側のスレッドで破棄する。stopはtrueのまま残る。
    // 再利用するにはresize()とset_workers()を呼び出す。
    void shutdown();
    std::size_t num_threads() const;
    std::uint64_t nodes_searched() const;
    void run_on_thread(std::size_t index, std::function<void()> job);
    void wait_on_thread(std::size_t index);
    void wait_for_search_finished();

    // 待機せずに各スレッドの状態を確認する。制御側から呼び出す。
    // 状態を確認できなかった場合もfalseを返すので、後で再確認する。
    // 各スレッドを順に確認するため、同時にジョブが投入される場合の同期には使えない。
    bool is_idle() const;

    // 対応する各スレッド上でWorkerを生成し、各Workerのclear()を実行する。
    // 探索は事前に停止しておく。全Workerの生成と初期化を待ってから戻る。
    // 既存Workerの破棄は制御側のスレッドで行う。
    void set_workers(const std::function<std::unique_ptr<Worker>(std::size_t)>& factory);
    void clear_workers();
    Worker& worker(std::size_t index);

    // スレッドとWorkerが１個以上必要。全Workerを準備してから、
    // メインWorkerの探索を非同期に開始する。
    // メインWorkerはstart_searching()で補助Workerを開始し、
    // wait_for_helpers()で自分以外の探索完了を待てる。
    void start_thinking(bool prepare_helpers = true);
    void start_searching();
    void wait_for_helpers();

    // 探索中のWorkerが自身で監視する停止フラグ。
    std::atomic_bool stop{false};

   private:
    class Thread;
    std::vector<std::unique_ptr<Thread>> threads;
    std::vector<std::unique_ptr<Worker>> workers;
};

} // namespace YaneuraOu::Generic

#endif // GENERIC_THREAD_H_INCLUDED
