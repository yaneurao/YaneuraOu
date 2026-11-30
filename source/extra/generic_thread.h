#ifndef GENERIC_THREAD_H_INCLUDED
#define GENERIC_THREAD_H_INCLUDED

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace YaneuraOu::Generic {

// 各エンジンがWorkerを所有し、その処理をスレッドごとに実行するためのプール。
// resize、run_on_thread、wait_on_threadは制御側のスレッドから呼び出す。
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
    std::size_t num_threads() const;
    void run_on_thread(std::size_t index, std::function<void()> job);
    void wait_on_thread(std::size_t index);
    void wait_for_search_finished();

    // 探索中のWorkerが自身で監視する停止フラグ。
    std::atomic_bool stop{false};

   private:
    class Thread;
    std::vector<std::unique_ptr<Thread>> threads;
};

} // namespace YaneuraOu::Generic

#endif // GENERIC_THREAD_H_INCLUDED
