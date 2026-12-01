#include "../../config.h"
#include "../../extra/tools.h"

#if defined(USER_ENGINE)

#include <atomic>

/*

	ユーザーエンジンを製作するサンプル

	これを参考に、あなただけのユーザーエンジンを作ってみてください。
	エンジンと汎用スレッドプールの構成は source/engine/README.md に説明があります。

*/

#include "../../types.h"
#include "../../extra/all.h"
#include "../../extra/generic_numa.h"
#include "../../extra/generic_worker.h"

namespace YaneuraOu {

// 汎用Workerを派生させ、探索ごとの局面と処理を実装する。
class UserWorker final : public Generic::Worker {
   public:
    UserWorker(Generic::ThreadPool& pool, std::size_t index, std::atomic_bool& pondering,
               Search::UpdateContext& updates) :
        pool(pool), index(index), pondering(pondering), updates(updates) {}

    void clear() override { sync_cout << "UserWorker::clear" << sync_endl; }

    void start_searching() override {
        sync_cout << "UserWorker::start_searching , position sfen = " << rootPos.sfen()
                  << ", threadIdx = " << index << sync_endl;
        if (index == 0) {
            updates.onStart();
            pool.start_searching();
            // 探索の代わりに待機するサンプル。無限探索・ponder中は終了を待つ。
            int remaining = 100;
            while (!pool.stop && (limits.infinite || pondering || remaining-- > 0))
                Tools::sleep(10);
            pool.wait_for_helpers();
            // 結果はUSI側の通知先へ渡す。ponderの切り替え時には出力が抑制される。
            updates.onBestmove("resign", "");
        }
    }

    Position rootPos;
    Search::LimitsType limits;

   private:
    Generic::ThreadPool& pool;
    std::size_t index;
    std::atomic_bool& pondering;
    Search::UpdateContext& updates;
};

class UserEngine : public Engine {
   public:
    ~UserEngine() override { userThreads.shutdown(); }

    // Engine派生クラスでは必須。探索用の局面を準備して非同期に開始する。
    void go(Search::LimitsType& limits) override {
        wait_for_search_finished();
        pondering = limits.ponderMode;
        for (std::size_t i = 0; i < userThreads.num_threads(); ++i) {
            userThreads.run_on_thread(i, [&, i] {
                auto& worker = static_cast<UserWorker&>(userThreads.worker(i));
                worker.rootPos.copy_from(pos);
                worker.limits = limits;
            });
        }
        userThreads.wait_for_search_finished();
        userThreads.start_thinking();
    }

    void stop() override { userThreads.stop = true; }
    void set_ponderhit(bool b) override { pondering = b; }
    void wait_for_search_finished() override { userThreads.wait_for_search_finished(); }
    Generic::ThreadPool* get_generic_threads() override { return &userThreads; }
    const Generic::ThreadPool* get_generic_threads() const override { return &userThreads; }

    std::string get_engine_name() const override { return "my engine"; }
    std::string get_engine_author() const override { return "myself"; }

    void isready() override {
        sync_cout << "UserEngine::isready" << sync_endl;
        Engine::isready();
    }

    void add_options() override {
        Engine::add_options();
        sync_cout << "UserEngine::add_options" << sync_endl;
        options.add("HogeOption", Option("hogehoge"));
    }

    void user(std::istringstream&) override {
        sync_cout << "UserEngine::user_cmd" << sync_endl;
    }

    // Engine派生クラスでは必須。ここで汎用プールとWorkerを用意する。
    void resize_threads() override {
        const auto count = std::size_t(options["Threads"]);
        Generic::resize_with_numa(userThreads, numaContext.get_numa_config(),
                                  std::string(options["NumaPolicy"]), count, boundNodes);
        userThreads.set_workers([&](std::size_t i) {
            return std::make_unique<UserWorker>(userThreads, i, pondering, updateContext);
        });
    }

    std::vector<std::pair<usize, usize>> get_bound_thread_count_by_numa_node() const override {
        return Generic::bound_thread_counts(numaContext.get_numa_config(), boundNodes);
    }

    std::string thread_allocation_information_as_string() const override {
        return Generic::thread_allocation_information(userThreads.num_threads(),
                                                      thread_binding_information_as_string());
    }

   private:
    std::atomic_bool pondering{false};
    Generic::ThreadPool userThreads;
    std::vector<NumaIndex> boundNodes;
};

} // namespace YaneuraOu

namespace YaneuraOu {

std::unique_ptr<IEngine> make_engine() {
    return std::make_unique<UserEngine>();
}

} // namespace YaneuraOu

#endif // USER_ENGINE
