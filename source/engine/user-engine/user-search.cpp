#include "../../config.h"
#include "../../extra/tools.h"

#if defined(USER_ENGINE)

/*

	ユーザーエンジンを製作するサンプル

	これを参考に、あなただけのユーザーエンジンを作ってみてください。

*/

#include "../../types.h"
#include "../../extra/all.h"
#include "../../extra/generic_thread.h"
#include "../../extra/generic_worker.h"

#if !defined(__EMSCRIPTEN__) && !defined(ENABLE_TEST_CMD)
namespace YaneuraOu {

// 汎用Workerを派生させ、探索ごとの局面と処理を実装する。
class UserWorker final : public Generic::Worker {
   public:
    UserWorker(Generic::ThreadPool& pool, std::size_t index) : pool(pool), index(index) {}

    void clear() override { sync_cout << "UserWorker::clear" << sync_endl; }

    void start_searching() override {
        sync_cout << "UserWorker::start_searching , position sfen = " << rootPos.sfen()
                  << ", threadIdx = " << index << sync_endl;
        if (index == 0) {
            pool.start_searching();
            Tools::sleep(1000);
            pool.wait_for_helpers();
            sync_cout << "bestmove resign" << sync_endl;
        }
    }

    Position rootPos;
    Search::LimitsType limits;

   private:
    Generic::ThreadPool& pool;
    std::size_t index;
};

// IEngine::get_threads()は旧プール型を返すため、旧テストコマンドを使う構成は
// 下の従来実装を使う。汎用プールへのテスト側の移行後にこの分岐を外す。
class UserEngine : public Engine {
   public:
    ~UserEngine() override { stop(); wait_for_search_finished(); }

    void go(Search::LimitsType& limits) override {
        wait_for_search_finished();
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

    void resize_threads() override {
        const auto count = std::size_t(options["Threads"]);
        const auto& config = numaContext.get_numa_config();
        const std::string policy = options["NumaPolicy"];
        const bool bind = policy != "none" && (policy != "auto" || config.suggests_binding_threads(count));
        boundNodes = bind ? config.distribute_threads_among_numa_nodes(count) : std::vector<NumaIndex>{};
        userThreads.resize(count, [&](std::size_t i) {
            if (!boundNodes.empty())
                (void) config.bind_current_thread_to_numa_node(boundNodes[i]);
        });
        userThreads.set_workers([&](std::size_t i) {
            return std::make_unique<UserWorker>(userThreads, i);
        });
    }

    std::vector<std::pair<usize, usize>> get_bound_thread_count_by_numa_node() const override {
        if (boundNodes.empty()) return {};
        const auto& config = numaContext.get_numa_config();
        std::vector<std::pair<usize, usize>> counts;
        for (NumaIndex i = 0; i < config.num_numa_nodes(); ++i)
            counts.emplace_back(0, config.num_cpus_in_numa_node(i));
        for (auto i : boundNodes) ++counts[i].first;
        return counts;
    }

    std::string thread_allocation_information_as_string() const override {
        auto count = userThreads.num_threads();
        auto result = "Using " + std::to_string(count) + (count > 1 ? " threads" : " thread");
        auto binding = thread_binding_information_as_string();
        return binding.empty() ? result : result + " with NUMA node thread binding: " + binding;
    }

   private:
    Generic::ThreadPool userThreads;
    std::vector<NumaIndex> boundNodes;
};

} // namespace YaneuraOu
#else
// Wasmと従来のテストコマンドは、対応するまで従来のプールを使う。
using Worker = YaneuraOu::Search::WorkerBase;

namespace YaneuraOu {

namespace Search {

	class UserWorker : public WorkerBase
	{
	public:

		UserWorker(SharedState& sharedState, const Search::ThreadIds& ids):
			// 基底classのconstructorの呼び出し
			WorkerBase(sharedState, ids){ }

		// このworker(探索用の1つのスレッド)の初期化
		// 📝 スレッドプールの生成・再作成後などに、ThreadPool::clear()から各スレッド上で呼ばれる。
		virtual void clear() override
		{
			sync_cout << "UserWorker::clear" << sync_endl;
		}

		// Workerによる探索の開始
		// 📝　メインスレッドに対して呼び出される。
		//     そのあと非メインスレッドに対してstart_searching()を呼び出すのは、threads.start_searching()を呼び出すと良い。
		virtual void start_searching() override
		{
			sync_cout << "UserWorker::start_searching , position sfen = " << rootPos.sfen() << ", threadIdx = " << threadIdx << sync_endl;

			if (is_mainthread())
			{
				threads.start_searching();  // start non-main threads

				Tools::sleep(1000);

				// bestmoveとして投了する。
				sync_cout << "bestmove resign" << sync_endl;
			}
		}

	};


} // namespace Search

class UserEngine : public Engine
{
    // "usi"コマンドに対して出力するエンジン名と作者。
    virtual std::string get_engine_name() const override { return "my engine"; }
    virtual std::string get_engine_author() const override { return "myself"; }

	// 💡 ↓のように"usi"出力を丸ごとカスタマイズもできる。
	#if 0
	virtual void usi() override {
        sync_cout << "id user-engine\n"
                  << "author a user" << sync_endl;
	}
	#endif

	// "isready"のタイミングのcallback。時間のかかる初期化処理はここで行う。
	virtual void isready() override
	{
		sync_cout << "UserEngine::isready" << sync_endl;

		// Engine classのisready()でスレッド数の反映処理などがあるので、そちらに委譲してやる。
		Engine::isready();
	}

	// エンジンに追加オプションを設定したいときは、この関数を定義する。
	virtual void add_options() override
	{
		// 基底classのadd_options()を呼び出して"Threads", "NumaPolicy"など基本的なオプションを生やす。
		Engine::add_options();

		sync_cout << "UserEngine::add_options" << sync_endl;

		// 試しに、Optionを生やしてみる。
		options.add("HogeOption", Option("hogehoge"));
	}

	// USI拡張コマンド"user"が送られてくるとこの関数が呼び出される。実験に使う。
	virtual void user(std::istringstream& is) override
	{
		sync_cout << "UserEngine::user_cmd" << sync_endl;
	}

	// スレッド数を反映させる関数
	virtual void resize_threads() override
	{
		// 💡 Engine::resize_threads()を参考に書くと良いでしょう。

		// 📌 探索の終了を待つ
		threads.wait_for_search_finished();

		// 📌 スレッド数のリサイズ

		// 💡　難しいことは考えずにコピペして使ってください。"Search::UserWorker"と書いてあるところに、
		//      あなたの作成したWorker派生classの名前を書きます。

		auto worker_factory = [&](Search::SharedState& sharedState,
								  const Search::ThreadIds& ids)
		{
            auto p = make_unique_large_page<Search::UserWorker>(
                // Worker基底classが渡して欲しいもの。
                sharedState, ids);

            return LargePagePtr<Worker>(p.release());  // Worker* に upcast
        };

        threads.set(numaContext.get_numa_config(), {options, threads, tt, sharedHists, network},
					updateContext, options["Threads"], worker_factory);

		// 📌 NUMAの設定

		// スレッドの用いる評価関数パラメーターが正しいNUMAに属するようにする
		threads.ensure_network_replicated();
	}
};

} // namespace YaneuraOu

#endif // !defined(__EMSCRIPTEN__) && !defined(ENABLE_TEST_CMD)

namespace YaneuraOu {

std::unique_ptr<IEngine> make_engine() {
    return std::make_unique<UserEngine>();
}

} // namespace YaneuraOu

#endif // USER_ENGINE
