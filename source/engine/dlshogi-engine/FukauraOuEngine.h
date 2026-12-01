#ifndef FUKAURAOU_ENGINE_H_INCLUDED
#define FUKAURAOU_ENGINE_H_INCLUDED
#include "../../config.h"

#if defined(YANEURAOU_ENGINE_DEEP)

#include <vector>

#include "../../engine.h"
#include "../../book/book.h"
#include "../../usioption.h"
#include "../../numa.h"
#include "../../extra/generic_numa.h"
#include "../../extra/generic_worker.h"

#include "dlshogi_types.h"
#include "dlshogi_searcher.h"
#include "SearchOptions.h"

using Worker = YaneuraOu::Generic::Worker;

namespace dlshogi {

/*
	この探索部は、dlshogiのソースコードを参考にさせていただいています。🙇
	DeepLearningShogi GitHub : https://github.com/TadaoYamaoka/DeepLearningShogi
*/

class FukauraOuEngine;

class FukauraOuWorker : public Worker {
   public:

    FukauraOuWorker(std::size_t threadIdx, DlshogiSearcher& searcher, FukauraOuEngine& engine);
    bool is_mainthread() const { return threadIdx == 0; }
    Position rootPos;
    Search::LimitsType limits;
    std::size_t threadIdx;


	// "go"コマンドの初期化時に呼び出される。
	virtual void pre_start_searching() override;

	// "go"コマンドで呼び出される。
    virtual void start_searching() override;

	// 並列探索
	void parallel_search();

	virtual ~FukauraOuWorker();

	// dlshogiの探索部本体
    DlshogiSearcher& searcher;

	// ふかうら王のEngine本体
	FukauraOuEngine& engine;
};

class FukauraOuEngine: public YaneuraOu::Engine {
   public:
    FukauraOuEngine();
    ~FukauraOuEngine() override;

    void go(Search::LimitsType& limits) override;
    void stop() override;
    void wait_for_search_finished() override;
    YaneuraOu::Generic::ThreadPool* get_generic_threads() override { return &threads; }
    const YaneuraOu::Generic::ThreadPool* get_generic_threads() const override { return &threads; }
    std::vector<std::pair<usize, usize>> get_bound_thread_count_by_numa_node() const override;
    std::string thread_allocation_information_as_string() const override;
    YaneuraOu::Generic::ThreadPool threads;
    std::vector<NumaIndex> boundNodes;

    // エンジンoptionを生やす。
    virtual void add_options() override;

    // "isready"コマンド応答。
    virtual void isready() override;

    // UCTスレッドはGPU設定に基づいてisready()中に生成する。
    void resize_threads() override {}

	// 🌈 "ponderhit"に対する処理。
    virtual void set_ponderhit(bool b) override;

	// エンジン名の変更。
    virtual std::string get_engine_name() const override;

    // エンジン作者名の変更。
    virtual std::string get_engine_author() const override;

	// dlshogiの探索部本体
    DlshogiSearcher searcher;

   protected:
    // NNの設定を生やす。add_options()時に呼び出される。
    void add_nn_options();

	// "isready"タイミングで行うGPUの初期化。
	void init_gpu();

	// "Max_GPU","Disabled_GPU"と"UCT_Threads"の設定値から、各GPUのスレッド数の設定を返す。
    std::vector<int> get_thread_settings();

};  // class FukauraOuEngine

} // namespace dlshogi

#endif // defined(YANEURAOU_ENGINE_DEEP)

#endif // ndef FUKAURAOU_ENGINE_H_INCLUDED
