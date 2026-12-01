#ifndef FUKAURAOU_WORKER_H_INCLUDED
#define FUKAURAOU_WORKER_H_INCLUDED

#include "../../config.h"

#if defined(YANEURAOU_ENGINE_DEEP)

#include <cstddef>
#include <string>
#include <vector>

#include "../../extra/generic_worker.h"
#include "../../position.h"
#include "../../search.h"

namespace YaneuraOu::Generic { class ThreadPool; }

namespace dlshogi {

class DlshogiSearcher;

// ふかうら王の各探索スレッドが所有するWorker。
class FukauraOuWorker : public YaneuraOu::Generic::Worker {
   public:
    // 旧コンストラクタのEngine参照に代えて、Workerが使う共有状態を渡す。
    FukauraOuWorker(std::size_t threadIdx, DlshogiSearcher& searcher,
                    YaneuraOu::Generic::ThreadPool& threads, YaneuraOu::Search::UpdateContext& updates,
                    std::string& gameRootSfen, std::vector<YaneuraOu::Move>& movesFromGameRoot);
    bool is_mainthread() const { return threadIdx == 0; }
    YaneuraOu::Position rootPos;
    YaneuraOu::Search::LimitsType limits;
    std::size_t threadIdx;

    void pre_start_searching() override;
    void start_searching() override;
    std::uint64_t nodes_searched() const override;
    void parallel_search();
    ~FukauraOuWorker() override;

    DlshogiSearcher& searcher;
    YaneuraOu::Generic::ThreadPool& threads;
    YaneuraOu::Search::UpdateContext& updates;
    std::string& gameRootSfen;
    std::vector<YaneuraOu::Move>& movesFromGameRoot;
};

} // namespace dlshogi

#endif // defined(YANEURAOU_ENGINE_DEEP)
#endif // FUKAURAOU_WORKER_H_INCLUDED
