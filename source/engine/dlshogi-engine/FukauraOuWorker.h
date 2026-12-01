#ifndef FUKAURAOU_WORKER_H_INCLUDED
#define FUKAURAOU_WORKER_H_INCLUDED

#include "../../config.h"

#if defined(YANEURAOU_ENGINE_DEEP)

#include <cstddef>

#include "../../extra/generic_worker.h"
#include "../../position.h"
#include "../../search.h"

namespace dlshogi {

class DlshogiSearcher;
class FukauraOuEngine;

// ふかうら王の各探索スレッドが所有するWorker。
class FukauraOuWorker : public YaneuraOu::Generic::Worker {
   public:
    FukauraOuWorker(std::size_t threadIdx, DlshogiSearcher& searcher, FukauraOuEngine& engine);
    bool is_mainthread() const { return threadIdx == 0; }
    YaneuraOu::Position rootPos;
    YaneuraOu::Search::LimitsType limits;
    std::size_t threadIdx;

    void pre_start_searching() override;
    void start_searching() override;
    void parallel_search();
    ~FukauraOuWorker() override;

    DlshogiSearcher& searcher;
    FukauraOuEngine& engine;
};

} // namespace dlshogi

#endif // defined(YANEURAOU_ENGINE_DEEP)
#endif // FUKAURAOU_WORKER_H_INCLUDED
