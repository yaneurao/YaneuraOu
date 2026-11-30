#ifndef GENERIC_WORKER_H_INCLUDED
#define GENERIC_WORKER_H_INCLUDED

#include "../search.h"

namespace YaneuraOu::Search {

// 汎用Workerに渡すスレッド識別情報と生成関数。
struct ThreadIds {
    usize threadIdx;
    usize numaThreadIdx;
    usize numaTotal;
    NumaReplicatedAccessToken numaAccessToken;
};

class WorkerBase;
using WorkerFactory = std::function<LargePagePtr<WorkerBase>(SharedState&, const ThreadIds&)>;

// エンジンごとの探索処理を実装するための共通Worker。
// 局面や探索条件はThreadPoolが探索開始前に設定する。
class WorkerBase {
   public:
    WorkerBase(SharedState& sharedState, const ThreadIds& ids) :
        threadIdx(ids.threadIdx),
        numaThreadIdx(ids.numaThreadIdx),
        numaTotal(ids.numaTotal),
        numaAccessToken(ids.numaAccessToken),
        options(sharedState.options),
        threads(sharedState.threads),
        tt(sharedState.tt) {}
    virtual ~WorkerBase() = default;

    virtual void clear() {}
    virtual void start_searching() {}
    virtual void pre_start_searching() {}
    virtual void ensure_network_replicated() {}

    bool is_mainthread() const { return threadIdx == 0; }

   protected:
    LimitsType limits;
    RelaxedAtomic<u64> nodes;

   public:
    Position rootPos;
    RootMoves rootMoves;

   protected:
    usize threadIdx, numaThreadIdx, numaTotal;
    NumaReplicatedAccessToken numaAccessToken;
    const OptionsMap& options;
    ThreadPool& threads;
    TranspositionTable& tt;

    friend class YaneuraOu::ThreadPool;
};

} // namespace YaneuraOu::Search

#endif // GENERIC_WORKER_H_INCLUDED
