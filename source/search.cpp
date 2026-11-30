#include "search.h"

#include <algorithm>
#include <cstdint>
#include "evaluate.h"
#include "misc.h"
#include "types.h"

namespace YaneuraOu {

#if STOCKFISH
Search::Worker::Worker(SharedState&                   sharedState,
                       std::unique_ptr<SearchManager> sm,
                       usize                          threadId,
                       usize                          numaThreadId,
                       usize                          numaTotalThreads,
                       NumaReplicatedAccessToken      token) :
    // Unpack the SharedState struct into member variables
    // SharedState構造体の内容を各メンバー変数へ展開する。
    threadIdx(threadId),
    numaThreadIdx(numaThreadId),
    numaTotal(numaTotalThreads),
    numaAccessToken(token),
    manager(std::move(sm)),
    options(sharedState.options),
    threads(sharedState.threads),
    tt(sharedState.tt) {}
#endif // STOCKFISH

} // namespace YaneuraOu

