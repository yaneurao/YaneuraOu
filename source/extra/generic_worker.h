#ifndef GENERIC_WORKER_H_INCLUDED
#define GENERIC_WORKER_H_INCLUDED

#include <cstdint>

namespace YaneuraOu::Generic {

// 汎用エンジン用の探索処理。各インスタンスは一つのスレッドに対応する。
class Worker {
   public:
    virtual ~Worker() = default;
    virtual void clear() {}
    virtual void pre_start_searching() {}
    virtual void start_searching() = 0;
    // 探索中にも呼ぶエンジンでは、並行読み取り可能な値を返す。
    virtual std::uint64_t nodes_searched() const { return 0; }
};

} // namespace YaneuraOu::Generic

#endif // GENERIC_WORKER_H_INCLUDED
