#ifndef GENERIC_WORKER_H_INCLUDED
#define GENERIC_WORKER_H_INCLUDED

namespace YaneuraOu::Generic {

// 汎用エンジン用の探索処理。各インスタンスは一つのスレッドに対応する。
class Worker {
   public:
    virtual ~Worker() = default;
    virtual void clear() {}
    virtual void pre_start_searching() {}
    virtual void start_searching() = 0;
};

} // namespace YaneuraOu::Generic

#endif // GENERIC_WORKER_H_INCLUDED
