#ifndef THREAD_NATIVE_H_INCLUDED
#define THREAD_NATIVE_H_INCLUDED

// ----------------------------
//     thread wrapper
//     スレッド生成のラッパー
// ----------------------------

#ifdef _MSC_VER
    #include <thread>
#else
    #include <pthread.h>
    #include <cstdlib>
    #include <cstring>
    #include <functional>
    #include <iostream>
    #include <tuple>
    #include <utility>

    #include "misc.h"
#endif

namespace YaneuraOu {

struct NativeThreadOptions {
    bool largeStack{};

    NativeThreadOptions& setLargeStack(bool value) {
        largeStack = value;
        return *this;
    }
};

#ifdef _MSC_VER

// MSVC-compatible toolchains use std::thread because they do not provide
// pthreads by default. On all other platforms, pthreads is required and used.
// MSVC互換のツールチェーンは標準ではpthreadsを提供しないため、std::threadを使う。
// それ以外のプラットフォームではpthreadsを必須として使用する。

using NativeThread = std::thread;

template<class Function, class... Args>
NativeThread create_native_thread(NativeThreadOptions options, Function&& fun, Args&&... args) {
    // TODO: implement fallible thread creation for MSVC
    // TODO: MSVCでもスレッド生成の失敗を呼び出し側で検出できるようにする。
    (void) options;
    return NativeThread(std::forward<Function>(fun), std::forward<Args>(args)...);
}

#else

struct ThreadCallableBase {  // type erase F
    // 関数オブジェクトFの型を消去し、共通のインターフェースで呼び出せるようにする。
    virtual ~ThreadCallableBase() = default;
    virtual void run()            = 0;
};

template<typename F, typename... Args>
struct ThreadCallable final: ThreadCallableBase {
    F                   func_;
    std::tuple<Args...> args_;
    ThreadCallable(F&& f, Args&&... args) :
        func_(std::forward<F>(f)),
        args_(std::make_tuple(std::forward<Args>(args)...)) {}
    void run() override { std::apply(func_, args_); }
};

// On OSX threads other than the main thread are created with a reduced stack
// size of 512KB by default, this is too low for deep searches, which require
// somewhat more than 1MB stack, so adjust it to TH_STACK_SIZE.
// The implementation calls pthread_create() with the stack size parameter
// set by TH_STACK_SIZE on platforms that support it.
// OSXではメインスレッド以外のスタックサイズが標準で512KBと小さく、
// 1MBを超えるスタックを必要とする深い探索には足りないため、TH_STACK_SIZEに変更する。
// 対応するプラットフォームでは、スタックサイズを明示して
// pthread_create()を呼び出す。

// largeStack指定時にTH_STACK_SIZEのスタックサイズを設定するスレッド生成ラッパー。
// 指定しない場合はプラットフォームの既定値を使う。

class NativeThread {
    pthread_t thread;
    bool      running_ = false;

    // largeStack指定時に設定するスタックサイズ。
#if defined(YANEURAOU_MATE_ENGINE) && defined(__linux__) && !defined(__EMSCRIPTEN__)
    // GPSdfpn は1500手を超える手順でも再帰する。Clang 19 の PGO + LTO では
    // ミクロコスモスで 8 MiB を使い切る。pthread の明示指定は ulimit -s より優先される。
    static constexpr usize TH_STACK_SIZE = (sizeof(void*) == 8 ? 64 : 32) * 1024 * 1024;
#elif defined(YANEURAOU_MATE_ENGINE) && defined(_WIN64)
    // MinGW の pthread は実行ファイルのスタック予約量とは別に指定する。
    static constexpr usize TH_STACK_SIZE = 64 * 1024 * 1024;
#else
    static constexpr usize TH_STACK_SIZE = 8 * 1024 * 1024;
#endif

    void start(NativeThreadOptions options, ThreadCallableBase* func) {
        pthread_attr_t attr_storage, *attr = &attr_storage;
        pthread_attr_init(attr);
        if (options.largeStack)
            pthread_attr_setstacksize(attr, TH_STACK_SIZE);

        auto start_routine = [](void* ptr) -> void* {
            auto f = reinterpret_cast<ThreadCallableBase*>(ptr);
            // Call the function
            // 関数を呼び出す。
            f->run();
            delete f;
            return nullptr;
        };

        const int rc = pthread_create(&thread, attr, start_routine, func);
        pthread_attr_destroy(attr);

        if (rc != 0)
            delete func;
        else
            running_ = true;
    }

   public:
    NativeThread()                               = default;
    NativeThread(const NativeThread&)            = delete;
    NativeThread& operator=(const NativeThread&) = delete;

    NativeThread(NativeThread&& other) noexcept {
        thread         = other.thread;
        running_       = other.running_;
        other.running_ = false;
    }

    NativeThread& operator=(NativeThread&& other) noexcept {
        if (&other != this)
        {
            assert(!running_ && "Thread was not joined");
            thread         = other.thread;
            running_       = other.running_;
            other.running_ = false;
        }
        return *this;
    }

    ~NativeThread() { assert(!running_ && "Thread was not joined"); }

    bool joinable() const { return running_; }
    void join() {
        if (running_)
        {
            pthread_join(thread, nullptr);
            running_ = false;
        }
    }

    template<class Function, class... Args>
    friend NativeThread create_native_thread(NativeThreadOptions, Function&&, Args&&...);
};

template<class Function, class... Args>
inline NativeThread
create_native_thread(NativeThreadOptions options, Function&& fun, Args&&... args) {
    NativeThread thread{};
    using Callable = ThreadCallable<std::decay_t<Function>, std::decay_t<Args>...>;
    if (auto func =
          new (std::nothrow) Callable(std::forward<Function>(fun), std::forward<Args>(args)...))
        thread.start(options, func);
    return thread;
}

#endif  // _MSC_VER

}  // namespace YaneuraOu

#endif  // #ifndef THREAD_NATIVE_H_INCLUDED
