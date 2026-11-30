#include "generic_thread.h"

#include <cassert>
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <utility>

#include "../thread_native.h"

namespace YaneuraOu::Generic {

class ThreadPool::Thread {
   public:
    Thread() : thread(create_native_thread(NativeThreadOptions{}.setLargeStack(true),
                                          &Thread::idle_loop, this)) {
        if (!thread.joinable()) {
            std::cerr << "Failed to create generic engine thread\n";
            std::exit(EXIT_FAILURE);
        }
    }

    ~Thread() {
        wait();
        {
            std::lock_guard<std::mutex> lock(mutex);
            exiting = true;
            running = true;
        }
        cv.notify_one();
        thread.join();
    }

    void run(std::function<void()> next) {
        {
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock, [this] { return !running; });
            job = std::move(next);
            running = true;
        }
        cv.notify_one();
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [this] { return !running; });
    }

   private:
    void idle_loop() {
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex);
            running = false;
            cv.notify_all();
            cv.wait(lock, [this] { return running; });
            if (exiting)
                return;
            auto current = std::move(job);
            lock.unlock();
            if (current)
                current();
        }
    }

    std::mutex mutex;
    std::condition_variable cv;
    std::function<void()> job;
    bool running = true;
    bool exiting = false;
    NativeThread thread;
};

ThreadPool::ThreadPool() = default;

ThreadPool::~ThreadPool() {
    stop = true;
    threads.clear();
}

void ThreadPool::resize(std::size_t count, const std::function<void(std::size_t)>& initialize) {
    stop = true;
    threads.clear();
    stop = false;
    threads.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
        threads.emplace_back(std::make_unique<Thread>());
    if (initialize) {
        for (std::size_t i = 0; i < count; ++i)
            run_on_thread(i, [&, i] { initialize(i); });
        wait_for_search_finished();
    }
}

std::size_t ThreadPool::num_threads() const { return threads.size(); }

void ThreadPool::run_on_thread(std::size_t index, std::function<void()> job) {
    assert(index < threads.size());
    threads[index]->run(std::move(job));
}

void ThreadPool::wait_on_thread(std::size_t index) {
    assert(index < threads.size());
    threads[index]->wait();
}

void ThreadPool::wait_for_search_finished() {
    for (auto& thread : threads)
        thread->wait();
}

} // namespace YaneuraOu::Generic
