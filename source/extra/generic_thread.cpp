#include "generic_thread.h"

#include <cassert>
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <utility>

#include "../thread_native.h"
#include "generic_worker.h"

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

    bool is_idle() {
        std::unique_lock<std::mutex> lock(mutex, std::try_to_lock);
        return lock.owns_lock() && !running;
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

ThreadPool::~ThreadPool() { shutdown(); }

void ThreadPool::shutdown() {
    stop = true;
    wait_for_search_finished();
    workers.clear();
    threads.clear();
}

void ThreadPool::resize(std::size_t count, const std::function<void(std::size_t)>& initialize) {
    shutdown();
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

std::uint64_t ThreadPool::nodes_searched() const {
    std::uint64_t total = 0;
    for (const auto& worker : workers)
        total += worker->nodes_searched();
    return total;
}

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

bool ThreadPool::is_idle() const {
    for (const auto& thread : threads)
        if (!thread->is_idle())
            return false;
    return true;
}

void ThreadPool::set_workers(const std::function<std::unique_ptr<Worker>(std::size_t)>& factory) {
    wait_for_search_finished();
    workers.clear();
    workers.resize(threads.size());
    for (std::size_t i = 0; i < threads.size(); ++i)
        run_on_thread(i, [&, i] { workers[i] = factory(i); });
    wait_for_search_finished();
    for (const auto& worker : workers)
        if (!worker) {
            std::cerr << "Failed to create generic engine worker\n";
            std::exit(EXIT_FAILURE);
        }
    clear_workers();
}

void ThreadPool::clear_workers() {
    assert(workers.size() == threads.size());
    for (std::size_t i = 0; i < workers.size(); ++i)
        run_on_thread(i, [this, i] { workers[i]->clear(); });
    wait_for_search_finished();
}

Worker& ThreadPool::worker(std::size_t index) {
    assert(index < workers.size());
    return *workers[index];
}

void ThreadPool::start_thinking(bool prepare_helpers) {
    assert(!threads.empty() && workers.size() == threads.size());
    wait_for_search_finished();
    stop = false;
    const auto prepared = prepare_helpers ? workers.size() : std::size_t(1);
    for (std::size_t i = 0; i < prepared; ++i)
        run_on_thread(i, [this, i] { workers[i]->pre_start_searching(); });
    wait_for_search_finished();
    run_on_thread(0, [this] { workers[0]->start_searching(); });
}

void ThreadPool::start_searching() {
    assert(workers.size() == threads.size());
    for (std::size_t i = 1; i < workers.size(); ++i)
        run_on_thread(i, [this, i] { workers[i]->start_searching(); });
}

void ThreadPool::wait_for_helpers() {
    for (std::size_t i = 1; i < threads.size(); ++i)
        threads[i]->wait();
}

} // namespace YaneuraOu::Generic
