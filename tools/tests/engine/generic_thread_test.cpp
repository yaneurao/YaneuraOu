#include "extra/generic_thread.h"
#include "extra/generic_worker.h"
#include "extra/tools.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <iostream>
#include <thread>
#include <vector>
namespace YaneuraOu { std::ostream& operator<<(std::ostream& s, SyncCout) { return s; } }

struct CountingPool {
    int jobs = 0;
    std::size_t num_threads() const { return 2; }
    void run_on_thread(std::size_t, std::function<void()> job) { ++jobs; job(); }
    void wait_on_thread(std::size_t) {}
};

struct TestWorker final : YaneuraOu::Generic::Worker {
    YaneuraOu::Generic::ThreadPool& pool;
    std::size_t index;
    std::atomic<int>& clears;
    std::atomic<int>& prepared;
    std::atomic<int>& searches;
    std::atomic<int>& destroyed;
    std::atomic<bool>& premature;
    std::atomic<std::uint64_t> nodes{0};
    TestWorker(YaneuraOu::Generic::ThreadPool& p, std::size_t i, std::atomic<int>& c,
               std::atomic<int>& r, std::atomic<int>& s, std::atomic<int>& d, std::atomic<bool>& e) :
        pool(p), index(i), clears(c), prepared(r), searches(s), destroyed(d), premature(e) {}
    ~TestWorker() override { ++destroyed; }
    void clear() override { ++clears; }
    void pre_start_searching() override { ++prepared; }
    std::uint64_t nodes_searched() const override { return nodes.load(); }
    void start_searching() override {
        if (prepared.load() != int(pool.num_threads())) premature = true;
        ++searches;
        ++nodes;
        if (index == 0) {
            pool.start_searching();
            pool.wait_for_helpers();
        }
    }
};

struct ShutdownWorker final : YaneuraOu::Generic::Worker {
    YaneuraOu::Generic::ThreadPool& pool;
    std::atomic<bool>& started;
    bool& stateAlive;
    bool& destroyedWhileAlive;
    ShutdownWorker(YaneuraOu::Generic::ThreadPool& p, std::atomic<bool>& s, bool& a, bool& d) :
        pool(p), started(s), stateAlive(a), destroyedWhileAlive(d) {}
    ~ShutdownWorker() override { destroyedWhileAlive = stateAlive && pool.stop; }
    void start_searching() override {
        started = true;
        while (!pool.stop) std::this_thread::yield();
    }
};

int main() {
    using YaneuraOu::Generic::ThreadPool;
    CountingPool countingPool;
    YaneuraOu::Tools::memclear(countingPool, nullptr, nullptr, 0);
    if (countingPool.jobs != 0) return 11;
    ThreadPool pool, other;
    std::atomic<int> initialized{0}, running{0}, finished{0}, otherRuns{0};
    std::thread::id control = std::this_thread::get_id();
    std::atomic<bool> wrongThread{false};
    pool.resize(3, [&](std::size_t) { if (std::this_thread::get_id() == control) wrongThread = true; ++initialized; });
    if (initialized != 3 || wrongThread || pool.num_threads() != 3) return 1;
    other.resize(1);
    for (std::size_t i = 0; i < 3; ++i)
        pool.run_on_thread(i, [&] { ++running; while (!pool.stop) std::this_thread::yield(); ++finished; });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (running != 3 && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
    if (running != 3) { pool.stop = true; return 2; }
    if (pool.is_idle()) { pool.stop = true; return 8; }
    other.run_on_thread(0, [&] { ++otherRuns; });
    pool.resize(2);
    other.wait_for_search_finished();
    if (finished != 3 || otherRuns != 1 || pool.stop || pool.num_threads() != 2) return 3;
    const auto idleDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool idle = pool.is_idle();
    while (!idle && std::chrono::steady_clock::now() < idleDeadline) {
        std::this_thread::yield();
        idle = pool.is_idle();
    }
    if (!idle) return 9;
    YaneuraOu::Tools::memclear(pool, nullptr, nullptr, 0);
    std::vector<unsigned char> bytes(1031, 0xA5);
    YaneuraOu::Tools::memclear(pool, nullptr, bytes.data() + 1, bytes.size() - 2);
    if (bytes.front() != 0xA5 || bytes.back() != 0xA5 ||
        !std::all_of(bytes.begin() + 1, bytes.end() - 1, [](unsigned char v) { return v == 0; })) return 4;
    std::atomic<int> clears{0}, prepared{0}, searches{0}, destroyed{0};
    std::atomic<bool> premature{false};
    pool.set_workers([&](std::size_t i) {
        return std::make_unique<TestWorker>(pool, i, clears, prepared, searches, destroyed, premature);
    });
    if (clears != 2) return 5;
    for (int round = 0; round < 2; ++round) {
        prepared = 0;
        pool.start_thinking();
        pool.wait_for_search_finished();
        if (prepared != 2 || searches != (round + 1) * 2 || premature
            || pool.nodes_searched() != std::uint64_t((round + 1) * 2)) return 6;
    }
    pool.shutdown();
    if (pool.num_threads() != 0 || destroyed != 2 || !pool.is_idle() || !pool.stop) return 7;
    pool.shutdown();
    if (destroyed != 2 || !pool.stop) return 12;
    pool.resize(0);
    if (pool.stop || pool.num_threads() != 0) return 13;
    std::atomic<bool> workerStarted{false};
    bool stateAlive = true, destroyedWhileAlive = false;
    pool.resize(1);
    pool.set_workers([&](std::size_t) {
        return std::make_unique<ShutdownWorker>(pool, workerStarted, stateAlive, destroyedWhileAlive);
    });
    pool.start_thinking();
    const auto workerDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!workerStarted && std::chrono::steady_clock::now() < workerDeadline)
        std::this_thread::yield();
    if (!workerStarted) { pool.shutdown(); return 17; }
    pool.shutdown();
    stateAlive = false;
    if (!destroyedWhileAlive || !pool.stop || pool.num_threads() != 0) return 18;
    YaneuraOu::Tools::memclear(pool, nullptr, nullptr, 0);
    std::fill(bytes.begin(), bytes.end(), 0xA5);
    YaneuraOu::Tools::memclear(pool, nullptr, bytes.data() + 1, bytes.size() - 2);
    if (bytes.front() != 0xA5 || bytes.back() != 0xA5 ||
        !std::all_of(bytes.begin() + 1, bytes.end() - 1, [](unsigned char v) { return v == 0; })) return 10;
    std::atomic<bool> shutdownStarted{false}, shutdownFinished{false};
    other.run_on_thread(0, [&] {
        shutdownStarted = true;
        while (!other.stop) std::this_thread::yield();
        shutdownFinished = true;
    });
    const auto shutdownDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!shutdownStarted && std::chrono::steady_clock::now() < shutdownDeadline)
        std::this_thread::yield();
    if (!shutdownStarted) { other.stop = true; return 14; }
    other.shutdown();
    if (!shutdownFinished || !other.stop || other.num_threads() != 0) return 15;
    other.resize(1);
    if (other.stop || other.num_threads() != 1) return 16;
    std::cout << "generic thread pool passed\n";
}
