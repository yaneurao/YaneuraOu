#include "extra/generic_thread.h"
#include "extra/tools.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>
#include <vector>
namespace YaneuraOu { std::ostream& operator<<(std::ostream& s, SyncCout) { return s; } }
int main() {
    using YaneuraOu::Generic::ThreadPool;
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
    other.run_on_thread(0, [&] { ++otherRuns; });
    pool.resize(2);
    other.wait_for_search_finished();
    if (finished != 3 || otherRuns != 1 || pool.stop || pool.num_threads() != 2) return 3;
    std::vector<unsigned char> bytes(1031, 0xA5);
    YaneuraOu::Tools::memclear(pool, nullptr, bytes.data() + 1, bytes.size() - 2);
    if (bytes.front() != 0xA5 || bytes.back() != 0xA5 ||
        !std::all_of(bytes.begin() + 1, bytes.end() - 1, [](unsigned char v) { return v == 0; })) return 4;
    pool.resize(0);
    if (pool.num_threads() != 0) return 5;
    std::cout << "generic thread pool passed\n";
}
