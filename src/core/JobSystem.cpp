#include "cyfold/core/JobSystem.h"

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace cyfold {

DefaultJobSystem::DefaultJobSystem(uint32_t maxThreads) noexcept {
    const uint32_t hw = std::max(1u, std::thread::hardware_concurrency());
    if (maxThreads == 0u) {
        maxThreads_ = hw;
    } else {
        maxThreads_ = std::min(maxThreads, hw);
    }
}

void DefaultJobSystem::parallelFor(uint32_t count, const std::function<void(uint32_t)>& taskFn) {
    if (count == 0u) {
        return;
    }
    const uint32_t workers = std::min(maxThreads_, count);
    if (workers <= 1u) {
        for (uint32_t i = 0u; i < count; ++i) {
            taskFn(i);
        }
        return;
    }

    std::atomic<uint32_t> nextIndex{0u};
    std::vector<std::thread> threads;
    threads.reserve(workers - 1u);

    auto workerLoop = [&]() {
        for (;;) {
            const uint32_t idx = nextIndex.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= count) {
                break;
            }
            taskFn(idx);
        }
    };

    for (uint32_t t = 1u; t < workers; ++t) {
        threads.emplace_back(workerLoop);
    }
    workerLoop();

    for (auto& th : threads) {
        if (th.joinable()) {
            th.join();
        }
    }
}

} // namespace cyfold
