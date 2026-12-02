#include "cyfold/core/JobSystem.h"
#include "core/Trace.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>
#include <vector>

namespace cyfold {

namespace {
thread_local bool tInsidePoolTask = false;
} // namespace

struct DefaultJobSystem::Pool {
    std::mutex callMutex; // serialises parallelFor() calls

    std::mutex mutex;
    std::condition_variable workCv;
    std::condition_variable doneCv;
    std::vector<std::thread> workers;
    bool stop = false;
    uint64_t generation = 0u;
    uint32_t busyWorkers = 0u;

    // Current batch (valid while busyWorkers > 0 or the caller is running items).
    const std::function<void(uint32_t)>* task = nullptr;
    uint32_t count = 0u;
    std::atomic<uint32_t> next{0u};
    std::mutex errorMutex;
    std::exception_ptr firstError;

    void runItems() noexcept {
        tInsidePoolTask = true;
        for (;;) {
            const uint32_t idx = next.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= count) {
                break;
            }
            try {
                CYFOLD_TRACE_SCOPE("CyFold.Job");
                (*task)(idx);
            } catch (...) {
                std::lock_guard<std::mutex> lk(errorMutex);
                if (!firstError) {
                    firstError = std::current_exception();
                }
            }
        }
        tInsidePoolTask = false;
    }

    // `seen` starts at the generation current when the thread was created, so a worker added by a
    // later call never mistakes an already finished batch for new work.
    void workerMain(uint64_t seen) noexcept {
        CYFOLD_TRACE_THREAD_NAME("CyFold worker");
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mutex);
                workCv.wait(lk, [&] { return stop || generation != seen; });
                if (stop) {
                    return;
                }
                seen = generation;
            }
            runItems();
            {
                std::lock_guard<std::mutex> lk(mutex);
                if (--busyWorkers == 0u) {
                    doneCv.notify_one();
                }
            }
        }
    }

    void ensureWorkers(uint32_t wanted) noexcept {
        while (workers.size() < wanted) {
            try {
                workers.emplace_back([this, g = generation] { workerMain(g); });
            } catch (...) {
                break; // run with the threads we have (possibly none: caller does all the work)
            }
        }
    }

    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(mutex);
            stop = true;
        }
        workCv.notify_all();
        for (auto& t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
    }
};

DefaultJobSystem::DefaultJobSystem(uint32_t maxThreads) noexcept {
    const uint32_t hw = std::max(1u, std::thread::hardware_concurrency());
    maxThreads_ = (maxThreads == 0u) ? hw : std::min(maxThreads, hw);
    // The pool object (no threads yet) is created here rather than lazily in parallelFor(): two
    // threads making their first call concurrently must not race on pool_. On allocation failure
    // pool_ stays null and parallelFor() runs inline.
    if (maxThreads_ > 1u) {
        pool_.reset(new (std::nothrow) Pool());
    }
}

DefaultJobSystem::~DefaultJobSystem() = default;

void DefaultJobSystem::parallelFor(uint32_t count, const std::function<void(uint32_t)>& taskFn) {
    CYFOLD_TRACE_SCOPE("CyFold.ParallelFor");
    CYFOLD_TRACE_VALUE(jobCount, count);
    if (count == 0u) {
        return;
    }
    const uint32_t threads = std::min(maxThreads_, count);
    if (threads <= 1u || tInsidePoolTask || !pool_) {
        // Same contract as the pooled path: every item runs, the first exception is rethrown after.
        std::exception_ptr firstError;
        for (uint32_t i = 0u; i < count; ++i) {
            try {
                CYFOLD_TRACE_SCOPE("CyFold.Job");
                taskFn(i);
            } catch (...) {
                if (!firstError) {
                    firstError = std::current_exception();
                }
            }
        }
        if (firstError) {
            std::rethrow_exception(firstError);
        }
        return;
    }

    Pool& p = *pool_;
    std::lock_guard<std::mutex> callLock(p.callMutex);
    p.ensureWorkers(maxThreads_ - 1u);

    {
        std::lock_guard<std::mutex> lk(p.mutex);
        p.task = &taskFn;
        p.count = count;
        p.next.store(0u, std::memory_order_relaxed);
        p.firstError = nullptr;
        p.busyWorkers = static_cast<uint32_t>(p.workers.size());
        ++p.generation;
    }
    p.workCv.notify_all();

    p.runItems(); // the calling thread works too

    {
        std::unique_lock<std::mutex> lk(p.mutex);
        p.doneCv.wait(lk, [&] { return p.busyWorkers == 0u; });
        p.task = nullptr;
    }

    if (p.firstError) {
        std::exception_ptr err = p.firstError;
        p.firstError = nullptr;
        std::rethrow_exception(err);
    }
}

} // namespace cyfold
