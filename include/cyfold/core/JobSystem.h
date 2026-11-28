#pragma once

#include <cstdint>
#include <functional>
#include <memory>

namespace cyfold {

// Injectable job system interface so Cyngine hosts can schedule block tasks on their own workers.
class IJobSystem {
public:
    virtual ~IJobSystem() = default;

    // Executes taskFn(index) for every index in [0, count), returning only after all items complete.
    virtual void parallelFor(uint32_t count, const std::function<void(uint32_t)>& taskFn) = 0;
};

// Simple deterministic inline executor (single-threaded).
class InlineJobSystem final : public IJobSystem {
public:
    void parallelFor(uint32_t count, const std::function<void(uint32_t)>& taskFn) override {
        for (uint32_t i = 0u; i < count; ++i) {
            taskFn(i);
        }
    }
};

// Default persistent thread pool (zero external dependencies).
//  * Worker threads are created on the first parallelFor() and reused by later calls: keep one
//    instance alive (e.g. for the lifetime of a loader) instead of paying thread creation per call.
//  * An exception thrown by a task is captured and rethrown from parallelFor() on the calling thread
//    after all items have finished (remaining items still run); it never reaches std::terminate.
//  * Concurrent parallelFor() calls from different threads are serialised; a nested call made from
//    inside a task runs inline on that worker.
class DefaultJobSystem final : public IJobSystem {
public:
    explicit DefaultJobSystem(uint32_t maxThreads = 0u) noexcept;
    ~DefaultJobSystem() override;

    DefaultJobSystem(const DefaultJobSystem&) = delete;
    DefaultJobSystem& operator=(const DefaultJobSystem&) = delete;

    void parallelFor(uint32_t count, const std::function<void(uint32_t)>& taskFn) override;

    // Maximum number of threads used per parallelFor (including the calling thread).
    [[nodiscard]] uint32_t maxThreads() const noexcept { return maxThreads_; }

private:
    struct Pool;
    uint32_t maxThreads_ = 1u;
    std::unique_ptr<Pool> pool_;
};

} // namespace cyfold
