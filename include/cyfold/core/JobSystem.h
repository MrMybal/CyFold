#pragma once

#include <cstdint>
#include <functional>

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

// Default thread-pool executor using std::thread (zero external dependencies).
class DefaultJobSystem final : public IJobSystem {
public:
    explicit DefaultJobSystem(uint32_t maxThreads = 0u) noexcept;
    void parallelFor(uint32_t count, const std::function<void(uint32_t)>& taskFn) override;

private:
    uint32_t maxThreads_ = 1u;
};

} // namespace cyfold
