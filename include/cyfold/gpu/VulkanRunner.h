#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "cyfold/core/Limits.h"
#include "cyfold/core/Status.h"
#include "cyfold/gpu/GpuDispatchDesc.h"

namespace cyfold::gpu {

struct VulkanRunnerConfig {
    std::string shaderSpvDir; // directory containing Decode*.cs.spv
    bool enableValidation = true;
    bool requireValidation = false;
    // Defense in depth only: the shaders bound-check every access themselves.
    bool enableRobustBufferAccess = true;
    // Dispatch splitting caps (0 = device limit / built-in default). Both are clamped to the device
    // limits (maxComputeWorkGroupCount[0], maxStorageBufferRange, maxMemoryAllocationSize).
    uint32_t maxGroupsPerDispatch = 0u;
    uint64_t maxScratchBytesPerDispatch = 0u; // default: 256 MiB
    // Maximum time to wait for one frame's GPU work before reporting GpuError.
    uint64_t fenceTimeoutNs = 30'000'000'000ULL;
    // Benchmarking only: records the frame's dispatches this many times back to back (compute ->
    // compute barrier between repetitions) in one submission and reports the mean time per
    // repetition. Keeps the GPU busy long enough to leave its low-power clock states, which otherwise
    // skew the timing of short isolated submissions by 2-3x. Clamped to [1, 4096].
    uint32_t benchmarkRepeats = 1u;
    // Workgroup size of the parallel-layout shaders: 0 = automatic (256 when the device allows it and
    // the 256-thread SPIR-V is present, else 128), 128 or 256 to force one (256 fails initialisation
    // when unsupported).
    uint32_t parallelWorkgroupSize = 0u;
};

struct GpuDecodeStats {
    GpuDecodeShader shader = GpuDecodeShader::DecodeFast; // shader that decoded the most blocks
    uint32_t blockCount = 0u;
    uint32_t dispatchCount = 0u;
    double gpuKernelMs = 0.0;      // Pure GPU compute kernel time via VK_QUERY_TYPE_TIMESTAMP (all dispatches)
    double gpuThroughputGBps = 0.0;
};

// Minimal headless Vulkan 1.3 compute runner for bit-exact GPU == CPU verification & GB/s benchmarking.
class VulkanRunner {
public:
    VulkanRunner();
    ~VulkanRunner();

    VulkanRunner(const VulkanRunner&) = delete;
    VulkanRunner& operator=(const VulkanRunner&) = delete;

    [[nodiscard]] Status initialize(const VulkanRunnerConfig& config);
    void shutdown() noexcept;

    [[nodiscard]] bool isInitialized() const noexcept;
    [[nodiscard]] bool validationLayersActive() const noexcept;
    [[nodiscard]] bool robustBufferAccessEnabled() const noexcept;
    [[nodiscard]] bool deviceLost() const noexcept;
    [[nodiscard]] uint32_t validationErrorCount() const noexcept;
    [[nodiscard]] std::string deviceName() const;
    [[nodiscard]] std::vector<std::string> validationMessages() const;
    // Workgroup size used for the parallel-layout shaders (128 or 256; 0 before initialisation).
    [[nodiscard]] uint32_t parallelWorkgroupSize() const noexcept;
    // Device subgroup size (VkPhysicalDeviceVulkan11Properties::subgroupSize; 0 before initialisation).
    [[nodiscard]] uint32_t subgroupSize() const noexcept;

    // Decompresses a .cyfold frame directly on GPU (VRAM) and reads back the exact output bytes.
    // Honours DecodeLimits (including block / frame XXH64 verification, done on the host after
    // readback). On failure outDecoded is left empty.
    [[nodiscard]] Status decompressFrame(
        std::span<const uint8_t> compressedFrame,
        std::vector<uint8_t>& outDecoded,
        GpuDecodeStats* outStats = nullptr,
        const DecodeLimits& limits = {});

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace cyfold::gpu
