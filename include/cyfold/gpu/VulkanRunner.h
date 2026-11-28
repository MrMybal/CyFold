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
};

struct GpuDecodeStats {
    GpuDecodeShader shader = GpuDecodeShader::DecodeFast;
    uint32_t blockCount = 0u;
    double gpuKernelMs = 0.0;      // Pure GPU compute kernel time via VK_QUERY_TYPE_TIMESTAMP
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
    [[nodiscard]] uint32_t validationErrorCount() const noexcept;
    [[nodiscard]] std::string deviceName() const;
    [[nodiscard]] std::vector<std::string> validationMessages() const;

    // Decompresses a .cyfold frame directly on GPU (VRAM) and reads back the exact output bytes.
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
