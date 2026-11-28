#pragma once

#include <cstdint>
#include <span>
#include <string_view>

#include "cyfold/core/Limits.h"
#include "cyfold/core/Status.h"
#include "cyfold/core/Types.h"
#include "cyfold/shared/GpuFrameDesc.h"

namespace cyfold {

enum class GpuDecodeShader : uint8_t {
    DecodeFast = 0,
    DecodeRans32 = 1,
    DecodeStructured = 2,
    DecodeTexture = 3
};

[[nodiscard]] constexpr std::string_view gpuDecodeShaderName(GpuDecodeShader shader) noexcept {
    switch (shader) {
        case GpuDecodeShader::DecodeFast: return "DecodeFast";
        case GpuDecodeShader::DecodeRans32: return "DecodeRans32";
        case GpuDecodeShader::DecodeStructured: return "DecodeStructured";
        case GpuDecodeShader::DecodeTexture: return "DecodeTexture";
    }
    return "Unknown";
}

[[nodiscard]] constexpr std::string_view gpuDecodeShaderEntryPoint(GpuDecodeShader shader) noexcept {
    switch (shader) {
        case GpuDecodeShader::DecodeFast: return "csDecodeFast";
        case GpuDecodeShader::DecodeRans32: return "csDecodeRans32";
        case GpuDecodeShader::DecodeStructured: return "csDecodeStructured";
        case GpuDecodeShader::DecodeTexture: return "csDecodeTexture";
    }
    return "";
}

[[nodiscard]] constexpr std::string_view gpuDecodeShaderFile(GpuDecodeShader shader) noexcept {
    switch (shader) {
        case GpuDecodeShader::DecodeFast: return "cyfold/DecodeFast.slang";
        case GpuDecodeShader::DecodeRans32: return "cyfold/DecodeRans32.slang";
        case GpuDecodeShader::DecodeStructured: return "cyfold/DecodeStructured.slang";
        case GpuDecodeShader::DecodeTexture: return "cyfold/DecodeTexture.slang";
    }
    return "";
}

// Backend-agnostic GPU decompression dispatch plan consumable directly by Cyveyl or any Vulkan 1.3 RHI.
struct GpuDispatchPlan {
    gpu::DispatchDesc pushConstants{};
    uint64_t requiredInputBytes = 0ULL;     // aligned to 4B
    uint64_t requiredOutputBytes = 0ULL;    // aligned to 4B
    uint64_t requiredScratchBytes = 0ULL;   // per-block scratch (256KB * blockCount when needed)
    uint64_t requiredErrorFlagBytes = 0ULL; // blockCount * sizeof(uint32_t)
    uint64_t exactUncompressedBytes = 0ULL;
    uint32_t groupCountX = 0u;
    uint32_t groupCountY = 1u;
    uint32_t groupCountZ = 1u;
    GpuDecodeShader shader = GpuDecodeShader::DecodeFast;
    uint8_t padding_[3]{};
};

// Inspects a .cyfold frame and builds the exact GPU compute dispatch descriptor for Cyveyl / VulkanRunner.
[[nodiscard]] Result<GpuDispatchPlan> buildGpuDispatchPlan(
    std::span<const uint8_t> compressedFrame,
    const DecodeLimits& limits = {}) noexcept;

} // namespace cyfold
