#pragma once

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "cyfold/codec/FrameCodec.h"
#include "cyfold/core/Limits.h"
#include "cyfold/core/Status.h"
#include "cyfold/core/Types.h"
#include "cyfold/shared/GpuFrameDesc.h"

namespace cyfold {

enum class GpuDecodeShader : uint8_t {
    DecodeFast = 0,
    DecodeRans32 = 1,
    DecodeStructured = 2,
    DecodeTexture = 3,
    DecodeFastV2 = 4 // format v2 frames (StoredRaw + FastV2 blocks), intra-block parallel LZ
};

inline constexpr uint32_t kGpuDecodeShaderCount = 5u;

[[nodiscard]] constexpr std::string_view gpuDecodeShaderName(GpuDecodeShader shader) noexcept {
    switch (shader) {
        case GpuDecodeShader::DecodeFast: return "DecodeFast";
        case GpuDecodeShader::DecodeRans32: return "DecodeRans32";
        case GpuDecodeShader::DecodeStructured: return "DecodeStructured";
        case GpuDecodeShader::DecodeTexture: return "DecodeTexture";
        case GpuDecodeShader::DecodeFastV2: return "DecodeFastV2";
    }
    return "Unknown";
}

[[nodiscard]] constexpr std::string_view gpuDecodeShaderEntryPoint(GpuDecodeShader shader) noexcept {
    switch (shader) {
        case GpuDecodeShader::DecodeFast: return "csDecodeFast";
        case GpuDecodeShader::DecodeRans32: return "csDecodeRans32";
        case GpuDecodeShader::DecodeStructured: return "csDecodeStructured";
        case GpuDecodeShader::DecodeTexture: return "csDecodeTexture";
        case GpuDecodeShader::DecodeFastV2: return "csDecodeFastV2";
    }
    return "";
}

[[nodiscard]] constexpr std::string_view gpuDecodeShaderFile(GpuDecodeShader shader) noexcept {
    switch (shader) {
        case GpuDecodeShader::DecodeFast: return "cyfold/DecodeFast.slang";
        case GpuDecodeShader::DecodeRans32: return "cyfold/DecodeRans32.slang";
        case GpuDecodeShader::DecodeStructured: return "cyfold/DecodeStructured.slang";
        case GpuDecodeShader::DecodeTexture: return "cyfold/DecodeTexture.slang";
        case GpuDecodeShader::DecodeFastV2: return "cyfold/DecodeFastV2.slang";
    }
    return "";
}

// ---------------------------------------------------------------------------------------------
// GPU <-> host contract constants (mirrored in shaders/cyfold/CyFoldShared.slang).
// ---------------------------------------------------------------------------------------------

// Per-workgroup scratch: 5 slots of (kMaxBlockSize + 4096) bytes = 4 rANS symbol streams + 1 staging slot.
inline constexpr uint32_t kGpuScratchSlotBytes = 69632u;
inline constexpr uint32_t kGpuScratchBytesPerBlock = 5u * kGpuScratchSlotBytes; // 348160
// gErrorFlags must be cleared to this value before the dispatches: a block that no dispatch decoded
// keeps it and is reported as an error. Shaders write 0 on success and a non-zero code on failure.
inline constexpr uint32_t kGpuErrorFlagNotDecoded = 0xFFFFFFFFu;
// Vulkan 1.3 guaranteed minimums (maxComputeWorkGroupCount[0], maxStorageBufferRange).
inline constexpr uint32_t kGpuDefaultMaxGroupsPerDispatch = 65535u;
inline constexpr uint64_t kGpuDefaultMaxScratchBytesPerDispatch = 1ULL << 27u; // 128 MiB

// Block-mode routing: every block is decoded by exactly one shader (mirrors cyfold::shaderOwnsMode).
[[nodiscard]] constexpr GpuDecodeShader gpuDecodeShaderForBlockMode(uint32_t mode) noexcept {
    switch (mode) {
        case gpu::kBlockModeBalanced: return GpuDecodeShader::DecodeRans32;
        case gpu::kBlockModeStructured: return GpuDecodeShader::DecodeStructured;
        case gpu::kBlockModeTexture: return GpuDecodeShader::DecodeTexture;
        default: return GpuDecodeShader::DecodeFast; // StoredRaw, Fast
    }
}

// Version-aware routing: every block of a format v2 frame goes to DecodeFastV2.
[[nodiscard]] constexpr GpuDecodeShader gpuDecodeShaderForBlock(uint32_t formatVersion, uint32_t mode) noexcept {
    return formatVersion == 2u ? GpuDecodeShader::DecodeFastV2 : gpuDecodeShaderForBlockMode(mode);
}

[[nodiscard]] constexpr bool gpuDecodeShaderUsesScratch(GpuDecodeShader shader) noexcept {
    return shader != GpuDecodeShader::DecodeFast && shader != GpuDecodeShader::DecodeFastV2;
}

// Device / budget limits used to split the work into several dispatches.
struct GpuPlanOptions {
    uint32_t maxGroupsPerDispatch = kGpuDefaultMaxGroupsPerDispatch;            // <= maxComputeWorkGroupCount[0]
    uint64_t maxScratchBytesPerDispatch = kGpuDefaultMaxScratchBytesPerDispatch; // <= maxStorageBufferRange
};

// One vkCmdDispatch: workgroup g handles block (pushConstants.firstBlockIndex + g) if `shader` owns
// that block's mode, otherwise it exits immediately without writing. All scratch-using dispatches
// reuse the same scratch buffer, so a compute->compute memory barrier is required between them.
struct GpuDispatch {
    gpu::DispatchDesc pushConstants{};
    uint32_t groupCountX = 0u;
    uint32_t groupCountY = 1u;
    uint32_t groupCountZ = 1u;
    GpuDecodeShader shader = GpuDecodeShader::DecodeFast;
    bool usesScratch = false;
    uint8_t padding_[2]{};
};

// Backend-agnostic GPU decompression dispatch plan consumable directly by Cyveyl or any Vulkan 1.3 RHI.
//
// Consumers MUST clear gErrorFlags to `errorFlagClearValue`, execute every entry of `dispatches` in
// order (with a compute->compute barrier between scratch-using dispatches), and treat any non-zero
// error flag as a decode failure. Block / frame XXH64 checksums are NOT verified by the shaders: the
// consumer must verify them on the decoded output (VulkanRunner does). The legacy single-dispatch
// fields `shader`, `pushConstants` and `groupCount*` only describe `dispatches.front()` and are kept
// for source compatibility; executing only them is not enough for mixed-mode or large frames.
struct GpuDispatchPlan {
    gpu::DispatchDesc pushConstants{};
    uint64_t requiredInputBytes = 0ULL;     // aligned to 4B
    uint64_t requiredOutputBytes = 0ULL;    // aligned to 4B
    uint64_t requiredScratchBytes = 0ULL;   // largest scratch-using dispatch (groups * stride), >= 16
    uint64_t requiredErrorFlagBytes = 0ULL; // blockCount * sizeof(uint32_t)
    uint64_t exactUncompressedBytes = 0ULL;
    uint32_t groupCountX = 0u;
    uint32_t groupCountY = 1u;
    uint32_t groupCountZ = 1u;
    GpuDecodeShader shader = GpuDecodeShader::DecodeFast; // == dispatches.front().shader
    GpuDecodeShader primaryShader = GpuDecodeShader::DecodeFast; // shader decoding the most blocks
    uint8_t padding_[2]{};

    uint32_t errorFlagClearValue = kGpuErrorFlagNotDecoded;
    uint32_t blockCount = 0u;
    std::vector<GpuDispatch> dispatches;
};

// Inspects a .cyfold frame and builds the GPU compute dispatches for Cyveyl / VulkanRunner.
// Additionally rejects frames the 32-bit GPU path cannot address: > 4 GiB input or output,
// directory or block output offsets that are not 4-byte aligned, or a scratch budget smaller
// than one workgroup's scratch.
[[nodiscard]] Result<GpuDispatchPlan> buildGpuDispatchPlan(
    std::span<const uint8_t> compressedFrame,
    const DecodeLimits& limits = {},
    const GpuPlanOptions& options = {}) noexcept;

// Same, from an already inspected frame (`info` must come from inspectFrame(compressedFrame)).
[[nodiscard]] Result<GpuDispatchPlan> buildGpuDispatchPlanFromInfo(
    std::span<const uint8_t> compressedFrame,
    const FrameInfo& info,
    const GpuPlanOptions& options = {}) noexcept;

} // namespace cyfold
