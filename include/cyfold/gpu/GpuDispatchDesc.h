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
    // Parallel-layout frames (FrameLayout::Parallel): one 128-thread workgroup decodes each block
    // with intra-block parallel LZ (docs/ParallelLayout.md).
    DecodeParallelFast = 4, // StoredRaw + Fast
    DecodeParallelBalanced = 5,
    DecodeParallelStructured = 6,
    DecodeParallelTexture = 7
};

inline constexpr uint32_t kGpuDecodeShaderCount = 8u;

[[nodiscard]] constexpr std::string_view gpuDecodeShaderName(GpuDecodeShader shader) noexcept {
    switch (shader) {
        case GpuDecodeShader::DecodeFast: return "DecodeFast";
        case GpuDecodeShader::DecodeRans32: return "DecodeRans32";
        case GpuDecodeShader::DecodeStructured: return "DecodeStructured";
        case GpuDecodeShader::DecodeTexture: return "DecodeTexture";
        case GpuDecodeShader::DecodeParallelFast: return "DecodeParallelFast";
        case GpuDecodeShader::DecodeParallelBalanced: return "DecodeParallelBalanced";
        case GpuDecodeShader::DecodeParallelStructured: return "DecodeParallelStructured";
        case GpuDecodeShader::DecodeParallelTexture: return "DecodeParallelTexture";
    }
    return "Unknown";
}

[[nodiscard]] constexpr std::string_view gpuDecodeShaderEntryPoint(GpuDecodeShader shader) noexcept {
    switch (shader) {
        case GpuDecodeShader::DecodeFast: return "csDecodeFast";
        case GpuDecodeShader::DecodeRans32: return "csDecodeRans32";
        case GpuDecodeShader::DecodeStructured: return "csDecodeStructured";
        case GpuDecodeShader::DecodeTexture: return "csDecodeTexture";
        case GpuDecodeShader::DecodeParallelFast: return "csDecodeParallelFast";
        case GpuDecodeShader::DecodeParallelBalanced: return "csDecodeParallelBalanced";
        case GpuDecodeShader::DecodeParallelStructured: return "csDecodeParallelStructured";
        case GpuDecodeShader::DecodeParallelTexture: return "csDecodeParallelTexture";
    }
    return "";
}

[[nodiscard]] constexpr std::string_view gpuDecodeShaderFile(GpuDecodeShader shader) noexcept {
    switch (shader) {
        case GpuDecodeShader::DecodeFast: return "cyfold/DecodeFast.slang";
        case GpuDecodeShader::DecodeRans32: return "cyfold/DecodeRans32.slang";
        case GpuDecodeShader::DecodeStructured: return "cyfold/DecodeStructured.slang";
        case GpuDecodeShader::DecodeTexture: return "cyfold/DecodeTexture.slang";
        case GpuDecodeShader::DecodeParallelFast: return "cyfold/DecodeParallelFast.slang";
        case GpuDecodeShader::DecodeParallelBalanced: return "cyfold/DecodeParallelBalanced.slang";
        case GpuDecodeShader::DecodeParallelStructured: return "cyfold/DecodeParallelStructured.slang";
        case GpuDecodeShader::DecodeParallelTexture: return "cyfold/DecodeParallelTexture.slang";
    }
    return "";
}

[[nodiscard]] constexpr bool gpuDecodeShaderIsParallel(GpuDecodeShader shader) noexcept {
    return shader == GpuDecodeShader::DecodeParallelFast || shader == GpuDecodeShader::DecodeParallelBalanced ||
           shader == GpuDecodeShader::DecodeParallelStructured || shader == GpuDecodeShader::DecodeParallelTexture;
}

// Workgroup sizes of the DecodeParallel* shaders (each is compiled for both).
inline constexpr uint32_t kGpuParallelWorkgroupSize = 128u;      // Vulkan 1.3 minimum, always available
inline constexpr uint32_t kGpuParallelWorkgroupSizeLarge = 256u; // halves the resolve steps of a block

// Compiled SPIR-V file name of a shader (<file stem>.cs.spv; parallel shaders compiled for 256 threads
// are <file stem>256.cs.spv).
[[nodiscard]] constexpr std::string_view gpuDecodeShaderSpvFile(
    GpuDecodeShader shader, uint32_t workgroupSize = kGpuParallelWorkgroupSize) noexcept {
    if (workgroupSize == kGpuParallelWorkgroupSizeLarge) {
        switch (shader) {
            case GpuDecodeShader::DecodeParallelFast: return "DecodeParallelFast256.cs.spv";
            case GpuDecodeShader::DecodeParallelBalanced: return "DecodeParallelBalanced256.cs.spv";
            case GpuDecodeShader::DecodeParallelStructured: return "DecodeParallelStructured256.cs.spv";
            case GpuDecodeShader::DecodeParallelTexture: return "DecodeParallelTexture256.cs.spv";
            default: break;
        }
    }
    switch (shader) {
        case GpuDecodeShader::DecodeFast: return "DecodeFast.cs.spv";
        case GpuDecodeShader::DecodeRans32: return "DecodeRans32.cs.spv";
        case GpuDecodeShader::DecodeStructured: return "DecodeStructured.cs.spv";
        case GpuDecodeShader::DecodeTexture: return "DecodeTexture.cs.spv";
        case GpuDecodeShader::DecodeParallelFast: return "DecodeParallelFast.cs.spv";
        case GpuDecodeShader::DecodeParallelBalanced: return "DecodeParallelBalanced.cs.spv";
        case GpuDecodeShader::DecodeParallelStructured: return "DecodeParallelStructured.cs.spv";
        case GpuDecodeShader::DecodeParallelTexture: return "DecodeParallelTexture.cs.spv";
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

// Layout-aware routing: parallel-layout frames use the DecodeParallel* shaders.
[[nodiscard]] constexpr GpuDecodeShader gpuDecodeShaderForBlock(FrameLayout layout, uint32_t mode) noexcept {
    if (layout != FrameLayout::Parallel) {
        return gpuDecodeShaderForBlockMode(mode);
    }
    switch (mode) {
        case gpu::kBlockModeBalanced: return GpuDecodeShader::DecodeParallelBalanced;
        case gpu::kBlockModeStructured: return GpuDecodeShader::DecodeParallelStructured;
        case gpu::kBlockModeTexture: return GpuDecodeShader::DecodeParallelTexture;
        default: return GpuDecodeShader::DecodeParallelFast; // StoredRaw, Fast
    }
}

[[nodiscard]] constexpr bool gpuDecodeShaderUsesScratch(GpuDecodeShader shader) noexcept {
    return shader != GpuDecodeShader::DecodeFast && shader != GpuDecodeShader::DecodeParallelFast;
}

// Per-workgroup scratch of the parallel-layout shaders: 5 slots of (blockSize + 4096) bytes (frames
// with 64 KiB blocks use exactly the classic 348160 B). The shaders take slot size = stride / 5 from
// the push constants and bound every scratch access by it.
[[nodiscard]] constexpr uint32_t gpuParallelScratchBytesPerBlock(uint32_t blockSize) noexcept {
    return 5u * (blockSize + 4096u);
}

[[nodiscard]] constexpr uint32_t gpuScratchBytesPerBlock(FrameLayout layout, uint32_t blockSize) noexcept {
    return layout == FrameLayout::Parallel ? gpuParallelScratchBytesPerBlock(blockSize) : kGpuScratchBytesPerBlock;
}

// Device / budget limits used to split the work into several dispatches.
struct GpuPlanOptions {
    uint32_t maxGroupsPerDispatch = kGpuDefaultMaxGroupsPerDispatch;            // <= maxComputeWorkGroupCount[0]
    uint64_t maxScratchBytesPerDispatch = kGpuDefaultMaxScratchBytesPerDispatch; // <= maxStorageBufferRange
    // Workgroup size of the DecodeParallel* shaders: 128 (always valid) or 256 (needs
    // maxComputeWorkGroupInvocations >= 256 and maxComputeWorkGroupSize[0] >= 256; VulkanRunner picks it
    // automatically on such devices). Classic shaders always run 32 threads.
    uint32_t parallelWorkgroupSize = kGpuParallelWorkgroupSize;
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
    uint32_t workgroupSize = 32u; // threads per workgroup of `shader` (selects its SPIR-V variant)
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
    uint32_t scratchStrideBytes = 0u;      // per-workgroup scratch stride (gpuScratchBytesPerBlock)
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
