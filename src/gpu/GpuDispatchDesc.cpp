#include "cyfold/gpu/GpuDispatchDesc.h"

#include "cyfold/codec/FrameCodec.h"

namespace cyfold {

namespace {

inline uint64_t alignUp4U64(uint64_t v) noexcept {
    return (v + 3ULL) & ~3ULL;
}

} // namespace

Result<GpuDispatchPlan> buildGpuDispatchPlan(
    std::span<const uint8_t> compressedFrame,
    const DecodeLimits& limits) noexcept {
    auto infoRes = inspectFrame(compressedFrame, limits);
    if (!infoRes.isOk()) {
        return infoRes.status();
    }
    const FrameInfo& info = infoRes.value();

    // Select the minimal shader capable of decoding all blocks in this frame.
    GpuDecodeShader shader = GpuDecodeShader::DecodeFast;
    bool needsScratch = false;
    for (const auto& blk : info.blocks) {
        const uint32_t mode = blk.blockCodecMode & 0xFFu;
        if (mode == gpu::kBlockModeTexture) {
            shader = GpuDecodeShader::DecodeTexture;
            needsScratch = true;
            break;
        }
        if (mode == gpu::kBlockModeStructured) {
            shader = GpuDecodeShader::DecodeStructured;
            needsScratch = true;
        } else if (mode == gpu::kBlockModeBalanced && shader == GpuDecodeShader::DecodeFast) {
            shader = GpuDecodeShader::DecodeRans32;
            needsScratch = true;
        }
    }

    // 4 x 64 KB = 256 KB per block for rANS sub-streams + filter staging (zero shared memory overflow).
    constexpr uint32_t kScratchStrideBytes = 262144u;

    GpuDispatchPlan plan{};
    plan.shader = shader;
    plan.groupCountX = info.blockCount;
    plan.groupCountY = 1u;
    plan.groupCountZ = 1u;
    plan.exactUncompressedBytes = info.uncompressedSize;
    plan.requiredInputBytes = alignUp4U64(std::max<size_t>(4u, compressedFrame.size()));
    plan.requiredOutputBytes = alignUp4U64(std::max<uint64_t>(4ULL, info.uncompressedSize));
    plan.requiredScratchBytes =
        needsScratch ? (static_cast<uint64_t>(std::max(1u, info.blockCount)) * kScratchStrideBytes)
                     : 16ULL;
    plan.requiredErrorFlagBytes = static_cast<uint64_t>(std::max(1u, info.blockCount)) * sizeof(uint32_t);

    plan.pushConstants.blockCount = info.blockCount;
    plan.pushConstants.firstBlockIndex = 0u;
    plan.pushConstants.frameByteSize = static_cast<uint32_t>(compressedFrame.size());
    plan.pushConstants.outputByteSize = static_cast<uint32_t>(info.uncompressedSize);
    plan.pushConstants.directoryOffset = info.directoryOffset;
    plan.pushConstants.scratchStrideBytes = needsScratch ? kScratchStrideBytes : 0u;
    plan.pushConstants.flags = info.flags;
    plan.pushConstants.reserved = 0u;

    return plan;
}

} // namespace cyfold
