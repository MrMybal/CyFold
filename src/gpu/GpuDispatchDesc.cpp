#include "core/Trace.h"

#include "cyfold/gpu/GpuDispatchDesc.h"

#include <algorithm>
#include <array>

#include "cyfold/codec/FrameCodec.h"

namespace cyfold {

namespace {

inline uint64_t alignUp4U64(uint64_t v) noexcept {
    return (v + 3ULL) & ~3ULL;
}

// Largest 4-byte aligned size the 32-bit shader address arithmetic can handle.
constexpr uint64_t kGpuMaxAddressableBytes = 0xFFFFFFFCULL;

struct ShaderBlockRange {
    uint32_t first = UINT32_MAX;
    uint32_t last = 0u;
    uint32_t count = 0u;
};

} // namespace

Result<GpuDispatchPlan> buildGpuDispatchPlan(
    std::span<const uint8_t> compressedFrame,
    const DecodeLimits& limits,
    const GpuPlanOptions& options) noexcept {
    CYFOLD_TRACE_SCOPE("CyFold.GPU.Plan");
    auto infoRes = inspectFrame(compressedFrame, limits);
    if (!infoRes.isOk()) {
        return infoRes.status();
    }
    return buildGpuDispatchPlanFromInfo(compressedFrame, infoRes.value(), options);
}

Result<GpuDispatchPlan> buildGpuDispatchPlanFromInfo(
    std::span<const uint8_t> compressedFrame,
    const FrameInfo& info,
    const GpuPlanOptions& options) noexcept {
    CYFOLD_TRACE_SCOPE("CyFold.GPU.PlanFromInfo");
    if (info.blocks.size() != static_cast<size_t>(info.blockCount)) {
        return Status::error(ErrorCode::InvalidArgument, "FrameInfo block directory size != blockCount");
    }
    // The shaders use 32-bit byte addresses (DispatchDesc is 32-bit).
    if (static_cast<uint64_t>(compressedFrame.size()) > kGpuMaxAddressableBytes) {
        return Status::error(ErrorCode::LimitExceeded, "GPU decode supports compressed frames up to 4 GiB");
    }
    if (info.uncompressedSize > kGpuMaxAddressableBytes) {
        return Status::error(ErrorCode::LimitExceeded, "GPU decode supports uncompressed frames up to 4 GiB");
    }
    if ((info.directoryOffset & 3u) != 0u) {
        return Status::error(ErrorCode::CorruptedHeader, "GPU decode requires a 4-byte aligned BlockDirectory");
    }

    std::array<ShaderBlockRange, kGpuDecodeShaderCount> ranges{};
    for (uint32_t i = 0u; i < info.blockCount; ++i) {
        const gpu::BlockDesc& b = info.blocks[i];
        if (b.compressedOffsetHi != 0u || b.uncompressedOffsetHi != 0u) {
            return Status::error(ErrorCode::LimitExceeded, "GPU decode requires 32-bit block offsets");
        }
        // Word stores need aligned destinations; otherwise two workgroups would share an output word.
        if ((b.uncompressedOffsetLo & 3u) != 0u) {
            return Status::error(
                ErrorCode::CorruptedHeader,
                "GPU decode requires 4-byte aligned block output offsets (non-final blocks must be blockSize)");
        }
        const GpuDecodeShader shader = gpuDecodeShaderForBlock(info.layout, b.blockCodecMode & 0xFFu);
        ShaderBlockRange& r = ranges[static_cast<size_t>(shader)];
        r.first = std::min(r.first, i);
        r.last = std::max(r.last, i);
        ++r.count;
    }

    const uint32_t maxGroups = std::max(1u, options.maxGroupsPerDispatch);
    if (options.parallelWorkgroupSize != kGpuParallelWorkgroupSize &&
        options.parallelWorkgroupSize != kGpuParallelWorkgroupSizeLarge) {
        return Status::error(ErrorCode::InvalidArgument, "GpuPlanOptions::parallelWorkgroupSize must be 128 or 256");
    }
    if (!isValidBlockSizeForLayout(info.blockSize, info.layout)) {
        return Status::error(ErrorCode::CorruptedHeader, "Invalid blockSize for the frame layout");
    }
    const uint32_t scratchStride = gpuScratchBytesPerBlock(info.layout, info.blockSize);
    uint64_t scratchGroups64 = options.maxScratchBytesPerDispatch / scratchStride;
    // Keep (groupId.x + 1) * stride and the scratch buffer size inside 32-bit shader arithmetic.
    scratchGroups64 = std::min<uint64_t>(scratchGroups64, kGpuMaxAddressableBytes / scratchStride);
    scratchGroups64 = std::min<uint64_t>(scratchGroups64, maxGroups);
    const uint32_t scratchGroups = static_cast<uint32_t>(scratchGroups64);

    GpuDispatchPlan plan{};
    plan.blockCount = info.blockCount;
    plan.errorFlagClearValue = kGpuErrorFlagNotDecoded;
    plan.exactUncompressedBytes = info.uncompressedSize;
    plan.requiredInputBytes = alignUp4U64(std::max<uint64_t>(4ULL, compressedFrame.size()));
    plan.requiredOutputBytes = alignUp4U64(std::max<uint64_t>(4ULL, info.uncompressedSize));
    plan.requiredErrorFlagBytes = static_cast<uint64_t>(std::max(1u, info.blockCount)) * sizeof(uint32_t);
    plan.requiredScratchBytes = 16ULL;
    plan.scratchStrideBytes = scratchStride;

    uint32_t primaryCount = 0u;
    for (uint32_t s = 0u; s < kGpuDecodeShaderCount; ++s) {
        const ShaderBlockRange& r = ranges[s];
        if (r.count == 0u) {
            continue;
        }
        const auto shader = static_cast<GpuDecodeShader>(s);
        const bool usesScratch = gpuDecodeShaderUsesScratch(shader);
        const uint32_t groupsPerDispatch = usesScratch ? scratchGroups : maxGroups;
        if (groupsPerDispatch == 0u) {
            return Status::error(
                ErrorCode::LimitExceeded,
                "GPU scratch budget per dispatch is smaller than one workgroup's scratch");
        }
        if (r.count > primaryCount) {
            primaryCount = r.count;
            plan.primaryShader = shader;
        }

        for (uint64_t start = r.first; start <= r.last; start += groupsPerDispatch) {
            const uint32_t groups =
                static_cast<uint32_t>(std::min<uint64_t>(groupsPerDispatch, static_cast<uint64_t>(r.last) + 1ULL - start));
            GpuDispatch d{};
            d.shader = shader;
            d.usesScratch = usesScratch;
            d.workgroupSize = gpuDecodeShaderIsParallel(shader) ? options.parallelWorkgroupSize : 32u;
            d.groupCountX = groups;
            d.groupCountY = 1u;
            d.groupCountZ = 1u;
            d.pushConstants.blockCount = info.blockCount;
            d.pushConstants.firstBlockIndex = static_cast<uint32_t>(start);
            d.pushConstants.frameByteSize = static_cast<uint32_t>(compressedFrame.size());
            d.pushConstants.outputByteSize = static_cast<uint32_t>(info.uncompressedSize);
            d.pushConstants.directoryOffset = info.directoryOffset;
            d.pushConstants.scratchStrideBytes = usesScratch ? scratchStride : 0u;
            d.pushConstants.flags = info.flags;
            d.pushConstants.reserved = 0u;
            if (usesScratch) {
                plan.requiredScratchBytes = std::max<uint64_t>(
                    plan.requiredScratchBytes, static_cast<uint64_t>(groups) * scratchStride);
            }
            plan.dispatches.push_back(d);
        }
    }

    if (!plan.dispatches.empty()) {
        const GpuDispatch& front = plan.dispatches.front();
        plan.shader = front.shader;
        plan.pushConstants = front.pushConstants;
        plan.groupCountX = front.groupCountX;
        plan.groupCountY = front.groupCountY;
        plan.groupCountZ = front.groupCountZ;
    }
    CYFOLD_TRACE_VALUE(dispatchCount, plan.dispatches.size());
    CYFOLD_TRACE_VALUE(scratchBytes, plan.requiredScratchBytes);
    return plan;
}

} // namespace cyfold
