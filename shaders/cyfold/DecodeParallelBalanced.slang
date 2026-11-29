// CyFold GPU Compute Decoder — parallel-layout Balanced profile (docs/ParallelLayout.md).
// 1 workgroup (128 threads) per independent <= 256 KiB block: the four rANS32 streams are decoded by
// lanes 0..31 into scratch slots 0..3 (as in the classic decoder), then the whole workgroup
// reconstructs the LZ77 output with the parallel engine (sequence parse with prefix sums and a
// repeat-offset state scan, word-parallel resolve with pointer jumping).

import CyFoldShared;

[[vk::binding(0, 0)]] ByteAddressBuffer gCompressed;
[[vk::binding(1, 0)]] RWByteAddressBuffer gOutput;
[[vk::binding(2, 0)]] RWByteAddressBuffer gScratch;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gErrorFlags;

[[vk::push_constant]] cyfold::gpu::DispatchDesc gDispatch;

#define CYFOLD_PARALLEL_NEEDS_RANS 1
#include "ParallelLzEngine.slang"

[shader("compute")]
[numthreads(CYFOLD_PARALLEL_THREADS, 1, 1)]
void csDecodeParallelBalanced(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint tid = localId.x;
    uint errCount = 0u;
    uint errStride = 0u;
    gErrorFlags.GetDimensions(errCount, errStride);

    uint blockIdx = 0u;
    if (!cyfold::resolveBlockIndex(gDispatch, groupId.x, errCount, blockIdx)) return;

    uint err = cyfold::checkDirectoryEntry(
        gDispatch, cyfold::bufferBytes(gCompressed), cyfold::bufferBytesRW(gOutput), blockIdx);
    if (err == 0u) err = cyfold::checkFrameVersion(gCompressed, gDispatch.frameByteSize, 2u);
    if (err != 0u) {
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    cyfold::gpu::BlockDesc desc =
        cyfold::loadBlockDesc(gCompressed, gDispatch.directoryOffset, blockIdx);
    uint mode = cyfold::readBlockMode(desc);
    if (!cyfold::shaderOwnsMode(cyfold::kShaderIdParallelBalanced, mode)) return; // routed elsewhere

    err = validateParallelBlockRanges(gDispatch, desc);
    uint scratchBase = 0u;
    uint slotBytes = 0u;
    if (err == 0u) {
        err = resolveParallelScratch(groupId.x, gDispatch.scratchStrideBytes, cyfold::bufferBytesRW(gScratch),
                                     scratchBase, slotBytes);
    }
    if (err != 0u) {
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    err = decodeParallelBalancedPayload(desc.compressedOffsetLo, desc.compressedSize, scratchBase, slotBytes,
                                        false, desc.uncompressedOffsetLo, desc.uncompressedSize, tid);
    if (tid == 0u) gErrorFlags[blockIdx] = err;
}
