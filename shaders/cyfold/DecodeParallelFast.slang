// CyFold GPU Compute Decoder — parallel-layout Fast profile (docs/ParallelLayout.md).
// 1 workgroup (128 threads) per independent <= 256 KiB block; owns the StoredRaw + Fast blocks of
// parallel-layout frames. The LZ engine (parse with prefix sums, word-parallel resolve with pointer
// jumping) lives in ParallelLzEngine.slang.

import CyFoldShared;

[[vk::binding(0, 0)]] ByteAddressBuffer gCompressed;
[[vk::binding(1, 0)]] RWByteAddressBuffer gOutput;
[[vk::binding(2, 0)]] RWByteAddressBuffer gScratch;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gErrorFlags;

[[vk::push_constant]] cyfold::gpu::DispatchDesc gDispatch;

#include "ParallelLzEngine.slang"

[shader("compute")]
[numthreads(CYFOLD_PARALLEL_THREADS, 1, 1)]
void csDecodeParallelFast(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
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
    if (!cyfold::shaderOwnsMode(cyfold::kShaderIdParallelFast, mode)) return; // routed to another shader

    err = validateParallelBlockRanges(gDispatch, desc);
    if (err != 0u) {
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    if (mode == cyfold::gpu::kBlockModeStoredRaw) {
        if (desc.compressedSize != desc.uncompressedSize) {
            if (tid == 0u) gErrorFlags[blockIdx] = 2u;
            return;
        }
        copyRawCompressedToDst(false, desc.compressedOffsetLo, desc.uncompressedOffsetLo, desc.uncompressedSize, tid);
        if (tid == 0u) gErrorFlags[blockIdx] = 0u;
        return;
    }

    err = decodeParallelFastPayload(desc.compressedOffsetLo, desc.compressedSize, false,
                                    desc.uncompressedOffsetLo, desc.uncompressedSize, tid);
    if (tid == 0u) gErrorFlags[blockIdx] = err;
}
