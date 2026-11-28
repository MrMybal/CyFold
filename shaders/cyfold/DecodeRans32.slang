// CyFold GPU Compute Decoder — Balanced Profile (32-Way rANS via Vulkan Subgroups + 16 KB Ring-Cached LZ77)
// Owns Balanced blocks (see cyfold::shaderOwnsMode); the decoder itself lives in CyFoldShared.
// Total shared memory: ~21.6 KB (< 32 KB Vulkan 1.3 spec guaranteed minimum).

import CyFoldShared;

[[vk::binding(0, 0)]] ByteAddressBuffer gCompressed;
[[vk::binding(1, 0)]] RWByteAddressBuffer gOutput;
[[vk::binding(2, 0)]] RWByteAddressBuffer gScratch;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gErrorFlags;

[[vk::push_constant]] cyfold::gpu::DispatchDesc gDispatch;

[shader("compute")]
[numthreads(32, 1, 1)]
void csDecodeRans32(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint tid = localId.x;
    uint errCount = 0u;
    uint errStride = 0u;
    gErrorFlags.GetDimensions(errCount, errStride);

    uint blockIdx = 0u;
    if (!cyfold::resolveBlockIndex(gDispatch, groupId.x, errCount, blockIdx)) return;

    uint err = cyfold::checkDirectoryEntry(
        gDispatch, cyfold::bufferBytes(gCompressed), cyfold::bufferBytesRW(gOutput), blockIdx);
    if (err == 0u) err = cyfold::checkFrameVersion(gCompressed, gDispatch.frameByteSize, 1u);
    if (err != 0u) {
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    cyfold::gpu::BlockDesc desc =
        cyfold::loadBlockDesc(gCompressed, gDispatch.directoryOffset, blockIdx);
    uint mode = cyfold::readBlockMode(desc);
    if (!cyfold::shaderOwnsMode(cyfold::kShaderIdRans32, mode)) return; // routed to another shader

    err = cyfold::validateBlockRanges(gDispatch, desc);
    uint scratchBase = 0u;
    if (err == 0u) {
        err = cyfold::resolveScratchBase(
            groupId.x, gDispatch.scratchStrideBytes, cyfold::bufferBytesRW(gScratch), scratchBase);
    }
    if (err != 0u) {
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    err = cyfold::decodeBalancedPayload(
        gCompressed, desc.compressedOffsetLo, desc.compressedSize,
        gScratch, scratchBase,
        gOutput, desc.uncompressedOffsetLo, desc.uncompressedSize, tid);
    if (tid == 0u) gErrorFlags[blockIdx] = err;
}
