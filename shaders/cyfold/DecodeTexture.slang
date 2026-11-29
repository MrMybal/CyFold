// CyFold GPU Compute Decoder — Texture Profile (BC1 / BC4 / BC5 / BC7 / ASTC Stream Reassembly)
// Owns Texture blocks. Decodes the inner stream (rANS32 + LZ77 / Fast / Raw) into scratch, then all
// 32 lanes reassemble BCn/ASTC blocks directly in VRAM.

import CyFoldShared;

[[vk::binding(0, 0)]] ByteAddressBuffer gCompressed;
[[vk::binding(1, 0)]] RWByteAddressBuffer gOutput;
[[vk::binding(2, 0)]] RWByteAddressBuffer gScratch;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gErrorFlags;

[[vk::push_constant]] cyfold::gpu::DispatchDesc gDispatch;

// Compiled twice: classic layout (default) and, with -DCYFOLD_PARALLEL_LAYOUT, as the parallel-layout
// shader (DecodeParallelTexture.slang): 128 threads, inner Fast / Balanced payloads decoded by the
// parallel LZ engine, scratch slots sized from the push constants. The inverse filters are identical.
#if defined(CYFOLD_PARALLEL_LAYOUT)
#define CYFOLD_PARALLEL_NEEDS_RANS 1
#include "ParallelLzEngine.slang"
static const uint kGroupThreads = kThreads;
#define CYFOLD_GROUP_THREADS CYFOLD_PARALLEL_THREADS
#define CYFOLD_FRAME_VERSION 2u
#else
static const uint kGroupThreads = 32u;
#define CYFOLD_GROUP_THREADS 32
#define CYFOLD_FRAME_VERSION 1u
#endif

// gScratch -> gOutput word copy by the whole workgroup.
void copyStageToOutput(uint srcBase, uint dstBase, uint byteCount, uint tid) {
    uint wordCount = (byteCount + 3u) >> 2u;
    for (uint w = tid; w < wordCount; w += kGroupThreads) {
        gOutput.Store(dstBase + w * 4u, gScratch.Load(srcBase + w * 4u));
    }
}

// Stage-slot reads for the reassembly. Every record is read with aligned word loads only (at o & ~3,
// + 4, + 8) and its bytes are extracted with shifts. Reading the bytes one by one at addresses
// `base + i * 6 + c` (cyfold::readU8RW) is miscompiled by the Adreno 740 driver (Quest 3): it folds
// ((x + c) >> 2) into (x >> 2) + (c >> 2), which is wrong whenever the addition carries into bit 2, and
// the byte then comes from the previous word. Slot reads below may touch up to 7 bytes past a record,
// which stay inside the stage slot (slot >= block size + 4096).
uint stage4(uint o) {
    uint a = o & ~3u;
    uint sh = (o & 3u) * 8u;
    uint w0 = gScratch.Load(a);
    if (sh == 0u) return w0;
    return (w0 >> sh) | (gScratch.Load(a + 4u) << (32u - sh));
}

uint2 stage8(uint o) {
    uint a = o & ~3u;
    uint sh = (o & 3u) * 8u;
    uint w0 = gScratch.Load(a);
    uint w1 = gScratch.Load(a + 4u);
    if (sh == 0u) return uint2(w0, w1);
    uint w2 = gScratch.Load(a + 8u);
    return uint2((w0 >> sh) | (w1 << (32u - sh)), (w1 >> sh) | (w2 << (32u - sh)));
}

uint pack4Bytes(uint b0, uint b1, uint b2, uint b3) {
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

[shader("compute")]
[numthreads(CYFOLD_GROUP_THREADS, 1, 1)]
#if defined(CYFOLD_PARALLEL_LAYOUT)
void csDecodeParallelTexture(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
#else
void csDecodeTexture(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
#endif
    uint tid = localId.x;
    uint errCount = 0u;
    uint errStride = 0u;
    gErrorFlags.GetDimensions(errCount, errStride);

    uint blockIdx = 0u;
    if (!cyfold::resolveBlockIndex(gDispatch, groupId.x, errCount, blockIdx)) return;

    uint err = cyfold::checkDirectoryEntry(
        gDispatch, cyfold::bufferBytes(gCompressed), cyfold::bufferBytesRW(gOutput), blockIdx);
    if (err == 0u) err = cyfold::checkFrameVersion(gCompressed, gDispatch.frameByteSize, CYFOLD_FRAME_VERSION);
    if (err != 0u) {
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    cyfold::gpu::BlockDesc desc =
        cyfold::loadBlockDesc(gCompressed, gDispatch.directoryOffset, blockIdx);
    uint mode = cyfold::readBlockMode(desc);
#if defined(CYFOLD_PARALLEL_LAYOUT)
    if (!cyfold::shaderOwnsMode(cyfold::kShaderIdParallelTexture, mode)) return; // routed to another shader
    err = validateParallelBlockRanges(gDispatch, desc);
    uint scratchBase = 0u;
    uint slotBytes = 0u;
    if (err == 0u) {
        err = resolveParallelScratch(groupId.x, gDispatch.scratchStrideBytes, cyfold::bufferBytesRW(gScratch),
                                     scratchBase, slotBytes);
    }
    uint stage = scratchBase + 4u * slotBytes;
#else
    if (!cyfold::shaderOwnsMode(cyfold::kShaderIdTexture, mode)) return; // routed to another shader
    err = cyfold::validateBlockRanges(gDispatch, desc);
    uint scratchBase = 0u;
    if (err == 0u) {
        err = cyfold::resolveScratchBase(
            groupId.x, gDispatch.scratchStrideBytes, cyfold::bufferBytesRW(gScratch), scratchBase);
    }
    uint slotBytes = cyfold::kScratchSlotBytes;
    uint stage = scratchBase + cyfold::kScratchSlotStage;
#endif
    if (err != 0u) {
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    if (desc.compressedSize < 16u) {
        if (tid == 0u) gErrorFlags[blockIdx] = 6u;
        return;
    }

    uint hdrOff = desc.compressedOffsetLo;
    uint fmt = cyfold::readU32Unaligned(gCompressed, hdrOff + 0u);
    uint texBlockCount = cyfold::readU32Unaligned(gCompressed, hdrOff + 4u);
    uint innerMode = cyfold::readU32Unaligned(gCompressed, hdrOff + 8u);

    uint innerOff = hdrOff + 16u;
    uint innerSize = desc.compressedSize - 16u;
    uint outSize = desc.uncompressedSize;
    uint dstBase = desc.uncompressedOffsetLo;

    // Header validation mirrors decodeTextureBlock (src/codec/TextureCodec.cpp).
    uint blockBytes = (fmt == cyfold::gpu::kTexFmtBC1 || fmt == cyfold::gpu::kTexFmtBC4) ? 8u : 16u;
    uint k = outSize / blockBytes;
    uint aligned = k * blockBytes;
    if (fmt > cyfold::gpu::kTexFmtASTC) {
        err = 503u;
    } else if (texBlockCount > k) {
        err = 502u; // texBlockCount * blockBytes > outSize (overflow-safe)
    } else if (outSize > slotBytes) {
        err = 505u; // bounds every staging-slot access below
    } else if (innerMode == cyfold::gpu::kBlockModeStoredRaw && innerSize != outSize) {
        err = 504u;
    } else if (innerMode != cyfold::gpu::kBlockModeStoredRaw && innerMode != cyfold::gpu::kBlockModeFast &&
               innerMode != cyfold::gpu::kBlockModeBalanced) {
        err = 501u;
    }
    if (err != 0u) {
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    // Step 1: decode the split-stream payload into the scratch staging slot.
#if defined(CYFOLD_PARALLEL_LAYOUT)
    if (innerMode == cyfold::gpu::kBlockModeStoredRaw) {
        copyRawCompressedToDst(true, innerOff, stage, outSize, tid);
        workgroupStorageBarrier();
    } else if (innerMode == cyfold::gpu::kBlockModeFast) {
        err = decodeParallelFastPayload(innerOff, innerSize, true, stage, outSize, tid);
    } else {
        err = decodeParallelBalancedPayload(innerOff, innerSize, scratchBase, slotBytes, true, stage, outSize, tid);
    }
#else
    if (innerMode == cyfold::gpu::kBlockModeStoredRaw) {
        cyfold::copyRawFromCompressed(gCompressed, innerOff, gScratch, stage, outSize, tid);
        cyfold::syncStorage();
    } else if (innerMode == cyfold::gpu::kBlockModeFast) {
        uint r = 0u;
        if (tid == 0u) {
            r = cyfold::decodeFastPayload(gCompressed, innerOff, innerSize, gScratch, stage, outSize);
        }
        err = cyfold::shareLane0Result(tid, r);
    } else {
        err = cyfold::decodeBalancedPayload(
            gCompressed, innerOff, innerSize, gScratch, scratchBase, gScratch, stage, outSize, tid);
    }
#endif
    if (err != 0u) {
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    // Step 2: Parallel 32-lane reassembly of BC1/BC4/BC5/BC7/ASTC blocks directly into gOutput!

    if (fmt == cyfold::gpu::kTexFmtBC1) {
        uint s0 = stage;
        uint s1 = stage + k * 4u;
        for (uint i = tid; i < k; i += kGroupThreads) {
            uint w0 = cyfold::readU32RW(gScratch, s0 + i * 4u);
            uint w1 = cyfold::readU32RW(gScratch, s1 + i * 4u);
            gOutput.Store(dstBase + i * 8u + 0u, w0);
            gOutput.Store(dstBase + i * 8u + 4u, w1);
        }
    } else if (fmt == cyfold::gpu::kTexFmtBC4) {
        // Block i = 2 endpoint bytes (stream 0) + 6 index bytes (stream 1).
        uint s0 = stage;
        uint s1 = stage + k * 2u;
        for (uint i = tid; i < k; i += kGroupThreads) {
            uint e = stage4(s0 + i * 2u) & 0xFFFFu;
            uint2 x = stage8(s1 + i * 6u);
            gOutput.Store(dstBase + i * 8u + 0u, e | (x.x << 16u));
            gOutput.Store(dstBase + i * 8u + 4u, (x.x >> 16u) | (x.y << 16u));
        }
    } else if (fmt == cyfold::gpu::kTexFmtBC5) {
        // Block i = r0 r1 g0 g1 (stream 0) + 6 red index bytes (stream 1) + 6 green index bytes (stream 2).
        uint s0 = stage;
        uint s1 = stage + k * 4u;
        uint s2 = stage + k * 10u;
        for (uint i = tid; i < k; i += kGroupThreads) {
            uint e = stage4(s0 + i * 4u);
            uint2 r = stage8(s1 + i * 6u);
            uint2 g = stage8(s2 + i * 6u);
            gOutput.Store(dstBase + i * 16u + 0u, (e & 0xFFFFu) | (r.x << 16u));
            gOutput.Store(dstBase + i * 16u + 4u, (r.x >> 16u) | (r.y << 16u));
            gOutput.Store(dstBase + i * 16u + 8u, (e >> 16u) | (g.x << 16u));
            gOutput.Store(dstBase + i * 16u + 12u, (g.x >> 16u) | (g.y << 16u));
        }
    } else if (fmt == cyfold::gpu::kTexFmtBC7) {
        // Block i = 2 bytes (stream 0) + 4 bytes (stream 1) + 4 bytes (stream 2) + 6 bytes (stream 3).
        uint s0 = stage;
        uint s1 = stage + k * 2u;
        uint s2 = stage + k * 6u;
        uint s3 = stage + k * 10u;
        for (uint i = tid; i < k; i += kGroupThreads) {
            uint h = stage4(s0 + i * 2u) & 0xFFFFu;
            uint a = stage4(s1 + i * 4u);
            uint b = stage4(s2 + i * 4u);
            uint2 c = stage8(s3 + i * 6u);
            gOutput.Store(dstBase + i * 16u + 0u, h | (a << 16u));
            gOutput.Store(dstBase + i * 16u + 4u, (a >> 16u) | (b << 16u));
            gOutput.Store(dstBase + i * 16u + 8u, (b >> 16u) | (c.x << 16u));
            gOutput.Store(dstBase + i * 16u + 12u, (c.x >> 16u) | (c.y << 16u));
        }
    } else if (fmt == cyfold::gpu::kTexFmtASTC) {
        // Block i = 4 bytes (stream 0) + 6 bytes (stream 1) + 6 bytes (stream 2).
        uint s0 = stage;
        uint s1 = stage + k * 4u;
        uint s2 = stage + k * 10u;
        for (uint i = tid; i < k; i += kGroupThreads) {
            uint w0 = stage4(s0 + i * 4u);
            uint2 x = stage8(s1 + i * 6u);
            uint2 y = stage8(s2 + i * 6u);
            gOutput.Store(dstBase + i * 16u + 0u, w0);
            gOutput.Store(dstBase + i * 16u + 4u, x.x);
            gOutput.Store(dstBase + i * 16u + 8u, (x.y & 0xFFFFu) | (y.x << 16u));
            gOutput.Store(dstBase + i * 16u + 12u, (y.x >> 16u) | (y.y << 16u));
        }
    }

    // Trailing non-block-multiple bytes
    if (aligned < outSize && tid == 0u) {
        cyfold::WordStreamWriter writer = cyfold::WordStreamWriter(dstBase + aligned);
        for (uint p = aligned; p < outSize; ++p) {
            writer.writeByte(gOutput, cyfold::readU8RW(gScratch, stage + p));
        }
        writer.flush(gOutput);
    }

    if (tid == 0u) gErrorFlags[blockIdx] = 0u;
}
