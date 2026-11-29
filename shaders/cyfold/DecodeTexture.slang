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
        uint s0 = stage;
        uint s1 = stage + k * 2u;
        for (uint i = tid; i < k; i += kGroupThreads) {
            uint b0 = cyfold::readU8RW(gScratch, s0 + i * 2u + 0u);
            uint b1 = cyfold::readU8RW(gScratch, s0 + i * 2u + 1u);
            uint b2 = cyfold::readU8RW(gScratch, s1 + i * 6u + 0u);
            uint b3 = cyfold::readU8RW(gScratch, s1 + i * 6u + 1u);
            uint b4 = cyfold::readU8RW(gScratch, s1 + i * 6u + 2u);
            uint b5 = cyfold::readU8RW(gScratch, s1 + i * 6u + 3u);
            uint b6 = cyfold::readU8RW(gScratch, s1 + i * 6u + 4u);
            uint b7 = cyfold::readU8RW(gScratch, s1 + i * 6u + 5u);
            gOutput.Store(dstBase + i * 8u + 0u, pack4Bytes(b0, b1, b2, b3));
            gOutput.Store(dstBase + i * 8u + 4u, pack4Bytes(b4, b5, b6, b7));
        }
    } else if (fmt == cyfold::gpu::kTexFmtBC5) {
        uint s0 = stage;
        uint s1 = stage + k * 4u;
        uint s2 = stage + k * 10u;
        for (uint i = tid; i < k; i += kGroupThreads) {
            uint r0 = cyfold::readU8RW(gScratch, s0 + i * 4u + 0u);
            uint r1 = cyfold::readU8RW(gScratch, s0 + i * 4u + 1u);
            uint g0 = cyfold::readU8RW(gScratch, s0 + i * 4u + 2u);
            uint g1 = cyfold::readU8RW(gScratch, s0 + i * 4u + 3u);

            uint r2 = cyfold::readU8RW(gScratch, s1 + i * 6u + 0u);
            uint r3 = cyfold::readU8RW(gScratch, s1 + i * 6u + 1u);
            uint r4 = cyfold::readU8RW(gScratch, s1 + i * 6u + 2u);
            uint r5 = cyfold::readU8RW(gScratch, s1 + i * 6u + 3u);
            uint r6 = cyfold::readU8RW(gScratch, s1 + i * 6u + 4u);
            uint r7 = cyfold::readU8RW(gScratch, s1 + i * 6u + 5u);

            uint g2 = cyfold::readU8RW(gScratch, s2 + i * 6u + 0u);
            uint g3 = cyfold::readU8RW(gScratch, s2 + i * 6u + 1u);
            uint g4 = cyfold::readU8RW(gScratch, s2 + i * 6u + 2u);
            uint g5 = cyfold::readU8RW(gScratch, s2 + i * 6u + 3u);
            uint g6 = cyfold::readU8RW(gScratch, s2 + i * 6u + 4u);
            uint g7 = cyfold::readU8RW(gScratch, s2 + i * 6u + 5u);

            gOutput.Store(dstBase + i * 16u + 0u, pack4Bytes(r0, r1, r2, r3));
            gOutput.Store(dstBase + i * 16u + 4u, pack4Bytes(r4, r5, r6, r7));
            gOutput.Store(dstBase + i * 16u + 8u, pack4Bytes(g0, g1, g2, g3));
            gOutput.Store(dstBase + i * 16u + 12u, pack4Bytes(g4, g5, g6, g7));
        }
    } else if (fmt == cyfold::gpu::kTexFmtBC7) {
        uint s0 = stage;
        uint s1 = stage + k * 2u;
        uint s2 = stage + k * 6u;
        uint s3 = stage + k * 10u;
        for (uint i = tid; i < k; i += kGroupThreads) {
            uint b0 = cyfold::readU8RW(gScratch, s0 + i * 2u + 0u);
            uint b1 = cyfold::readU8RW(gScratch, s0 + i * 2u + 1u);
            uint b2 = cyfold::readU8RW(gScratch, s1 + i * 4u + 0u);
            uint b3 = cyfold::readU8RW(gScratch, s1 + i * 4u + 1u);
            uint b4 = cyfold::readU8RW(gScratch, s1 + i * 4u + 2u);
            uint b5 = cyfold::readU8RW(gScratch, s1 + i * 4u + 3u);
            uint b6 = cyfold::readU8RW(gScratch, s2 + i * 4u + 0u);
            uint b7 = cyfold::readU8RW(gScratch, s2 + i * 4u + 1u);
            uint b8 = cyfold::readU8RW(gScratch, s2 + i * 4u + 2u);
            uint b9 = cyfold::readU8RW(gScratch, s2 + i * 4u + 3u);
            uint b10 = cyfold::readU8RW(gScratch, s3 + i * 6u + 0u);
            uint b11 = cyfold::readU8RW(gScratch, s3 + i * 6u + 1u);
            uint b12 = cyfold::readU8RW(gScratch, s3 + i * 6u + 2u);
            uint b13 = cyfold::readU8RW(gScratch, s3 + i * 6u + 3u);
            uint b14 = cyfold::readU8RW(gScratch, s3 + i * 6u + 4u);
            uint b15 = cyfold::readU8RW(gScratch, s3 + i * 6u + 5u);

            gOutput.Store(dstBase + i * 16u + 0u, pack4Bytes(b0, b1, b2, b3));
            gOutput.Store(dstBase + i * 16u + 4u, pack4Bytes(b4, b5, b6, b7));
            gOutput.Store(dstBase + i * 16u + 8u, pack4Bytes(b8, b9, b10, b11));
            gOutput.Store(dstBase + i * 16u + 12u, pack4Bytes(b12, b13, b14, b15));
        }
    } else if (fmt == cyfold::gpu::kTexFmtASTC) {
        uint s0 = stage;
        uint s1 = stage + k * 4u;
        uint s2 = stage + k * 10u;
        for (uint i = tid; i < k; i += kGroupThreads) {
            uint w0 = cyfold::readU32RW(gScratch, s0 + i * 4u);
            uint b4 = cyfold::readU8RW(gScratch, s1 + i * 6u + 0u);
            uint b5 = cyfold::readU8RW(gScratch, s1 + i * 6u + 1u);
            uint b6 = cyfold::readU8RW(gScratch, s1 + i * 6u + 2u);
            uint b7 = cyfold::readU8RW(gScratch, s1 + i * 6u + 3u);
            uint b8 = cyfold::readU8RW(gScratch, s1 + i * 6u + 4u);
            uint b9 = cyfold::readU8RW(gScratch, s1 + i * 6u + 5u);
            uint b10 = cyfold::readU8RW(gScratch, s2 + i * 6u + 0u);
            uint b11 = cyfold::readU8RW(gScratch, s2 + i * 6u + 1u);
            uint b12 = cyfold::readU8RW(gScratch, s2 + i * 6u + 2u);
            uint b13 = cyfold::readU8RW(gScratch, s2 + i * 6u + 3u);
            uint b14 = cyfold::readU8RW(gScratch, s2 + i * 6u + 4u);
            uint b15 = cyfold::readU8RW(gScratch, s2 + i * 6u + 5u);

            gOutput.Store(dstBase + i * 16u + 0u, w0);
            gOutput.Store(dstBase + i * 16u + 4u, pack4Bytes(b4, b5, b6, b7));
            gOutput.Store(dstBase + i * 16u + 8u, pack4Bytes(b8, b9, b10, b11));
            gOutput.Store(dstBase + i * 16u + 12u, pack4Bytes(b12, b13, b14, b15));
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
