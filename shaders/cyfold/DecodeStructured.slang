// CyFold GPU Compute Decoder — Structured Profile (Inner Decode + ByteUnshuffle + BitPackRle + UnDeltaZigZag)
// Owns Structured blocks. Uses the shared 32-lane rANS32/Balanced decoder (CyFoldShared) + parallel
// ByteUnshuffle + pure 32-bit arithmetic (no shaderInt64 required).

import CyFoldShared;

[[vk::binding(0, 0)]] ByteAddressBuffer gCompressed;
[[vk::binding(1, 0)]] RWByteAddressBuffer gOutput;
[[vk::binding(2, 0)]] RWByteAddressBuffer gScratch;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gErrorFlags;

[[vk::push_constant]] cyfold::gpu::DispatchDesc gDispatch;

// Compiled twice: classic layout (default) and, with -DCYFOLD_PARALLEL_LAYOUT, as the parallel-layout
// shader (DecodeParallelStructured.slang): 128 threads, inner Fast / Balanced payloads decoded by the
// parallel LZ engine, scratch slots sized from the push constants. The inverse filters are identical.
#if defined(CYFOLD_PARALLEL_LAYOUT)
#include "ParallelLzEngine.slang"
static const uint kGroupThreads = kThreads;
#define CYFOLD_GROUP_THREADS 128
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

// Parallel 32-lane ByteUnshuffle: srcBuf[srcBase..] -> dstBuf[dstBase..]. Uniform control flow required.
void parallelByteUnshuffle(
    RWByteAddressBuffer srcBuf,
    uint srcBase,
    RWByteAddressBuffer dstBuf,
    uint dstBase,
    uint byteSize,
    uint stride,
    uint tid) {
    uint count = byteSize / stride;
    uint aligned = count * stride;
    uint wordCount = (byteSize + 3u) >> 2u;

    for (uint w = tid; w < wordCount; w += kGroupThreads) {
        uint outWord = 0u;
        uint baseByte = w * 4u;
        for (uint k = 0u; k < 4u; ++k) {
            uint pos = baseByte + k;
            if (pos >= byteSize) {
                break;
            }
            uint b = 0u;
            if (pos < aligned) {
                uint elemIdx = pos / stride;
                uint plane = pos - elemIdx * stride;
                b = cyfold::readU8RW(srcBuf, srcBase + plane * count + elemIdx);
            } else {
                b = cyfold::readU8RW(srcBuf, srcBase + pos);
            }
            outWord |= (b << (k * 8u));
        }
        dstBuf.Store(dstBase + w * 4u, outWord);
    }
    cyfold::syncStorage(); // dst words are read by other lanes / lane 0 afterwards
}

// Lane 0 BitPackRle decode: srcBuf[srcBase..srcBase+srcSize) -> dstBuf[dstBase..dstBase+dstSize).
uint decodeBitPackRleLane0(
    RWByteAddressBuffer srcBuf,
    uint srcBase,
    uint srcSize,
    uint stride,
    RWByteAddressBuffer dstBuf,
    uint dstBase,
    uint dstSize) {
    uint elemCount = dstSize / stride;
    uint tailBytes = dstSize - elemCount * stride;
    uint maxBw = stride * 8u;

    cyfold::WordStreamWriter writer = cyfold::WordStreamWriter(dstBase);
    uint inPos = 0u;
    uint idx = 0u;

    while (idx < elemCount) {
        if (inPos >= srcSize) return 401u;
        uint ctrl = cyfold::readU8RW(srcBuf, srcBase + inPos);
        inPos += 1u;
        uint groupLen = min(32u, elemCount - idx);

        if (ctrl == 0x80u) {
            if (inPos + stride > srcSize) return 402u;
            uint val = (stride == 2u) ? cyfold::readU16RW(srcBuf, srcBase + inPos)
                                      : cyfold::readU32RW(srcBuf, srcBase + inPos);
            inPos += stride;
            for (uint g = 0u; g < groupLen; ++g) {
                writer.writeByte(dstBuf, val & 0xFFu);
                writer.writeByte(dstBuf, (val >> 8u) & 0xFFu);
                if (stride == 4u) {
                    writer.writeByte(dstBuf, (val >> 16u) & 0xFFu);
                    writer.writeByte(dstBuf, (val >> 24u) & 0xFFu);
                }
            }
        } else {
            uint bw = ctrl;
            if (bw > maxBw) return 403u;
            uint packedBytes = (groupLen * bw + 7u) >> 3u;
            if (inPos + packedBytes > srcSize) return 404u;

            uint readEnd = inPos + packedBytes;
            // Pure 32-bit bit reader (handles bw up to 32 without 64-bit integers!)
            uint bitPos = 0u;
            for (uint g = 0u; g < groupLen; ++g) {
                uint val = 0u;
                for (uint b = 0u; b < bw; ++b) {
                    uint absBit = bitPos + b;
                    uint byteVal = cyfold::readU8RW(srcBuf, srcBase + inPos + (absBit >> 3u));
                    uint bitVal = (byteVal >> (absBit & 7u)) & 1u;
                    val |= (bitVal << b);
                }
                bitPos += bw;
                writer.writeByte(dstBuf, val & 0xFFu);
                writer.writeByte(dstBuf, (val >> 8u) & 0xFFu);
                if (stride == 4u) {
                    writer.writeByte(dstBuf, (val >> 16u) & 0xFFu);
                    writer.writeByte(dstBuf, (val >> 24u) & 0xFFu);
                }
            }
            inPos = readEnd;
        }
        idx += groupLen;
    }

    if (inPos + tailBytes != srcSize) return 405u;
    for (uint k = 0u; k < tailBytes; ++k) {
        writer.writeByte(dstBuf, cyfold::readU8RW(srcBuf, srcBase + inPos + k));
    }
    writer.flush(dstBuf);
    return (writer.pos == dstSize) ? 0u : 406u;
}

// Lane 0 DeltaZigZag decode (supports stride 2, 4, 8, 16 using pure 32-bit arithmetic).
void decodeDeltaZigZagLane0(
    RWByteAddressBuffer srcBuf,
    uint srcBase,
    RWByteAddressBuffer dstBuf,
    uint dstBase,
    uint byteSize,
    uint stride) {
    uint count = byteSize / stride;
    uint aligned = count * stride;
    cyfold::WordStreamWriter writer = cyfold::WordStreamWriter(dstBase);

    if (stride == 2u) {
        uint acc = 0u;
        for (uint i = 0u; i < count; ++i) {
            uint z = cyfold::readU16RW(srcBuf, srcBase + i * 2u);
            uint diff = ((z >> 1u) ^ ((z & 1u) != 0u ? 0xFFFFu : 0u)) & 0xFFFFu;
            acc = (acc + diff) & 0xFFFFu;
            writer.writeByte(dstBuf, acc & 0xFFu);
            writer.writeByte(dstBuf, (acc >> 8u) & 0xFFu);
        }
    } else if (stride == 4u) {
        uint acc = 0u;
        for (uint i = 0u; i < count; ++i) {
            uint z = cyfold::readU32RW(srcBuf, srcBase + i * 4u);
            uint diff = (z >> 1u) ^ ((z & 1u) != 0u ? 0xFFFFFFFFu : 0u);
            acc += diff;
            dstBuf.Store(dstBase + i * 4u, acc);
        }
        writer.pos = aligned;
    } else if (stride == 8u) {
        uint accLo = 0u;
        uint accHi = 0u;
        for (uint i = 0u; i < count; ++i) {
            uint zLo = cyfold::readU32RW(srcBuf, srcBase + i * 8u);
            uint zHi = cyfold::readU32RW(srcBuf, srcBase + i * 8u + 4u);
            uint mask = ((zLo & 1u) != 0u) ? 0xFFFFFFFFu : 0u;
            uint diffLo = ((zLo >> 1u) | (zHi << 31u)) ^ mask;
            uint diffHi = (zHi >> 1u) ^ mask;
            uint newLo = accLo + diffLo;
            uint carry = (newLo < accLo) ? 1u : 0u;
            accHi = accHi + diffHi + carry;
            accLo = newLo;
            dstBuf.Store(dstBase + i * 8u, accLo);
            dstBuf.Store(dstBase + i * 8u + 4u, accHi);
        }
        writer.pos = aligned;
    } else if (stride == 16u) {
        uint acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        for (uint i = 0u; i < count; ++i) {
            uint base = srcBase + i * 16u;
            uint z0 = cyfold::readU32RW(srcBuf, base + 0u);
            uint z1 = cyfold::readU32RW(srcBuf, base + 4u);
            uint z2 = cyfold::readU32RW(srcBuf, base + 8u);
            uint z3 = cyfold::readU32RW(srcBuf, base + 12u);
            acc0 += (z0 >> 1u) ^ ((z0 & 1u) != 0u ? 0xFFFFFFFFu : 0u);
            acc1 += (z1 >> 1u) ^ ((z1 & 1u) != 0u ? 0xFFFFFFFFu : 0u);
            acc2 += (z2 >> 1u) ^ ((z2 & 1u) != 0u ? 0xFFFFFFFFu : 0u);
            acc3 += (z3 >> 1u) ^ ((z3 & 1u) != 0u ? 0xFFFFFFFFu : 0u);
            dstBuf.Store(dstBase + i * 16u + 0u, acc0);
            dstBuf.Store(dstBase + i * 16u + 4u, acc1);
            dstBuf.Store(dstBase + i * 16u + 8u, acc2);
            dstBuf.Store(dstBase + i * 16u + 12u, acc3);
        }
        writer.pos = aligned;
    }

    if (aligned < byteSize) {
        for (uint k = aligned; k < byteSize; ++k) {
            writer.writeByte(dstBuf, cyfold::readU8RW(srcBuf, srcBase + k));
        }
        writer.flush(dstBuf);
    } else if (stride == 2u) {
        writer.flush(dstBuf);
    }
}

[shader("compute")]
[numthreads(CYFOLD_GROUP_THREADS, 1, 1)]
#if defined(CYFOLD_PARALLEL_LAYOUT)
void csDecodeParallelStructured(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
#else
void csDecodeStructured(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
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
    if (!cyfold::shaderOwnsMode(cyfold::kShaderIdParallelStructured, mode)) return; // routed to another shader
    err = validateParallelBlockRanges(gDispatch, desc);
    uint scratchBase = 0u;
    uint slotBytes = 0u;
    if (err == 0u) {
        err = resolveParallelScratch(groupId.x, gDispatch.scratchStrideBytes, cyfold::bufferBytesRW(gScratch),
                                     scratchBase, slotBytes);
    }
    uint stage = scratchBase + 4u * slotBytes;
#else
    if (!cyfold::shaderOwnsMode(cyfold::kShaderIdStructured, mode)) return; // routed to another shader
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
        if (tid == 0u) gErrorFlags[blockIdx] = 5u;
        return;
    }

    uint hdrOff = desc.compressedOffsetLo;
    uint filterMask = cyfold::readU32Unaligned(gCompressed, hdrOff + 0u);
    uint stride = cyfold::readU32Unaligned(gCompressed, hdrOff + 4u);
    uint innerMode = cyfold::readU32Unaligned(gCompressed, hdrOff + 8u);
    uint filteredSize = cyfold::readU32Unaligned(gCompressed, hdrOff + 12u);

    uint innerOff = hdrOff + 16u;
    uint innerSize = desc.compressedSize - 16u;
    uint outSize = desc.uncompressedSize;
    uint dstBase = desc.uncompressedOffsetLo;

    // Header validation mirrors decodeStructuredBlock (src/codec/StructuredCodec.cpp).
    bool validStride = (stride == 2u || stride == 4u || stride == 8u || stride == 16u);
    if ((filterMask & ~0x07u) != 0u || !validStride) {
        err = 412u;
    } else if (filteredSize > slotBytes) {
        err = 413u; // also bounds every scratch slot access below (classic: slotBytes == kMaxFilteredBytes)
    } else if ((filterMask & cyfold::gpu::kStructuredFilterBitPackRle) == 0u && filteredSize != outSize) {
        err = 414u;
    } else if (innerMode == cyfold::gpu::kBlockModeStoredRaw && innerSize != filteredSize) {
        err = 415u;
    } else if (innerMode != cyfold::gpu::kBlockModeStoredRaw && innerMode != cyfold::gpu::kBlockModeFast &&
               innerMode != cyfold::gpu::kBlockModeBalanced) {
        err = 411u;
    }
    if (err != 0u) {
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    // Step 1: inner decode into the scratch staging slot (never into gOutput: filteredSize may exceed
    // uncompressedSize when BitPackRle expanded the data).
#if defined(CYFOLD_PARALLEL_LAYOUT)
    if (innerMode == cyfold::gpu::kBlockModeStoredRaw) {
        copyRawCompressedToDst(true, innerOff, stage, filteredSize, tid);
        workgroupStorageBarrier();
    } else if (innerMode == cyfold::gpu::kBlockModeFast) {
        err = decodeParallelFastPayload(innerOff, innerSize, true, stage, filteredSize, tid);
    } else {
        err = decodeParallelBalancedPayload(innerOff, innerSize, scratchBase, slotBytes, true, stage, filteredSize, tid);
    }
#else
    if (innerMode == cyfold::gpu::kBlockModeStoredRaw) {
        cyfold::copyRawFromCompressed(gCompressed, innerOff, gScratch, stage, filteredSize, tid);
        cyfold::syncStorage();
    } else if (innerMode == cyfold::gpu::kBlockModeFast) {
        uint r = 0u;
        if (tid == 0u) {
            r = cyfold::decodeFastPayload(gCompressed, innerOff, innerSize, gScratch, stage, filteredSize);
        }
        err = cyfold::shareLane0Result(tid, r);
    } else {
        err = cyfold::decodeBalancedPayload(
            gCompressed, innerOff, innerSize, gScratch, scratchBase, gScratch, stage, filteredSize, tid);
    }
#endif
    if (err != 0u) {
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    // Inverse filters ping-pong between the staging slot and slot 0 (rANS slots are free now).
    uint curOff = stage;
    uint altOff = scratchBase; // slot 0 (classic: kScratchSlotLit == 0)
    uint curSize = filteredSize;

    // Inverse Step A: ByteUnshuffle
    if ((filterMask & cyfold::gpu::kStructuredFilterByteShuffle) != 0u) {
        parallelByteUnshuffle(gScratch, curOff, gScratch, altOff, curSize, stride, tid);
        uint tmp = curOff; curOff = altOff; altOff = tmp;
    }

    // Inverse Step B: BitPackRle (only applied for stride 2 / 4, as on the CPU)
    if ((filterMask & cyfold::gpu::kStructuredFilterBitPackRle) != 0u && (stride == 2u || stride == 4u)) {
        uint r = 0u;
        if (tid == 0u) {
            r = decodeBitPackRleLane0(gScratch, curOff, curSize, stride, gScratch, altOff, outSize);
        }
        err = cyfold::shareLane0Result(tid, r);
        if (err != 0u) {
            if (tid == 0u) gErrorFlags[blockIdx] = err;
            return;
        }
        uint tmp = curOff; curOff = altOff; altOff = tmp;
        curSize = outSize;
    }

    if (curSize != outSize) {
        if (tid == 0u) gErrorFlags[blockIdx] = 416u;
        return;
    }

    // Inverse Step C: DeltaZigZag -> directly into gOutput
    if ((filterMask & cyfold::gpu::kStructuredFilterDeltaZigZag) != 0u) {
        if (tid == 0u) {
            decodeDeltaZigZagLane0(gScratch, curOff, gOutput, dstBase, outSize, stride);
        }
    } else {
        copyStageToOutput(curOff, dstBase, outSize, tid);
    }

    if (tid == 0u) gErrorFlags[blockIdx] = 0u;
}
