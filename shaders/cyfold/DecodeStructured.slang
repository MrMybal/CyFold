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

#if defined(CYFOLD_PARALLEL_LAYOUT)
// ---------------------------------------------------------------------------------------------
// Workgroup-parallel inverse filters of the parallel layout (bit-exact with the CPU decoders
// bitPackRleDecode / deltaZigZagDecode, and with the lane-0 classic versions above).
// Their scratch lives in the engine's groupshared pool (free once the inner LZ decode is done).
// ---------------------------------------------------------------------------------------------
static const uint kBprWindowWords = 1024u;            // staged control-byte window (4 KiB)
static const uint kBprBatch = 1024u;                  // groups located per walk / unpack round
static const uint kBprPoolWindow = 0u;
static const uint kBprPoolBatch = kBprWindowWords;    // group record: ctrl position | ctrl << 24
groupshared uint s_bprPos;     // input cursor (position of the next control byte)
groupshared uint s_bprGroup;   // groups located so far
groupshared uint s_bprCount;   // groups located in the current batch
groupshared uint s_bprErr;
groupshared uint s_bprLastRec; // record of the last located group

// `bw` bits at bit position `bitPos` of the scratch region starting at `base` (4-byte aligned).
// Only touches words that hold at least one of those bits.
uint bprBits(uint base, uint bitPos, uint bw) {
    if (bw == 0u) return 0u;
    uint wi = bitPos >> 5u;
    uint sh = bitPos & 31u;
    uint v = gScratch.Load(base + wi * 4u) >> sh;
    if (sh + bw > 32u) v |= gScratch.Load(base + wi * 4u + 4u) << (32u - sh);
    return bw == 32u ? v : (v & ((1u << bw) - 1u));
}

// Element e (0..31) of the group whose control byte is at srcBase + rec & 0xFFFFFF.
uint bprElement(uint srcBase, uint rec, uint e, uint stride) {
    uint start = rec & 0xFFFFFFu;
    uint ctrl = rec >> 24u;
    uint data = start + 1u;
    if (ctrl == 0x80u) {
        return (stride == 2u) ? cyfold::readU16RW(gScratch, srcBase + data) : cyfold::readU32RW(gScratch, srcBase + data);
    }
    // Packed bits start at byte `data`; srcBase is 4-byte aligned.
    return bprBits(srcBase + (data & ~3u), (data & 3u) * 8u + e * ctrl, ctrl);
}

// BitPackRle decode gScratch[srcBase .. + srcSize) -> gScratch[dstBase .. + dstSize), stride 2 / 4.
// Thread 0 locates the groups (each group's size follows from its control byte) from a groupshared
// window, then the whole workgroup unpacks them, one output word per item. Same rejections as the CPU.
// Uniform control flow; returns the same status in every thread.
uint decodeBitPackRleParallel(uint srcBase, uint srcSize, uint stride, uint dstBase, uint dstSize, uint tid) {
    uint elemCount = dstSize / stride;
    uint tailBytes = dstSize - elemCount * stride;
    uint maxBw = stride * 8u;
    uint groups = (elemCount + 31u) >> 5u;
    uint perWord = 4u / stride;                 // elements per output word
    uint wordsPerGroup = 32u / perWord;
    if (tid == 0u) {
        s_bprPos = 0u;
        s_bprGroup = 0u;
        s_bprErr = 0u;
        s_bprLastRec = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint groupBase = 0u;
    // Each batch locates >= 1 group or stops with an error, so groups + 1 batches always suffice.
    for (uint batchGuard = 0u; batchGuard <= groups; ++batchGuard) {
        if (s_bprErr != 0u || s_bprGroup >= groups) break;
        if (tid == 0u) s_bprCount = 0u;
        GroupMemoryBarrierWithGroupSync();

        // ---- Locate up to kBprBatch groups, staging 4 KiB windows of the input as needed.
        for (uint winGuard = 0u; winGuard <= kBprBatch; ++winGuard) {
            uint winStart = s_bprPos & ~3u;
            for (uint i = tid; i < kBprWindowWords; i += kThreads) {
                uint off = winStart + i * 4u;
                s_pool[kBprPoolWindow + i] = (off < srcSize) ? gScratch.Load(srcBase + off) : 0u;
            }
            GroupMemoryBarrierWithGroupSync();
            if (tid == 0u) {
                uint pos = s_bprPos;
                uint g = s_bprGroup;
                uint cnt = s_bprCount;
                uint err = 0u;
                while (cnt < kBprBatch && g < groups) {
                    if (pos >= srcSize) { err = 401u; break; }
                    if (pos - winStart >= kBprWindowWords * 4u) break; // next window
                    uint rel = pos - winStart;
                    uint ctrl = (s_pool[kBprPoolWindow + (rel >> 2u)] >> ((rel & 3u) * 8u)) & 0xFFu;
                    uint groupLen = min(32u, elemCount - g * 32u);
                    uint size = 0u;
                    if (ctrl == 0x80u) {
                        if (stride > srcSize - pos - 1u) { err = 402u; break; }
                        size = 1u + stride;
                    } else {
                        if (ctrl > maxBw) { err = 403u; break; }
                        uint packed = (groupLen * ctrl + 7u) >> 3u;
                        if (packed > srcSize - pos - 1u) { err = 404u; break; }
                        size = 1u + packed;
                    }
                    uint rec = pos | (ctrl << 24u); // pos < srcSize <= 2^18 + 4096 < 2^24
                    s_pool[kBprPoolBatch + cnt] = rec;
                    s_bprLastRec = rec;
                    cnt += 1u;
                    g += 1u;
                    pos += size;
                }
                s_bprPos = pos;
                s_bprGroup = g;
                s_bprCount = cnt;
                s_bprErr = err;
            }
            GroupMemoryBarrierWithGroupSync();
            if (s_bprErr != 0u || s_bprCount >= kBprBatch || s_bprGroup >= groups) break;
        }
        uint count = s_bprCount;
        if (s_bprErr != 0u) break;

        // ---- Unpack: one output word per item (stride 2: two elements, stride 4: one).
        uint items = count * wordsPerGroup;
        for (uint item = tid; item < items; item += kThreads) {
            uint j = item / wordsPerGroup;
            uint wi = item - j * wordsPerGroup;
            uint grp = groupBase + j;
            uint groupLen = min(32u, elemCount - grp * 32u);
            uint e0 = wi * perWord;
            if (e0 + perWord > groupLen) continue; // incomplete word: written by the tail fix-up
            uint rec = s_pool[kBprPoolBatch + j];
            uint outWord = grp * wordsPerGroup + wi;
            uint v0 = bprElement(srcBase, rec, e0, stride);
            if (stride == 2u) {
                uint v1 = bprElement(srcBase, rec, e0 + 1u, stride);
                gScratch.Store(dstBase + outWord * 4u, (v0 & 0xFFFFu) | (v1 << 16u));
            } else {
                gScratch.Store(dstBase + outWord * 4u, v0);
            }
        }
        groupBase += count;
        GroupMemoryBarrierWithGroupSync(); // the batch records are rewritten by the next walk
    }

    // ---- End checks and the last incomplete word (odd final element for stride 2, tail bytes).
    uint r = s_bprErr;
    if (tid == 0u && r == 0u) {
        uint pos = s_bprPos;
        if (s_bprGroup != groups || pos + tailBytes != srcSize) { // pos <= srcSize
            r = 405u;
        } else {
            uint fullBytes = elemCount * stride;
            uint firstPartial = (stride == 2u && (elemCount & 1u) != 0u) ? fullBytes - 2u : fullBytes;
            if (firstPartial < dstSize) {
                // firstPartial is 4-byte aligned; the bytes of [firstPartial, dstSize) are an odd final
                // stride-2 element followed by tail bytes copied from the input.
                uint word = 0u;
                uint nb = 0u;
                if (firstPartial != fullBytes) {
                    word = bprElement(srcBase, s_bprLastRec, (elemCount - 1u) & 31u, stride) & 0xFFFFu;
                    nb = 2u;
                }
                for (uint k = 0u; k < tailBytes; ++k) {
                    if (nb == 4u) {
                        gScratch.Store(dstBase + firstPartial, word);
                        firstPartial += 4u;
                        word = 0u;
                        nb = 0u;
                    }
                    word |= cyfold::readU8RW(gScratch, srcBase + pos + k) << (nb * 8u);
                    nb += 1u;
                }
                gScratch.Store(dstBase + firstPartial, word);
            }
        }
    }
    return cyfold::shareLane0Result(tid, r); // also publishes the output words
}

// Adds two per-thread delta sums with the element width of `stride` (2: u16, 4: u32, 8: u64 as
// (lo, hi), 16: four independent u32 lanes).
uint4 deltaAdd(uint4 a, uint4 b, uint stride) {
    if (stride == 2u) return uint4((a.x + b.x) & 0xFFFFu, 0u, 0u, 0u);
    if (stride == 4u) return uint4(a.x + b.x, 0u, 0u, 0u);
    if (stride == 8u) {
        uint lo = a.x + b.x;
        uint carry = lo < a.x ? 1u : 0u;
        return uint4(lo, a.y + b.y + carry, 0u, 0u);
    }
    return a + b;
}

// ZigZag-decoded delta of element e of gScratch[srcBase..).
uint4 deltaOf(uint srcBase, uint e, uint stride) {
    if (stride == 2u) {
        uint z = cyfold::readU16RW(gScratch, srcBase + e * 2u);
        return uint4(((z >> 1u) ^ ((z & 1u) != 0u ? 0xFFFFu : 0u)) & 0xFFFFu, 0u, 0u, 0u);
    }
    if (stride == 4u) {
        uint z = gScratch.Load(srcBase + e * 4u);
        return uint4((z >> 1u) ^ ((z & 1u) != 0u ? 0xFFFFFFFFu : 0u), 0u, 0u, 0u);
    }
    if (stride == 8u) {
        uint zLo = gScratch.Load(srcBase + e * 8u);
        uint zHi = gScratch.Load(srcBase + e * 8u + 4u);
        uint mask = ((zLo & 1u) != 0u) ? 0xFFFFFFFFu : 0u;
        return uint4(((zLo >> 1u) | (zHi << 31u)) ^ mask, (zHi >> 1u) ^ mask, 0u, 0u);
    }
    uint4 z = uint4(gScratch.Load(srcBase + e * 16u), gScratch.Load(srcBase + e * 16u + 4u),
                    gScratch.Load(srcBase + e * 16u + 8u), gScratch.Load(srcBase + e * 16u + 12u));
    uint4 m = uint4((z.x & 1u) != 0u ? 0xFFFFFFFFu : 0u, (z.y & 1u) != 0u ? 0xFFFFFFFFu : 0u,
                    (z.z & 1u) != 0u ? 0xFFFFFFFFu : 0u, (z.w & 1u) != 0u ? 0xFFFFFFFFu : 0u);
    return (z >> 1u) ^ m;
}

void deltaStore(uint dstBase, uint e, uint4 acc, uint stride) {
    if (stride == 4u) {
        gOutput.Store(dstBase + e * 4u, acc.x);
    } else if (stride == 8u) {
        gOutput.Store(dstBase + e * 8u, acc.x);
        gOutput.Store(dstBase + e * 8u + 4u, acc.y);
    } else if (stride == 16u) {
        gOutput.Store(dstBase + e * 16u, acc.x);
        gOutput.Store(dstBase + e * 16u + 4u, acc.y);
        gOutput.Store(dstBase + e * 16u + 8u, acc.z);
        gOutput.Store(dstBase + e * 16u + 12u, acc.w);
    }
}

// DeltaZigZag decode gScratch[srcBase .. + byteSize) -> gOutput[dstBase ..): a prefix sum per element
// lane. Each thread sums a contiguous range of elements, a workgroup scan gives every range its start
// value (with 64-bit carry for stride 8), and each thread rewrites its range. Uniform control flow.
void decodeDeltaZigZagParallel(uint srcBase, uint dstBase, uint byteSize, uint stride, uint tid) {
    uint count = byteSize / stride;
    uint aligned = count * stride;
    uint per = (stride == 2u) ? 2u : 1u;           // elements per unit (stride 2: one output word)
    uint units = count / per;
    uint unitsPerThread = (units + kThreads - 1u) / kThreads;
    uint u0 = min(units, tid * unitsPerThread);
    uint u1 = min(units, u0 + unitsPerThread);

    uint4 sum = uint4(0u, 0u, 0u, 0u);
    for (uint u = u0; u < u1; ++u) {
        for (uint k = 0u; k < per; ++k) sum = deltaAdd(sum, deltaOf(srcBase, u * per + k, stride), stride);
    }

    // Inclusive Hillis-Steele scan of the per-thread sums (pool: 4 words per thread).
    for (uint c = 0u; c < 4u; ++c) s_pool[tid * 4u + c] = sum[c];
    GroupMemoryBarrierWithGroupSync();
    uint4 incl = sum;
    for (uint d = 1u; d < kThreads; d <<= 1u) {
        uint4 o = uint4(0u, 0u, 0u, 0u);
        if (tid >= d) {
            uint b = (tid - d) * 4u;
            o = uint4(s_pool[b], s_pool[b + 1u], s_pool[b + 2u], s_pool[b + 3u]);
        }
        GroupMemoryBarrierWithGroupSync();
        if (tid >= d) incl = deltaAdd(o, incl, stride);
        for (uint c = 0u; c < 4u; ++c) s_pool[tid * 4u + c] = incl[c];
        GroupMemoryBarrierWithGroupSync();
    }
    uint4 acc = uint4(0u, 0u, 0u, 0u);
    if (tid > 0u) {
        uint b = (tid - 1u) * 4u;
        acc = uint4(s_pool[b], s_pool[b + 1u], s_pool[b + 2u], s_pool[b + 3u]);
    }
    uint lb = (kThreads - 1u) * 4u;
    uint4 total = uint4(s_pool[lb], s_pool[lb + 1u], s_pool[lb + 2u], s_pool[lb + 3u]);

    for (uint u = u0; u < u1; ++u) {
        if (stride == 2u) {
            uint4 a0 = deltaAdd(acc, deltaOf(srcBase, u * 2u, stride), stride);
            acc = deltaAdd(a0, deltaOf(srcBase, u * 2u + 1u, stride), stride);
            gOutput.Store(dstBase + u * 4u, a0.x | (acc.x << 16u));
        } else {
            acc = deltaAdd(acc, deltaOf(srcBase, u, stride), stride);
            deltaStore(dstBase, u, acc, stride);
        }
    }

    // Last incomplete word(s): odd final stride-2 element, then tail bytes copied verbatim.
    if (tid == 0u) {
        uint firstPartial = (stride == 2u && (count & 1u) != 0u) ? aligned - 2u : aligned;
        if (firstPartial < byteSize) {
            uint word = 0u;
            uint b = 0u;
            if (firstPartial != aligned) {
                word = deltaAdd(total, deltaOf(srcBase, count - 1u, stride), stride).x & 0xFFFFu;
                b = 2u;
            }
            for (uint p = aligned; p < byteSize; ++p) {
                if (b == 4u) {
                    gOutput.Store(dstBase + firstPartial, word);
                    firstPartial += 4u;
                    word = 0u;
                    b = 0u;
                }
                word |= cyfold::readU8RW(gScratch, srcBase + p) << (b * 8u);
                b += 1u;
            }
            gOutput.Store(dstBase + firstPartial, word);
        }
    }
}
#endif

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
#if defined(CYFOLD_PARALLEL_LAYOUT)
        err = decodeBitPackRleParallel(curOff, curSize, stride, altOff, outSize, tid);
#else
        uint r = 0u;
        if (tid == 0u) {
            r = decodeBitPackRleLane0(gScratch, curOff, curSize, stride, gScratch, altOff, outSize);
        }
        err = cyfold::shareLane0Result(tid, r);
#endif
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
#if defined(CYFOLD_PARALLEL_LAYOUT)
        decodeDeltaZigZagParallel(curOff, dstBase, outSize, stride, tid);
#else
        if (tid == 0u) {
            decodeDeltaZigZagLane0(gScratch, curOff, gOutput, dstBase, outSize, stride);
        }
#endif
    } else {
        copyStageToOutput(curOff, dstBase, outSize, tid);
    }

    if (tid == 0u) gErrorFlags[blockIdx] = 0u;
}
