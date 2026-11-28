// CyFold shared Slang module: imports C++20 <-> Slang shared binary descriptors and byte utilities,
// plus the hardened per-block prologue, scratch layout and the 32-lane rANS32 / Balanced LZ77 decoder
// shared by DecodeRans32, DecodeStructured and DecodeTexture.
//
// Security contract (mirrors the CPU decoder, see src/codec/*.cpp):
//  * every size / offset read from the frame is untrusted; all bounds checks are written in the
//    overflow-safe form `a > limit || b > limit - a`;
//  * the shaders only handle 32-bit offsets (Hi words must be 0) and 4-byte aligned output offsets;
//  * every barrier is reached in workgroup-uniform control flow (all early-outs depend only on
//    values every lane reads identically from the frame or push constants);
//  * storage buffers (gScratch / gOutput) exchanged between lanes are synchronised with
//    AllMemoryBarrierWithGroupSync (UniformMemory semantics), groupshared-only exchanges with
//    GroupMemoryBarrierWithGroupSync.
module CyFoldShared;

#include "GpuCommon.h"
#include "GpuFrameDesc.h"

namespace cyfold {

// ---------------------------------------------------------------------------------------------
// Constants shared with the host (mirrored in include/cyfold/gpu/GpuDispatchDesc.h).
// ---------------------------------------------------------------------------------------------
public static const uint kMaxBlockBytes = 65536u;            // kMaxBlockSize
public static const uint kMaxFilteredBytes = 69632u;         // kMaxBlockSize + 4096 (StructuredCodec limit)
public static const uint kScratchSlotBytes = 69632u;         // one slot holds any symbol stream / staged block
public static const uint kScratchSlotLit = 0u;
public static const uint kScratchSlotLitLen = 69632u;
public static const uint kScratchSlotMatchLen = 139264u;
public static const uint kScratchSlotOffCode = 208896u;
public static const uint kScratchSlotStage = 278528u;        // inner-codec output for Structured / Texture
public static const uint kScratchBytesPerBlock = 348160u;    // 5 slots
public static const uint kErrNotDecoded = 0xFFFFFFFFu;       // host clear value of gErrorFlags

public static const uint kShaderIdFast = 0u;
public static const uint kShaderIdRans32 = 1u;
public static const uint kShaderIdStructured = 2u;
public static const uint kShaderIdTexture = 3u;
// Parallel-layout frames (container version 2) use their own shaders (docs/ParallelLayout.md).
public static const uint kShaderIdParallelFast = 4u;       // StoredRaw + Fast
public static const uint kShaderIdParallelBalanced = 5u;
public static const uint kShaderIdParallelStructured = 6u;
public static const uint kShaderIdParallelTexture = 7u;

// Block-mode routing: each block is decoded by exactly one shader (the host plans one or more
// dispatches per shader). Workgroups whose block is owned by another shader exit without writing.
public bool shaderOwnsMode(uint shaderId, uint mode) {
    if (shaderId == kShaderIdFast) {
        return mode == cyfold::gpu::kBlockModeStoredRaw || mode == cyfold::gpu::kBlockModeFast;
    }
    if (shaderId == kShaderIdRans32) {
        return mode == cyfold::gpu::kBlockModeBalanced;
    }
    if (shaderId == kShaderIdStructured) {
        return mode == cyfold::gpu::kBlockModeStructured;
    }
    if (shaderId == kShaderIdTexture) {
        return mode == cyfold::gpu::kBlockModeTexture;
    }
    if (shaderId == kShaderIdParallelFast) {
        return mode == cyfold::gpu::kBlockModeStoredRaw || mode == cyfold::gpu::kBlockModeFast;
    }
    if (shaderId == kShaderIdParallelBalanced) {
        return mode == cyfold::gpu::kBlockModeBalanced;
    }
    if (shaderId == kShaderIdParallelStructured) {
        return mode == cyfold::gpu::kBlockModeStructured;
    }
    if (shaderId == kShaderIdParallelTexture) {
        return mode == cyfold::gpu::kBlockModeTexture;
    }
    return false;
}

// ---------------------------------------------------------------------------------------------
// Byte helpers
// ---------------------------------------------------------------------------------------------
public uint alignUp4(uint n) {
    return (n + 3u) & ~3u;
}

public uint bufferBytes(ByteAddressBuffer buf) {
    uint n = 0u;
    buf.GetDimensions(n);
    return n;
}

public uint bufferBytesRW(RWByteAddressBuffer buf) {
    uint n = 0u;
    buf.GetDimensions(n);
    return n;
}

public uint readU8(ByteAddressBuffer buf, uint byteOffset) {
    uint word = buf.Load(byteOffset & ~3u);
    return (word >> ((byteOffset & 3u) * 8u)) & 0xFFu;
}

public uint readU16(ByteAddressBuffer buf, uint byteOffset) {
    uint aligned = byteOffset & ~3u;
    uint shift = (byteOffset & 3u) * 8u;
    uint w0 = buf.Load(aligned);
    if (shift <= 16u) {
        return (w0 >> shift) & 0xFFFFu;
    }
    uint w1 = buf.Load(aligned + 4u);
    return ((w0 >> 24u) & 0xFFu) | ((w1 & 0xFFu) << 8u);
}

public uint readU32Unaligned(ByteAddressBuffer buf, uint byteOffset) {
    uint aligned = byteOffset & ~3u;
    uint rem = byteOffset & 3u;
    uint w0 = buf.Load(aligned);
    if (rem == 0u) {
        return w0;
    }
    uint w1 = buf.Load(aligned + 4u);
    uint shift = rem * 8u;
    return (w0 >> shift) | (w1 << (32u - shift));
}

public uint readU8RW(RWByteAddressBuffer buf, uint byteOffset) {
    uint word = buf.Load(byteOffset & ~3u);
    return (word >> ((byteOffset & 3u) * 8u)) & 0xFFu;
}

public uint readU16RW(RWByteAddressBuffer buf, uint byteOffset) {
    uint aligned = byteOffset & ~3u;
    uint shift = (byteOffset & 3u) * 8u;
    uint w0 = buf.Load(aligned);
    if (shift <= 16u) {
        return (w0 >> shift) & 0xFFFFu;
    }
    uint w1 = buf.Load(aligned + 4u);
    return ((w0 >> 24u) & 0xFFu) | ((w1 & 0xFFu) << 8u);
}

public uint readU32RW(RWByteAddressBuffer buf, uint byteOffset) {
    uint aligned = byteOffset & ~3u;
    uint rem = byteOffset & 3u;
    uint w0 = buf.Load(aligned);
    if (rem == 0u) {
        return w0;
    }
    uint w1 = buf.Load(aligned + 4u);
    uint shift = rem * 8u;
    return (w0 >> shift) | (w1 << (32u - shift));
}

// 4-byte word-cached sequential reader for ByteAddressBuffer (4x fewer VRAM loads).
public struct CachedByteReader {
    public uint cachedAligned;
    public uint cachedWord;

    public __init() {
        cachedAligned = 0xFFFFFFFFu;
        cachedWord = 0u;
    }

    [mutating]
    public uint readByte(ByteAddressBuffer buf, uint byteOffset) {
        uint aligned = byteOffset & ~3u;
        if (aligned != cachedAligned) {
            cachedAligned = aligned;
            cachedWord = buf.Load(aligned);
        }
        return (cachedWord >> ((byteOffset & 3u) * 8u)) & 0xFFu;
    }
};

// 4-byte word-cached sequential reader for RWByteAddressBuffer (4x fewer VRAM loads).
public struct CachedByteReaderRW {
    public uint cachedAligned;
    public uint cachedWord;

    public __init() {
        cachedAligned = 0xFFFFFFFFu;
        cachedWord = 0u;
    }

    [mutating]
    public uint readByte(RWByteAddressBuffer buf, uint byteOffset) {
        uint aligned = byteOffset & ~3u;
        if (aligned != cachedAligned) {
            cachedAligned = aligned;
            cachedWord = buf.Load(aligned);
        }
        return (cachedWord >> ((byteOffset & 3u) * 8u)) & 0xFFu;
    }
};

// ---------------------------------------------------------------------------------------------
// Workgroup synchronisation
// ---------------------------------------------------------------------------------------------
groupshared uint s_sharedErr;

// Storage-buffer + groupshared barrier (writes to gScratch / gOutput become visible to the group).
public void syncStorage() {
    AllMemoryBarrierWithGroupSync();
}

// Broadcasts a value computed by lane 0 to the whole workgroup. The trailing barrier protects the
// shared slot against a WAR race (lane 0 rewriting it before every lane has read it).
// Must be called in workgroup-uniform control flow.
public uint shareLane0Result(uint tid, uint value) {
    if (tid == 0u) {
        s_sharedErr = value;
    }
    AllMemoryBarrierWithGroupSync();
    uint result = s_sharedErr;
    GroupMemoryBarrierWithGroupSync();
    return result;
}

// ---------------------------------------------------------------------------------------------
// Per-block prologue (all checks are uniform across the workgroup)
// ---------------------------------------------------------------------------------------------

// Maps a workgroup to its block index. Returns false when the workgroup has no block to decode
// (or no error slot to report into); the workgroup must then exit without writing anything.
public bool resolveBlockIndex(cyfold::gpu::DispatchDesc dd, uint groupX, uint errorFlagCount, out uint blockIdx) {
    blockIdx = 0u;
    if (dd.firstBlockIndex > dd.blockCount) return false;
    if (groupX >= dd.blockCount - dd.firstBlockIndex) return false;
    blockIdx = dd.firstBlockIndex + groupX;
    return blockIdx < errorFlagCount;
}

// Validates the push constants against the bound buffers and checks that the 32-byte directory
// entry of blockIdx can be loaded with aligned word loads. Returns 0 on success.
public uint checkDirectoryEntry(cyfold::gpu::DispatchDesc dd, uint inputBytes, uint outputBytes, uint blockIdx) {
    if (dd.frameByteSize > inputBytes || dd.outputByteSize > outputBytes) return 10u;
    if ((dd.directoryOffset & 3u) != 0u || dd.directoryOffset > dd.frameByteSize) return 11u;
    uint entries = (dd.frameByteSize - dd.directoryOffset) >> 5u;
    if (blockIdx >= entries) return 11u;
    return 0u;
}

// Checks the .cyfold format version byte (magic1 bits 24..31) of the frame at offset 0 of `frameBuf`:
// a frame routed to a shader of the wrong format version is rejected instead of misparsed.
public uint checkFrameVersion(ByteAddressBuffer frameBuf, uint frameByteSize, uint expectedVersion) {
    if (frameByteSize < 48u) return 16u;
    if ((frameBuf.Load(4u) >> 24u) != expectedVersion) return 16u;
    return 0u;
}

// Validates the block ranges (32-bit only, overflow-safe). Returns 0 on success.
public uint validateBlockRanges(cyfold::gpu::DispatchDesc dd, cyfold::gpu::BlockDesc d) {
    if (d.compressedOffsetHi != 0u || d.uncompressedOffsetHi != 0u) return 12u;
    if (d.compressedSize > dd.frameByteSize || d.compressedOffsetLo > dd.frameByteSize - d.compressedSize) return 1u;
    if (d.uncompressedSize == 0u || d.uncompressedSize > kMaxBlockBytes) return 13u;
    if (d.uncompressedSize > dd.outputByteSize ||
        d.uncompressedOffsetLo > dd.outputByteSize - d.uncompressedSize) return 1u;
    // Word stores would otherwise be truncated to the previous word (and race with the previous block).
    if ((d.uncompressedOffsetLo & 3u) != 0u) return 14u;
    return 0u;
}

// Computes this workgroup's scratch base; guarantees [base, base + kScratchBytesPerBlock) lies inside
// the bound scratch buffer without 32-bit overflow. Returns 0 on success.
public uint resolveScratchBase(uint groupX, uint strideBytes, uint scratchBytes, out uint scratchBase) {
    scratchBase = 0u;
    if (strideBytes < kScratchBytesPerBlock || (strideBytes & 3u) != 0u) return 15u;
    if (groupX >= scratchBytes / strideBytes) return 15u;
    scratchBase = groupX * strideBytes; // (groupX + 1) * stride <= scratchBytes < 2^32
    return 0u;
}

public uint readBlockMode(cyfold::gpu::BlockDesc desc) {
    return desc.blockCodecMode & 0xFFu;
}

// Directory loads; callers must have validated the entry with checkDirectoryEntry (Load() silently
// truncates unaligned addresses).
public cyfold::gpu::BlockDesc loadBlockDesc(ByteAddressBuffer frameBuf, uint directoryOffset, uint blockIdx) {
    uint base = directoryOffset + blockIdx * 32u;
    cyfold::gpu::BlockDesc d;
    d.compressedOffsetLo = frameBuf.Load(base + 0u);
    d.compressedOffsetHi = frameBuf.Load(base + 4u);
    d.compressedSize = frameBuf.Load(base + 8u);
    d.uncompressedSize = frameBuf.Load(base + 12u);
    d.uncompressedOffsetLo = frameBuf.Load(base + 16u);
    d.uncompressedOffsetHi = frameBuf.Load(base + 20u);
    d.blockCodecMode = frameBuf.Load(base + 24u);
    d.blockChecksum32 = frameBuf.Load(base + 28u);
    return d;
}

// ---------------------------------------------------------------------------------------------
// Copies
// ---------------------------------------------------------------------------------------------
public void copyRawFromCompressed(
    ByteAddressBuffer src,
    uint srcBase,
    RWByteAddressBuffer dst,
    uint dstBase,
    uint byteCount,
    uint tid) {
    uint fullWords = byteCount >> 2u;
    for (uint w = tid; w < fullWords; w += 32u) {
        uint val = readU32Unaligned(src, srcBase + w * 4u);
        dst.Store(dstBase + w * 4u, val);
    }
    uint tail = byteCount & 3u;
    if (tail > 0u && tid == 0u) {
        uint baseByte = fullWords * 4u;
        uint word = 0u;
        for (uint k = 0u; k < tail; ++k) {
            word |= readU8(src, srcBase + baseByte + k) << (k * 8u);
        }
        dst.Store(dstBase + baseByte, word);
    }
}

public void copyWordsRW(
    RWByteAddressBuffer src,
    uint srcBase,
    RWByteAddressBuffer dst,
    uint dstBase,
    uint byteCount,
    uint tid) {
    uint wordCount = (byteCount + 3u) >> 2u;
    for (uint w = tid; w < wordCount; w += 32u) {
        dst.Store(dstBase + w * 4u, src.Load(srcBase + w * 4u));
    }
}

// Race-free sequential LZ byte writer using a 32-bit word register accumulator (ZERO atomics).
public struct WordStreamWriter {
    public uint baseOffset;
    public uint pos;
    public uint curWord;

    public __init(uint baseOff) {
        baseOffset = baseOff;
        pos = 0u;
        curWord = 0u;
    }

    [mutating]
    public void writeByte(RWByteAddressBuffer buf, uint b) {
        uint lane = pos & 3u;
        curWord |= (b & 0xFFu) << (lane * 8u);
        if (lane == 3u) {
            buf.Store(baseOffset + (pos & ~3u), curWord);
            curWord = 0u;
        }
        pos += 1u;
    }

    public uint readBack(RWByteAddressBuffer buf, uint backPos) {
        uint aligned = backPos & ~3u;
        uint word = (aligned == (pos & ~3u)) ? curWord : buf.Load(baseOffset + aligned);
        return (word >> ((backPos & 3u) * 8u)) & 0xFFu;
    }

    [mutating]
    public void flush(RWByteAddressBuffer buf) {
        if ((pos & 3u) != 0u) {
            buf.Store(baseOffset + (pos & ~3u), curWord);
        }
    }
};

// ---------------------------------------------------------------------------------------------
// Fast (Split-Stream LZ)
// ---------------------------------------------------------------------------------------------

// Overflow-safe equivalent of the CPU 64-bit check
// 16 + alignUp4(matchCount * 2) + tokenCount + extraLenBytes + literalCount <= payloadSize.
public bool fastStreamsFit(
    uint payloadSize,
    uint tokenCount,
    uint literalCount,
    uint matchCount,
    uint extraLenBytes,
    out uint offsetBytes) {
    offsetBytes = 0u;
    if (payloadSize < 16u) return false;
    uint rem = payloadSize - 16u;
    if (matchCount > (rem >> 1u)) return false;
    offsetBytes = alignUp4(matchCount * 2u); // matchCount * 2 <= rem <= 2^32 - 17
    if (offsetBytes > rem) return false;
    rem -= offsetBytes;
    if (tokenCount > rem) return false;
    rem -= tokenCount;
    if (extraLenBytes > rem) return false;
    rem -= extraLenBytes;
    return literalCount <= rem;
}

// Decodes a Fast (Split-Stream LZ) block payload using word-cached reads & fast 4-byte RLE/aligned copies.
// Single-lane; dstBase must be 4-byte aligned and [dstBase, dstBase + alignUp4(expectedOutSize)) writable.
public uint decodeFastPayload(
    ByteAddressBuffer src,
    uint payloadOff,
    uint payloadSize,
    RWByteAddressBuffer dst,
    uint dstBase,
    uint expectedOutSize) {
    if (payloadSize < 16u) {
        return 101u;
    }
    uint tokenCount = readU32Unaligned(src, payloadOff + 0u);
    uint literalCount = readU32Unaligned(src, payloadOff + 4u);
    uint matchCount = readU32Unaligned(src, payloadOff + 8u);
    uint extraLenBytes = readU32Unaligned(src, payloadOff + 12u);

    uint offsetBytes = 0u;
    if (!fastStreamsFit(payloadSize, tokenCount, literalCount, matchCount, extraLenBytes, offsetBytes)) {
        return 102u;
    }

    uint offsetsPtr = payloadOff + 16u;
    uint tokensPtr = offsetsPtr + offsetBytes;
    uint extraPtr = tokensPtr + tokenCount;
    uint litPtr = extraPtr + extraLenBytes;

    WordStreamWriter writer = WordStreamWriter(dstBase);
    CachedByteReader tokReader = CachedByteReader();
    CachedByteReader extReader = CachedByteReader();
    CachedByteReader litReader = CachedByteReader();

    uint litCursor = 0u;
    uint matchCursor = 0u;
    uint extraCursor = 0u;

    for (uint t = 0u; t < tokenCount; ++t) {
        uint token = tokReader.readByte(src, tokensPtr + t);
        uint litLen = token >> 4u;
        uint matchCode = token & 0x0Fu;

        if (litLen == 15u) {
            for (;;) {
                if (extraCursor >= extraLenBytes) return 103u;
                uint b = extReader.readByte(src, extraPtr + extraCursor);
                extraCursor += 1u;
                litLen += b;
                if (litLen > expectedOutSize) return 104u;
                if (b < 255u) break;
            }
        }

        if (litLen > literalCount - litCursor || litLen > expectedOutSize - writer.pos) {
            return 105u;
        }
        uint remLit = litLen;
        while (remLit > 0u && (writer.pos & 3u) != 0u) {
            writer.writeByte(dst, litReader.readByte(src, litPtr + litCursor));
            litCursor += 1u;
            remLit -= 1u;
        }
        while (remLit >= 4u) {
            uint w = readU32Unaligned(src, litPtr + litCursor);
            dst.Store(dstBase + writer.pos, w);
            writer.pos += 4u;
            litCursor += 4u;
            remLit -= 4u;
        }
        while (remLit > 0u) {
            writer.writeByte(dst, litReader.readByte(src, litPtr + litCursor));
            litCursor += 1u;
            remLit -= 1u;
        }

        if (matchCode == 0u) {
            continue;
        }

        uint matchLen = matchCode + 3u;
        if (matchCode == 15u) {
            for (;;) {
                if (extraCursor >= extraLenBytes) return 106u;
                uint b = extReader.readByte(src, extraPtr + extraCursor);
                extraCursor += 1u;
                matchLen += b;
                if (matchLen > expectedOutSize) return 107u;
                if (b < 255u) break;
            }
        }

        if (matchCursor >= matchCount) return 108u;
        uint offset = readU16(src, offsetsPtr + matchCursor * 2u);
        matchCursor += 1u;

        if (offset == 0u || offset > writer.pos) return 109u;
        if (matchLen > expectedOutSize - writer.pos) return 110u;

        if (offset == 1u) {
            uint fillByte = writer.readBack(dst, writer.pos - 1u);
            uint remM = matchLen;
            while (remM > 0u && (writer.pos & 3u) != 0u) {
                writer.writeByte(dst, fillByte);
                remM -= 1u;
            }
            uint fillWord = fillByte | (fillByte << 8u) | (fillByte << 16u) | (fillByte << 24u);
            while (remM >= 4u) {
                dst.Store(dstBase + writer.pos, fillWord);
                writer.pos += 4u;
                remM -= 4u;
            }
            while (remM > 0u) {
                writer.writeByte(dst, fillByte);
                remM -= 1u;
            }
        } else if (offset >= 4u) {
            uint remM = matchLen;
            while (remM > 0u && (writer.pos & 3u) != 0u) {
                writer.writeByte(dst, writer.readBack(dst, writer.pos - offset));
                remM -= 1u;
            }
            uint srcPos = writer.pos - offset;
            if ((srcPos & 3u) == 0u) {
                while (remM >= 4u) {
                    uint w = dst.Load(dstBase + srcPos);
                    dst.Store(dstBase + writer.pos, w);
                    srcPos += 4u;
                    writer.pos += 4u;
                    remM -= 4u;
                }
            } else {
                while (remM >= 4u) {
                    uint w = readU32RW(dst, dstBase + srcPos);
                    dst.Store(dstBase + writer.pos, w);
                    srcPos += 4u;
                    writer.pos += 4u;
                    remM -= 4u;
                }
            }
            while (remM > 0u) {
                writer.writeByte(dst, writer.readBack(dst, writer.pos - offset));
                remM -= 1u;
            }
        } else {
            for (uint k = 0u; k < matchLen; ++k) {
                uint b = writer.readBack(dst, writer.pos - offset);
                writer.writeByte(dst, b);
            }
        }
    }

    writer.flush(dst);
    if (writer.pos != expectedOutSize || litCursor != literalCount ||
        matchCursor != matchCount || extraCursor != extraLenBytes) {
        return 111u;
    }
    return 0u;
}

// ---------------------------------------------------------------------------------------------
// 32-way rANS32 sub-stream decoder + Balanced (LZ77 rep-offsets) block decoder
// Shared memory: ~21.6 KB (< 32 KB Vulkan 1.3 guaranteed minimum).
// ---------------------------------------------------------------------------------------------
groupshared uint s_slotToSym[1024]; // 4 KB
groupshared uint s_symFreqCdf[256]; // 1 KB
groupshared uint s_ring[4096];      // 16 KB LZ back-reference ring cache
groupshared uint s_laneWordOff[32];
groupshared uint s_laneWordEnd[32];
groupshared uint s_laneBytes[32];

uint loadRingOrVramWord(RWByteAddressBuffer dstBuf, uint dstBase, uint wordIdx, uint curPos) {
    uint backBytes = curPos - (wordIdx * 4u);
    if (backBytes < 16380u) {
        return s_ring[wordIdx & 4095u];
    }
    return dstBuf.Load(dstBase + wordIdx * 4u);
}

uint readBackByteRing(RWByteAddressBuffer dstBuf, uint dstBase, uint backPos, uint curPos, uint curWord) {
    uint aligned = backPos & ~3u;
    uint word = (aligned == (curPos & ~3u))
                    ? curWord
                    : loadRingOrVramWord(dstBuf, dstBase, aligned >> 2u, curPos);
    return (word >> ((backPos & 3u) * 8u)) & 0xFFu;
}

uint readBackWordRing(RWByteAddressBuffer dstBuf, uint dstBase, uint srcPos, uint curPos) {
    uint wIdx = srcPos >> 2u;
    uint rem = srcPos & 3u;
    uint w0 = loadRingOrVramWord(dstBuf, dstBase, wIdx, curPos);
    if (rem == 0u) return w0;
    uint w1 = loadRingOrVramWord(dstBuf, dstBase, wIdx + 1u, curPos);
    uint shift = rem * 8u;
    return (w0 >> shift) | (w1 << (32u - shift));
}

// True when the 32 lanes of the workgroup form one subgroup with lane index == local index.
// The result is uniform across the workgroup (false in every subgroup when the group is split).
bool workgroupIsOneSubgroup(uint tid) {
    return WaveActiveCountBits(true) == 32u && WaveActiveAllTrue(WaveGetLaneIndex() == tid);
}

// Decodes one rANS32 sub-stream [subOff, subOff + subSize) of `src` into scratch[dstScratchOff..).
// Writes at most alignUp4(expectedSymbols) bytes; callers guarantee expectedSymbols <= kScratchSlotBytes.
// Must be called by all 32 lanes in uniform control flow; returns the same value in every lane.
public uint decodeRans32Substream(
    ByteAddressBuffer src,
    uint subOff,
    uint subSize,
    RWByteAddressBuffer scratch,
    uint dstScratchOff,
    uint expectedSymbols,
    uint tid) {
    // All early-outs below depend only on values every lane reads identically -> uniform.
    if (subSize < 16u) return 201u;

    uint symbolCount = readU32Unaligned(src, subOff + 0u);
    uint streamBytes = readU32Unaligned(src, subOff + 4u);
    uint activeCount = readU32Unaligned(src, subOff + 8u);
    uint flags = readU32Unaligned(src, subOff + 12u);

    if (symbolCount != expectedSymbols) return 202u;
    if (symbolCount == 0u) return 0u;
    if (symbolCount > kScratchSlotBytes) return 215u;

    if ((flags & cyfold::gpu::kRansFlagRaw) != 0u) {
        if (symbolCount > subSize - 16u) return 203u;
        copyRawFromCompressed(src, subOff + 16u, scratch, dstScratchOff, symbolCount, tid);
        syncStorage();
        return 0u;
    }

    if ((flags & cyfold::gpu::kRansFlagSingleSymbol) != 0u) {
        if (activeCount != 1u || subSize < 20u) return 204u;
        uint entry = readU32Unaligned(src, subOff + 16u);
        uint sym = entry & 0xFFu;
        if ((entry >> 8u) != cyfold::gpu::kRansProbScale) return 205u;
        uint fillWord = sym | (sym << 8u) | (sym << 16u) | (sym << 24u);
        uint words = (symbolCount + 3u) >> 2u;
        for (uint w = tid; w < words; w += 32u) {
            scratch.Store(dstScratchOff + w * 4u, fillWord);
        }
        syncStorage();
        return 0u;
    }

    if (activeCount < 2u || activeCount > 256u) return 206u;

    uint wordsRel = 16u + activeCount * 4u + 128u + 64u; // <= 1232
    uint tableOff = subOff + 16u;
    uint statesOff = tableOff + activeCount * 4u;
    uint countsOff = statesOff + 128u;
    uint wordsOff = subOff + wordsRel;

    if (wordsRel > subSize || streamBytes > subSize - wordsRel || (streamBytes & 1u) != 0u) return 207u;

    for (uint i = tid; i < 1024u; i += 32u) s_slotToSym[i] = 0u;
    for (uint i = tid; i < 256u; i += 32u) s_symFreqCdf[i] = 0u;
    GroupMemoryBarrierWithGroupSync();

    uint tableErr = 0u;
    if (tid == 0u) {
        uint cdf = 0u;
        int prevSym = -1;
        for (uint i = 0u; i < activeCount; ++i) {
            uint entry = readU32Unaligned(src, tableOff + i * 4u);
            uint sym = entry & 0xFFu;
            uint freq = entry >> 8u;
            if (int(sym) <= prevSym || freq == 0u || freq >= 4096u || cdf + freq > 4096u) {
                tableErr = 208u;
                break;
            }
            s_symFreqCdf[sym] = freq | (cdf << 16u);
            for (uint slot = cdf; slot < cdf + freq; ++slot) {
                s_slotToSym[slot >> 2u] |= (sym << ((slot & 3u) * 8u));
            }
            cdf += freq;
            prevSym = int(sym);
        }
        if (tableErr == 0u && cdf != 4096u) tableErr = 209u;
        if (tableErr == 0u) {
            uint totalWords = 0u;
            for (uint l = 0u; l < 32u; ++l) {
                uint wcount = readU16(src, countsOff + l * 2u);
                s_laneWordOff[l] = totalWords;
                s_laneWordEnd[l] = totalWords + wcount;
                totalWords += wcount;
            }
            if (totalWords * 2u != streamBytes) tableErr = 210u;
        }
    }
    // Broadcast (also publishes s_slotToSym / s_symFreqCdf / s_laneWord*); s_sharedErr == 0 afterwards
    // whenever we continue, which the InterlockedMax reduction below relies on.
    tableErr = shareLane0Result(tid, tableErr);
    if (tableErr != 0u) return tableErr;

    uint state = readU32Unaligned(src, statesOff + tid * 4u);
    uint cursor = s_laneWordOff[tid];
    uint endCur = s_laneWordEnd[tid];
    uint laneErr = (state < cyfold::gpu::kRansStateLowerBound) ? 211u : 0u;

    uint fullRounds = symbolCount >> 5u;
    uint rem = symbolCount & 31u;
    bool useWaveShuffle = workgroupIsOneSubgroup(tid);
    uint packLaneBase = (tid & 7u) * 4u;

    for (uint r = 0u; r < fullRounds; ++r) {
        uint sym = 0u;
        if (laneErr == 0u) {
            uint slot = state & 4095u;
            sym = (s_slotToSym[slot >> 2u] >> ((slot & 3u) * 8u)) & 0xFFu;
            uint fc = s_symFreqCdf[sym];
            uint freq = fc & 0xFFFFu;
            uint cdf = fc >> 16u;
            state = freq * (state >> 12u) + (slot - cdf);
            if (state < cyfold::gpu::kRansStateLowerBound) {
                if (cursor >= endCur) { laneErr = 212u; }
                else {
                    uint w = readU16(src, wordsOff + cursor * 2u);
                    cursor += 1u;
                    state = (state << 16u) | w;
                }
            }
        }

        if (useWaveShuffle) {
            // Barrier-free subgroup pack across the 32 lanes.
            uint b0 = WaveReadLaneAt(sym, packLaneBase + 0u);
            uint b1 = WaveReadLaneAt(sym, packLaneBase + 1u);
            uint b2 = WaveReadLaneAt(sym, packLaneBase + 2u);
            uint b3 = WaveReadLaneAt(sym, packLaneBase + 3u);
            if (tid < 8u) {
                scratch.Store(dstScratchOff + r * 32u + tid * 4u,
                              b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
            }
        } else {
            s_laneBytes[tid] = sym;
            GroupMemoryBarrierWithGroupSync();
            if (tid < 8u) {
                uint packed = s_laneBytes[tid * 4u + 0u] | (s_laneBytes[tid * 4u + 1u] << 8u) |
                              (s_laneBytes[tid * 4u + 2u] << 16u) | (s_laneBytes[tid * 4u + 3u] << 24u);
                scratch.Store(dstScratchOff + r * 32u + tid * 4u, packed);
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (rem > 0u) {
        uint sym = 0u;
        if (tid < rem && laneErr == 0u) {
            uint slot = state & 4095u;
            sym = (s_slotToSym[slot >> 2u] >> ((slot & 3u) * 8u)) & 0xFFu;
            uint fc = s_symFreqCdf[sym];
            uint freq = fc & 0xFFFFu;
            uint cdf = fc >> 16u;
            state = freq * (state >> 12u) + (slot - cdf);
            if (state < cyfold::gpu::kRansStateLowerBound) {
                if (cursor >= endCur) { laneErr = 213u; }
                else {
                    uint w = readU16(src, wordsOff + cursor * 2u);
                    cursor += 1u;
                    state = (state << 16u) | w;
                }
            }
        }
        s_laneBytes[tid] = sym;
        GroupMemoryBarrierWithGroupSync();
        uint tailWords = (rem + 3u) >> 2u;
        if (tid < tailWords) {
            uint packed = s_laneBytes[tid * 4u + 0u] | (s_laneBytes[tid * 4u + 1u] << 8u) |
                          (s_laneBytes[tid * 4u + 2u] << 16u) | (s_laneBytes[tid * 4u + 3u] << 24u);
            scratch.Store(dstScratchOff + fullRounds * 32u + tid * 4u, packed);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (laneErr == 0u && (cursor != endCur || state != cyfold::gpu::kRansStateLowerBound)) laneErr = 214u;
    if (laneErr != 0u) InterlockedMax(s_sharedErr, laneErr);
    // Storage barrier: the scratch symbols written by lanes 0..7 are read by lane 0 afterwards.
    AllMemoryBarrierWithGroupSync();
    uint err = s_sharedErr;
    GroupMemoryBarrierWithGroupSync(); // WAR: nobody rewrites s_sharedErr before every lane read it
    return err;
}

// Overflow-safe CPU checkSlice: off >= 48 && off <= total && sz <= total - off.
bool balancedSliceOk(uint off, uint sz, uint total) {
    return off >= 48u && off <= total && sz <= total - off;
}

// Decodes a Balanced block payload [payloadOff, payloadOff + payloadSize) of `src` into
// dstBuf[dstBase .. dstBase + expectedOutSize) using scratch[scratchBase .. scratchBase + 4 slots)
// for the four rANS symbol streams. dstBase must be 4-byte aligned and the destination range must
// not overlap the four rANS slots. Must be called by all 32 lanes in uniform control flow.
public uint decodeBalancedPayload(
    ByteAddressBuffer src,
    uint payloadOff,
    uint payloadSize,
    RWByteAddressBuffer scratch,
    uint scratchBase,
    RWByteAddressBuffer dstBuf,
    uint dstBase,
    uint expectedOutSize,
    uint tid) {
    if (payloadSize < 48u) return 301u;
    if (expectedOutSize > kScratchSlotBytes) return 314u;

    uint seqCount = readU32Unaligned(src, payloadOff + 0u);
    uint litCount = readU32Unaligned(src, payloadOff + 4u);
    uint trailingLitLen = readU32Unaligned(src, payloadOff + 8u);
    uint extraSize = readU32Unaligned(src, payloadOff + 12u);

    uint offLit = readU32Unaligned(src, payloadOff + 16u);
    uint szLit = readU32Unaligned(src, payloadOff + 20u);
    uint offLL = readU32Unaligned(src, payloadOff + 24u);
    uint szLL = readU32Unaligned(src, payloadOff + 28u);
    uint offML = readU32Unaligned(src, payloadOff + 32u);
    uint szML = readU32Unaligned(src, payloadOff + 36u);
    uint offOC = readU32Unaligned(src, payloadOff + 40u);
    uint szOC = readU32Unaligned(src, payloadOff + 44u);

    if (litCount > expectedOutSize || trailingLitLen > litCount || seqCount > expectedOutSize) return 302u;
    if (!balancedSliceOk(offLit, szLit, payloadSize) || !balancedSliceOk(offLL, szLL, payloadSize) ||
        !balancedSliceOk(offML, szML, payloadSize) || !balancedSliceOk(offOC, szOC, payloadSize)) return 303u;
    // CPU: offExtra = offOC + alignUp4(szOC) (64-bit); offExtra <= size && extraSize <= size - offExtra.
    uint padOC = (4u - (szOC & 3u)) & 3u;
    uint afterOC = payloadSize - offOC - szOC; // no underflow after balancedSliceOk
    if (padOC > afterOC) return 304u;
    uint offExtra = offOC + szOC + padOC;
    if (extraSize > payloadSize - offExtra) return 304u;

    uint scLit = scratchBase + kScratchSlotLit;
    uint scLL = scratchBase + kScratchSlotLitLen;
    uint scML = scratchBase + kScratchSlotMatchLen;
    uint scOC = scratchBase + kScratchSlotOffCode;

    uint err = decodeRans32Substream(src, payloadOff + offLit, szLit, scratch, scLit, litCount, tid);
    if (err != 0u) return err;
    err = decodeRans32Substream(src, payloadOff + offLL, szLL, scratch, scLL, seqCount, tid);
    if (err != 0u) return err;
    err = decodeRans32Substream(src, payloadOff + offML, szML, scratch, scML, seqCount, tid);
    if (err != 0u) return err;
    err = decodeRans32Substream(src, payloadOff + offOC, szOC, scratch, scOC, seqCount, tid);
    if (err != 0u) return err;

    // Reconstruct LZ77 output on lane 0 with 16 KB shared-memory ring cache + word-cached stream readers.
    uint lzErr = 0u;
    if (tid == 0u) {
        CachedByteReaderRW litR = CachedByteReaderRW();
        CachedByteReaderRW llR = CachedByteReaderRW();
        CachedByteReaderRW mlR = CachedByteReaderRW();
        CachedByteReaderRW ocR = CachedByteReaderRW();

        uint pos = 0u;
        uint curWord = 0u;
        uint litCursor = 0u;
        uint extraCursor = 0u;
        uint extraBase = payloadOff + offExtra;
        uint rep0 = 1u, rep1 = 4u, rep2 = 8u;

        for (uint s = 0u; s < seqCount; ++s) {
            uint litLen = llR.readByte(scratch, scLL + s);
            if (litLen == 255u) {
                if (2u > extraSize - extraCursor) { lzErr = 305u; break; }
                litLen = 255u + readU16(src, extraBase + extraCursor);
                extraCursor += 2u;
            }
            if (litLen > litCount - litCursor || litLen > expectedOutSize - pos) { lzErr = 306u; break; }

            uint remLit = litLen;
            while (remLit > 0u && (pos & 3u) != 0u) {
                uint b = litR.readByte(scratch, scLit + litCursor);
                litCursor += 1u;
                uint lane = pos & 3u;
                curWord |= (b << (lane * 8u));
                if (lane == 3u) {
                    s_ring[(pos >> 2u) & 4095u] = curWord;
                    dstBuf.Store(dstBase + (pos & ~3u), curWord);
                    curWord = 0u;
                }
                pos += 1u;
                remLit -= 1u;
            }
            while (remLit >= 4u) {
                uint w = readU32RW(scratch, scLit + litCursor);
                s_ring[(pos >> 2u) & 4095u] = w;
                dstBuf.Store(dstBase + pos, w);
                pos += 4u;
                litCursor += 4u;
                remLit -= 4u;
            }
            while (remLit > 0u) {
                uint b = litR.readByte(scratch, scLit + litCursor);
                litCursor += 1u;
                uint lane = pos & 3u;
                curWord |= (b << (lane * 8u));
                if (lane == 3u) {
                    s_ring[(pos >> 2u) & 4095u] = curWord;
                    dstBuf.Store(dstBase + (pos & ~3u), curWord);
                    curWord = 0u;
                }
                pos += 1u;
                remLit -= 1u;
            }

            uint mlCode = mlR.readByte(scratch, scML + s);
            uint matchLen = mlCode + 3u;
            if (mlCode == 255u) {
                if (2u > extraSize - extraCursor) { lzErr = 307u; break; }
                matchLen = 258u + readU16(src, extraBase + extraCursor);
                extraCursor += 2u;
            }

            uint oc = ocR.readByte(scratch, scOC + s);
            uint offset = 0u;
            if (oc == 0u) { offset = rep0; }
            else if (oc == 1u) { offset = rep1; uint tmp = rep0; rep0 = rep1; rep1 = tmp; }
            else if (oc == 2u) { offset = rep2; rep2 = rep1; rep1 = rep0; rep0 = offset; }
            else if (oc <= 194u) { offset = oc - 2u; rep2 = rep1; rep1 = rep0; rep0 = offset; }
            else if (oc <= 254u) {
                if (1u > extraSize - extraCursor) { lzErr = 308u; break; }
                offset = 193u + ((oc - 195u) << 8u) + readU8(src, extraBase + extraCursor);
                extraCursor += 1u;
                rep2 = rep1; rep1 = rep0; rep0 = offset;
            } else {
                if (2u > extraSize - extraCursor) { lzErr = 309u; break; }
                offset = readU16(src, extraBase + extraCursor);
                extraCursor += 2u;
                rep2 = rep1; rep1 = rep0; rep0 = offset;
            }

            if (offset == 0u || offset > pos) { lzErr = 310u; break; }
            if (matchLen > expectedOutSize - pos) { lzErr = 311u; break; }

            if (offset == 1u) {
                uint fillByte = readBackByteRing(dstBuf, dstBase, pos - 1u, pos, curWord);
                uint remM = matchLen;
                while (remM > 0u && (pos & 3u) != 0u) {
                    uint lane = pos & 3u;
                    curWord |= (fillByte << (lane * 8u));
                    if (lane == 3u) {
                        s_ring[(pos >> 2u) & 4095u] = curWord;
                        dstBuf.Store(dstBase + (pos & ~3u), curWord);
                        curWord = 0u;
                    }
                    pos += 1u;
                    remM -= 1u;
                }
                uint fillWord = fillByte | (fillByte << 8u) | (fillByte << 16u) | (fillByte << 24u);
                while (remM >= 4u) {
                    s_ring[(pos >> 2u) & 4095u] = fillWord;
                    dstBuf.Store(dstBase + pos, fillWord);
                    pos += 4u;
                    remM -= 4u;
                }
                while (remM > 0u) {
                    uint lane = pos & 3u;
                    curWord |= (fillByte << (lane * 8u));
                    if (lane == 3u) {
                        s_ring[(pos >> 2u) & 4095u] = curWord;
                        dstBuf.Store(dstBase + (pos & ~3u), curWord);
                        curWord = 0u;
                    }
                    pos += 1u;
                    remM -= 1u;
                }
            } else if (offset >= 4u) {
                uint remM = matchLen;
                while (remM > 0u && (pos & 3u) != 0u) {
                    uint b = readBackByteRing(dstBuf, dstBase, pos - offset, pos, curWord);
                    uint lane = pos & 3u;
                    curWord |= (b << (lane * 8u));
                    if (lane == 3u) {
                        s_ring[(pos >> 2u) & 4095u] = curWord;
                        dstBuf.Store(dstBase + (pos & ~3u), curWord);
                        curWord = 0u;
                    }
                    pos += 1u;
                    remM -= 1u;
                }
                uint srcPos = pos - offset;
                while (remM >= 4u) {
                    uint w = readBackWordRing(dstBuf, dstBase, srcPos, pos);
                    s_ring[(pos >> 2u) & 4095u] = w;
                    dstBuf.Store(dstBase + pos, w);
                    srcPos += 4u;
                    pos += 4u;
                    remM -= 4u;
                }
                while (remM > 0u) {
                    uint b = readBackByteRing(dstBuf, dstBase, pos - offset, pos, curWord);
                    uint lane = pos & 3u;
                    curWord |= (b << (lane * 8u));
                    if (lane == 3u) {
                        s_ring[(pos >> 2u) & 4095u] = curWord;
                        dstBuf.Store(dstBase + (pos & ~3u), curWord);
                        curWord = 0u;
                    }
                    pos += 1u;
                    remM -= 1u;
                }
            } else {
                for (uint k = 0u; k < matchLen; ++k) {
                    uint b = readBackByteRing(dstBuf, dstBase, pos - offset, pos, curWord);
                    uint lane = pos & 3u;
                    curWord |= (b << (lane * 8u));
                    if (lane == 3u) {
                        s_ring[(pos >> 2u) & 4095u] = curWord;
                        dstBuf.Store(dstBase + (pos & ~3u), curWord);
                        curWord = 0u;
                    }
                    pos += 1u;
                }
            }
        }

        if (lzErr == 0u) {
            if (trailingLitLen > litCount - litCursor || trailingLitLen > expectedOutSize - pos) {
                lzErr = 312u;
            } else {
                for (uint k = 0u; k < trailingLitLen; ++k) {
                    uint b = litR.readByte(scratch, scLit + litCursor + k);
                    uint lane = pos & 3u;
                    curWord |= (b << (lane * 8u));
                    if (lane == 3u) {
                        dstBuf.Store(dstBase + (pos & ~3u), curWord);
                        curWord = 0u;
                    }
                    pos += 1u;
                }
                litCursor += trailingLitLen;
                if ((pos & 3u) != 0u) {
                    dstBuf.Store(dstBase + (pos & ~3u), curWord);
                }
                if (pos != expectedOutSize || litCursor != litCount || extraCursor != extraSize) {
                    lzErr = 313u;
                }
            }
        }
    }

    // Publishes lane 0's output (storage barrier) and its status to the whole workgroup.
    return shareLane0Result(tid, lzErr);
}

} // namespace cyfold
