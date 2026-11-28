// CyFold shared Slang module: imports C++20 <-> Slang shared binary descriptors and byte utilities.
module CyFoldShared;

#include "GpuCommon.h"
#include "GpuFrameDesc.h"

namespace cyfold {

public uint alignUp4(uint n) {
    return (n + 3u) & ~3u;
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

public uint readBlockMode(cyfold::gpu::BlockDesc desc) {
    return desc.blockCodecMode & 0xFFu;
}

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

// Decodes a Fast (Split-Stream LZ) block payload using word-cached reads & fast 4-byte RLE/aligned copies.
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

    uint offsetBytes = alignUp4(matchCount * 2u);
    uint totalNeeded = 16u + offsetBytes + tokenCount + extraLenBytes + literalCount;
    if (totalNeeded > payloadSize) {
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

} // namespace cyfold
