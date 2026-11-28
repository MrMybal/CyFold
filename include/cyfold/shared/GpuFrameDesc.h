#ifndef CYFOLD_SHARED_GPU_FRAME_DESC_H
#define CYFOLD_SHARED_GPU_FRAME_DESC_H

#include "GpuCommon.h"

CYFOLD_SHARED_NAMESPACE_BEGIN

// Little-endian magic bytes: {'C','Y','F','O','L','D','\0','\x01'}
CYFOLD_CONSTEXPR CYFOLD_U32 kFrameMagic0 = 0x4F465943u; // "CYFO"
CYFOLD_CONSTEXPR CYFOLD_U32 kFrameMagic1 = 0x0100444Cu; // "LD\0\x01"
// Parallel frame layout (docs/ParallelLayout.md): same container, version byte 2, blocks up to 256 KiB.
CYFOLD_CONSTEXPR CYFOLD_U32 kFrameMagic1Parallel = 0x0200444Cu; // "LD\0\x02"
CYFOLD_CONSTEXPR CYFOLD_U32 kParallelLayoutMaxBlockBytes = 262144u;

CYFOLD_CONSTEXPR CYFOLD_U32 kRansLanes = 32u;
CYFOLD_CONSTEXPR CYFOLD_U32 kRansProbBits = 12u;
CYFOLD_CONSTEXPR CYFOLD_U32 kRansProbScale = 4096u;
CYFOLD_CONSTEXPR CYFOLD_U32 kRansStateLowerBound = 65536u; // 1u << 16

CYFOLD_CONSTEXPR CYFOLD_U32 kRansFlagRaw = 1u << 0;
CYFOLD_CONSTEXPR CYFOLD_U32 kRansFlagSingleSymbol = 1u << 1;

CYFOLD_CONSTEXPR CYFOLD_U32 kBlockModeStoredRaw = 0u;
CYFOLD_CONSTEXPR CYFOLD_U32 kBlockModeFast = 1u;
CYFOLD_CONSTEXPR CYFOLD_U32 kBlockModeBalanced = 2u;
CYFOLD_CONSTEXPR CYFOLD_U32 kBlockModeStructured = 3u;
CYFOLD_CONSTEXPR CYFOLD_U32 kBlockModeTexture = 4u;

CYFOLD_CONSTEXPR CYFOLD_U32 kStructuredFilterByteShuffle = 1u << 0;
CYFOLD_CONSTEXPR CYFOLD_U32 kStructuredFilterDeltaZigZag = 1u << 1;
CYFOLD_CONSTEXPR CYFOLD_U32 kStructuredFilterBitPackRle = 1u << 2;

CYFOLD_CONSTEXPR CYFOLD_U32 kTexFmtBC1 = 0u;
CYFOLD_CONSTEXPR CYFOLD_U32 kTexFmtBC4 = 1u;
CYFOLD_CONSTEXPR CYFOLD_U32 kTexFmtBC5 = 2u;
CYFOLD_CONSTEXPR CYFOLD_U32 kTexFmtBC7 = 3u;
CYFOLD_CONSTEXPR CYFOLD_U32 kTexFmtASTC = 4u;

// 48-byte frame header (3 x 16B, strictly 16-byte aligned, little-endian).
CYFOLD_PUBLIC struct CYFOLD_ALIGN16 FrameHeader {
    CYFOLD_FIELD_U32 magic0;
    CYFOLD_FIELD_U32 magic1;
    CYFOLD_FIELD_U32 uncompressedSizeLo;
    CYFOLD_FIELD_U32 uncompressedSizeHi;

    CYFOLD_FIELD_U32 blockSize;
    CYFOLD_FIELD_U32 blockCount;
    CYFOLD_FIELD_U32 profileAndFlags; // bits 0..7: profile, 8..15: level, 16..31: flags
    CYFOLD_FIELD_U32 extraParam;      // profile-specific metadata (stride / textureFormat)

    CYFOLD_FIELD_U32 checksumLo;
    CYFOLD_FIELD_U32 checksumHi;
    CYFOLD_FIELD_U32 directoryOffset; // byte offset from start of frame to BlockDirectory (= 48)
    CYFOLD_FIELD_U32 headerChecksum;  // lower 32 bits of XXH64 over bytes [0..43]
};
CYFOLD_STATIC_ASSERT(sizeof(FrameHeader) == 48u, "FrameHeader must be 48 bytes");
CYFOLD_STATIC_ASSERT(alignof(FrameHeader) == 16u, "FrameHeader must be 16-byte aligned");

// 32-byte per-block directory entry (2 x 16B, strictly 16-byte aligned).
CYFOLD_PUBLIC struct CYFOLD_ALIGN16 BlockDesc {
    CYFOLD_FIELD_U32 compressedOffsetLo;   // 4-byte aligned byte offset from start of frame
    CYFOLD_FIELD_U32 compressedOffsetHi;
    CYFOLD_FIELD_U32 compressedSize;       // exact compressed payload bytes
    CYFOLD_FIELD_U32 uncompressedSize;     // exact uncompressed bytes (<= blockSize)

    CYFOLD_FIELD_U32 uncompressedOffsetLo; // byte offset in destination buffer
    CYFOLD_FIELD_U32 uncompressedOffsetHi;
    CYFOLD_FIELD_U32 blockCodecMode;       // bits 0..7: mode, 8..15: subMode, 16..23: param0, 24..31: param1
    CYFOLD_FIELD_U32 blockChecksum32;      // lower 32 bits of XXH64 of uncompressed block
};
CYFOLD_STATIC_ASSERT(sizeof(BlockDesc) == 32u, "BlockDesc must be 32 bytes");
CYFOLD_STATIC_ASSERT(alignof(BlockDesc) == 16u, "BlockDesc must be 16-byte aligned");

// 16-byte header for a 32-way interleaved rANS sub-stream.
CYFOLD_PUBLIC struct CYFOLD_ALIGN16 Rans32Header {
    CYFOLD_FIELD_U32 symbolCount;       // total output symbols across all 32 lanes
    CYFOLD_FIELD_U32 streamBytes;       // total bytes of encoded lane word streams (after states & lane counts)
    CYFOLD_FIELD_U32 activeSymbolCount; // number of non-zero symbols in frequency table (0..256)
    CYFOLD_FIELD_U32 flags;             // kRansFlagRaw, kRansFlagSingleSymbol
};
CYFOLD_STATIC_ASSERT(sizeof(Rans32Header) == 16u, "Rans32Header must be 16 bytes");
CYFOLD_STATIC_ASSERT(alignof(Rans32Header) == 16u, "Rans32Header must be 16-byte aligned");

// 16-byte header for a Fast (Split-Stream LZ) block payload.
CYFOLD_PUBLIC struct CYFOLD_ALIGN16 FastBlockHeader {
    CYFOLD_FIELD_U32 tokenCount;
    CYFOLD_FIELD_U32 literalCount;
    CYFOLD_FIELD_U32 matchCount;
    CYFOLD_FIELD_U32 extraLenBytes;
};
CYFOLD_STATIC_ASSERT(sizeof(FastBlockHeader) == 16u, "FastBlockHeader must be 16 bytes");
CYFOLD_STATIC_ASSERT(alignof(FastBlockHeader) == 16u, "FastBlockHeader must be 16-byte aligned");

// 32-byte header for a parallel-layout Fast (prefix-sum parsable Split-Stream LZ) block payload.
// Layout after the header: offsets[matchCount * offsetWidth] (pad 4) | ext16[ext16Count] (pad 4) |
// tokens[tokenCount] | ext8[ext8Count] | literals[literalCount]; the payload ends exactly there.
CYFOLD_PUBLIC struct CYFOLD_ALIGN16 ParallelFastBlockHeader {
    CYFOLD_FIELD_U32 tokenCount;
    CYFOLD_FIELD_U32 literalCount;
    CYFOLD_FIELD_U32 matchCount;
    CYFOLD_FIELD_U32 ext8Count;

    CYFOLD_FIELD_U32 ext16Count;
    CYFOLD_FIELD_U32 offsetWidth; // 2 or 3 bytes per offset
    CYFOLD_FIELD_U32 reserved0;   // must be 0
    CYFOLD_FIELD_U32 reserved1;   // must be 0
};
CYFOLD_STATIC_ASSERT(sizeof(ParallelFastBlockHeader) == 32u, "ParallelFastBlockHeader must be 32 bytes");
CYFOLD_STATIC_ASSERT(alignof(ParallelFastBlockHeader) == 16u, "ParallelFastBlockHeader must be 16-byte aligned");

// 48-byte header for a Balanced (LZ77 rep-offsets + 32-way rANS) block payload.
CYFOLD_PUBLIC struct CYFOLD_ALIGN16 BalancedBlockHeader {
    CYFOLD_FIELD_U32 sequenceCount;
    CYFOLD_FIELD_U32 literalCount;
    CYFOLD_FIELD_U32 trailingLitLen;
    CYFOLD_FIELD_U32 extraBytesSize;

    CYFOLD_FIELD_U32 ransLiteralsOffset;
    CYFOLD_FIELD_U32 ransLiteralsSize;
    CYFOLD_FIELD_U32 ransLitLenOffset;
    CYFOLD_FIELD_U32 ransLitLenSize;

    CYFOLD_FIELD_U32 ransMatchLenOffset;
    CYFOLD_FIELD_U32 ransMatchLenSize;
    CYFOLD_FIELD_U32 ransOffsetCodeOffset;
    CYFOLD_FIELD_U32 ransOffsetCodeSize;
};
CYFOLD_STATIC_ASSERT(sizeof(BalancedBlockHeader) == 48u, "BalancedBlockHeader must be 48 bytes");
CYFOLD_STATIC_ASSERT(alignof(BalancedBlockHeader) == 16u, "BalancedBlockHeader must be 16-byte aligned");

// 16-byte header for a Structured block payload.
CYFOLD_PUBLIC struct CYFOLD_ALIGN16 StructuredBlockHeader {
    CYFOLD_FIELD_U32 filterMask;   // combination of kStructuredFilter*
    CYFOLD_FIELD_U32 stride;       // 2, 4, 8, or 16
    CYFOLD_FIELD_U32 innerMode;    // kBlockModeStoredRaw, kBlockModeFast, kBlockModeBalanced
    CYFOLD_FIELD_U32 filteredSize; // size after pre-filter, before inner codec
};
CYFOLD_STATIC_ASSERT(sizeof(StructuredBlockHeader) == 16u, "StructuredBlockHeader must be 16 bytes");
CYFOLD_STATIC_ASSERT(alignof(StructuredBlockHeader) == 16u, "StructuredBlockHeader must be 16-byte aligned");

// 16-byte header for a Texture (BC1/BC4/BC5/BC7/ASTC Stream-Split) block payload.
CYFOLD_PUBLIC struct CYFOLD_ALIGN16 TextureBlockHeader {
    CYFOLD_FIELD_U32 textureFormat; // kTexFmt*
    CYFOLD_FIELD_U32 texBlockCount; // number of complete BCn/ASTC blocks
    CYFOLD_FIELD_U32 innerMode;     // kBlockModeStoredRaw, kBlockModeFast, kBlockModeBalanced
    CYFOLD_FIELD_U32 flags;         // bit 0: RDO preconditioned
};
CYFOLD_STATIC_ASSERT(sizeof(TextureBlockHeader) == 16u, "TextureBlockHeader must be 16 bytes");
CYFOLD_STATIC_ASSERT(alignof(TextureBlockHeader) == 16u, "TextureBlockHeader must be 16-byte aligned");

// 32-byte push-constant / uniform dispatch descriptor for GPU decode shaders.
CYFOLD_PUBLIC struct CYFOLD_ALIGN16 DispatchDesc {
    CYFOLD_FIELD_U32 blockCount;
    CYFOLD_FIELD_U32 firstBlockIndex;
    CYFOLD_FIELD_U32 frameByteSize;
    CYFOLD_FIELD_U32 outputByteSize;

    CYFOLD_FIELD_U32 directoryOffset;
    CYFOLD_FIELD_U32 scratchStrideBytes; // per-block scratch buffer stride (e.g. 65536)
    CYFOLD_FIELD_U32 flags;
    CYFOLD_FIELD_U32 reserved;
};
CYFOLD_STATIC_ASSERT(sizeof(DispatchDesc) == 32u, "DispatchDesc must be 32 bytes");
CYFOLD_STATIC_ASSERT(alignof(DispatchDesc) == 16u, "DispatchDesc must be 16-byte aligned");

CYFOLD_SHARED_NAMESPACE_END

#endif // CYFOLD_SHARED_GPU_FRAME_DESC_H
