# `.cyfold` Binary Format Specification (v1)

All multi-byte integers are **little-endian**. Every shared descriptor in `include/cyfold/shared/GpuFrameDesc.h` is strictly **16-byte aligned**, uses exclusively 32-bit `uint32_t` fields (no `shaderInt64` dependency), and is shared verbatim between C++20 and Slang.

## 1. Frame Layout
```text
[ FrameHeader (48 bytes, align 16) ]
[ BlockDirectory: blockCount * BlockDesc (32 bytes each, align 16) ]
[ Block 0 Payload (padded to 4-byte boundary) ]
[ Block 1 Payload (padded to 4-byte boundary) ]
...
[ Block N-1 Payload (padded to 4-byte boundary) ]
```

### `FrameHeader` (48 bytes)
| Offset | Size | Field | Description |
| --- | --- | --- | --- |
| 0 | 4 | `magic0` | `0x4F465943` (`"CYFO"`) |
| 4 | 4 | `magic1` | `0x0100444C` (`"LD\0\x01"`, format version 1) |
| 8 | 8 | `uncompressedSizeLo/Hi` | Total uncompressed payload bytes (`uint64_t`) |
| 16 | 4 | `blockSize` | `16384`, `32768`, or `65536` |
| 20 | 4 | `blockCount` | `ceil(uncompressedSize / blockSize)` (0 if empty) |
| 24 | 4 | `profileAndFlags` | `bits 0..7`: Profile; `8..15`: Level (1..9); `16..31`: Flags (`HasFrameChecksum=1`, `HasBlockChecksums=2`, `Deterministic=4`) |
| 28 | 4 | `extraParam` | Stride (Structured) or TextureFormat (Texture) |
| 32 | 8 | `checksumLo/Hi` | XXH64 of complete decoded payload |
| 40 | 4 | `directoryOffset` | Byte offset to `BlockDirectory` (`= 48`) |
| 44 | 4 | `headerChecksum` | Lower 32 bits of `XXH64(header[0..43], seed=0)` |

### `BlockDesc` (32 bytes)
| Offset | Size | Field | Description |
| --- | --- | --- | --- |
| 0 | 8 | `compressedOffsetLo/Hi` | 4-byte aligned byte offset from frame start |
| 8 | 4 | `compressedSize` | Exact compressed payload size (bytes) |
| 12 | 4 | `uncompressedSize` | Exact uncompressed size (`1..blockSize`) |
| 16 | 8 | `uncompressedOffsetLo/Hi` | Byte offset in destination buffer |
| 24 | 4 | `blockCodecMode` | `bits 0..7`: Mode (`0=StoredRaw, 1=Fast, 2=Balanced, 3=Structured, 4=Texture`), `8..15`: subMode, `16..23`: param0, `24..31`: param1 |
| 28 | 4 | `blockChecksum32` | Lower 32 bits of `XXH64(blockUncompressed)` |

## 2. Profile Payloads
- **`StoredRaw` (0)**: Raw uncompressed bytes (`compressedSize == uncompressedSize`). Automatically selected whenever compressed payload `>= uncompressedSize` (zero-expansion guarantee).
- **`Fast` (1)**: `FastBlockHeader` (16B) + 4B-aligned `uint16_t offsets[matchCount]` + `tokens[tokenCount]` + `extraLens[extraLenBytes]` + `literals[literalCount]`.
- **`Balanced` (2)**: `BalancedBlockHeader` (48B) + 4 `Rans32` sub-streams (`literals`, `litLenCodes`, `matchLenCodes`, `offsetCodes`, each 4B-padded) + raw `extraBytes`. Repeat offsets `rep0=1, rep1=4, rep2=8`.
- **`Rans32` Sub-stream**: `Rans32Header` (16B) + sorted `uint32_t entries[activeSymbolCount]` (`sym | (freq << 8)`, `sum(freq) == 4096`) + `uint32_t initialStates[32]` + `uint16_t laneWordCounts[32]` + 32 contiguous `uint16_t` renormalization word slices (12-bit scale, `L = 65536`). Supports `kRansFlagSingleSymbol` and `kRansFlagRaw` fallbacks.
- **`Structured` (3)**: `StructuredBlockHeader` (16B: `filterMask`, `stride`, `innerMode`, `filteredSize`) + inner payload (`StoredRaw` / `Fast` / `Balanced`). Forward order: `DeltaZigZag -> BitPackRle -> ByteShuffle`; inverse order: `ByteUnshuffle -> UnBitPackRle -> UnDeltaZigZag`.
- **`Texture` (4)**: `TextureBlockHeader` (16B: `textureFormat`, `texBlockCount`, `innerMode`, `flags`) + inner payload of stream-split BC1/BC4/BC5/BC7/ASTC blocks.
