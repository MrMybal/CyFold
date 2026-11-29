---
id: format
title: Binary frame format
description: Understand the version 1 header, block directory and payload modes.
section: Reference
parent: overview
order: 60
revision: 3
previous: integration
next: troubleshooting
---

## Frame layout {#layout}

Version 1 uses little-endian integers. The shared descriptors in `cyfold/shared/GpuFrameDesc.h` use 32-bit fields and 16-byte structure alignment, including paired low/high words for 64-bit values.

```text
FrameHeader: 48 bytes
BlockDirectory: blockCount × 32-byte BlockDesc
Block 0 payload, padded to a 4-byte boundary
Block 1 payload, padded to a 4-byte boundary
...
```

The two magic words are `0x4F465943` and `0x0100444C`. Use `inspectFrame` to parse and validate external input instead of casting untrusted bytes to a C++ structure.

## Header fields {#header}

| Byte offset | Field | Meaning |
| --- | --- | --- |
| `0`, `4` | `magic0`, `magic1` | Signature and version |
| `8` | `uncompressedSizeLo/Hi` | Total output size, 64 bits |
| `16`, `20` | `blockSize`, `blockCount` | Block geometry |
| `24` | `profileAndFlags` | Profile in bits 0–7 (Fast 0, Balanced 1, Structured 2, Texture 3, Auto 4), level in 8–15, flags in 16–31 |
| `28` | `extraParam` | Structured stride or texture format |
| `32` | `checksumLo/Hi` | XXH64 of the decoded frame |
| `40` | `directoryOffset` | Directory byte offset, 48 in v1 |
| `44` | `headerChecksum` | Low 32 bits of XXH64 over header bytes 0–43 |

An empty input has zero blocks. Standard block sizes are 16384, 32768 and 65536 bytes. The last block may be shorter.

## Directory and payloads {#directory}

Each 32-byte `BlockDesc` contains a 64-bit compressed offset, compressed size, uncompressed size, a 64-bit output offset, codec mode/parameters and a 32-bit block checksum. Offsets are relative to the complete frame.

Payload mode 0 is `StoredRaw`; 1 is Fast; 2 is Balanced; 3 is Structured; 4 is Texture. The frame’s profile and a block’s actual storage mode are distinct. A block may use raw storage when compression would not reduce its payload, or would not save `minSavingsPercent`. Frames written with the Auto profile mix block modes.

Decoders enforce the layout strictly: `directoryOffset` is 48, every block except the last holds exactly `blockSize` bytes, and payload offsets are 4-byte aligned, increasing and non-overlapping. A frame that breaks these rules is rejected.

Fast separates offsets, tokens, extra lengths and literals. Balanced combines LZ77 with 32 rANS lanes and a 12-bit frequency scale. Structured records filters and stride before an inner payload; current encoders drop BitPackRle when it would expand a block. Texture records format and block count before its split-stream payload.

## Parallel layout {#parallel-layout}

`CompressOptions::frameLayout = FrameLayout::Parallel` (CLI `--layout parallel`) writes container version 2: second magic word `0x0200444C`, the same header, directory and checksums, and blocks of 16 to 256 KiB. Every profile is available. Its Fast and Balanced payloads (also inside Structured and Texture blocks) use a whole-block LZ window with 24-bit offsets and a token encoding whose stream positions are prefix sums, so the GPU decodes each block with a 128-thread workgroup instead of one lane. `FrameInfo::layout` reports the layout of a parsed frame. The classic layout stays the default and decodes exactly as before; `docs/ParallelLayout.md` specifies the parallel payloads and gives measurements.

Use the library encoder for producing frames and its decoder for compatibility. The repository’s `docs/FormatSpec.md` supplies field-level details; declarations and decoder validation define the current implementation. Checksums are integrity checks, not encryption or authentication.
