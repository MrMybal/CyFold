---
id: profiles
title: Choose a compression profile
description: Match a profile, block size and threading policy to your data.
section: Guides
parent: overview
order: 20
revision: 2
previous: quickstart
next: cpp-api
---

## Profile selection {#selection}

| Profile | Input | Encoding approach |
| --- | --- | --- |
| `Fast` | Runtime streams and snapshots | Split-stream LZ with offsets, tokens, extra lengths and literals |
| `Balanced` | General asset data and metadata | LZ77 with repeat offsets and 32-way interleaved rANS |
| `Structured` | Numerical arrays, SoA attributes, indices | Reversible filters followed by an inner codec |
| `Texture` | Existing BC1/BC4/BC5/BC7/ASTC blocks | Stream splitting followed by an inner codec |
| `Auto` | Mixed or unknown data | Per-block choice among raw, Fast, Balanced and Structured |

Start with `Balanced` for general data, or `Auto` when a file mixes text, numerical arrays and incompressible data. Auto keeps the fast-to-decode candidate unless a rANS-based one is at least `autoSlowerModeMinGainPercent` (default 3) smaller. Compare real workloads before choosing a profile or level.

For runtime packages, set `minSavingsPercent` (for example 5): a block that saves less is stored raw and is copied at memory speed instead of being decoded. Incompressible blocks fall back to `StoredRaw`; frame headers and directory entries still add overhead to the complete file.

## Levels and blocks {#levels}

`level` accepts `1..9`. Balanced uses a fast hash parser at levels 1–3, a lazy hash-chain parser at 4–6 and an optimal parser at 7–9. More encoding work does not guarantee a particular ratio for every input.

`blockSize` accepts 16384, 32768 or 65536 bytes. Smaller blocks can reduce the work needed to fetch one page, while adding directory and per-block overhead. Pick a block size that matches your storage and streaming granularity.

## Numerical data {#structured}

Set `profile = Profile::Structured` and `structuredStride` to the element width (2, 4, 8 or 16 bytes). Use stride 4 for float32 or uint32 arrays and stride 8 for double64 arrays. ByteShuffle groups corresponding byte positions; DeltaZigZag handles correlated integer representations; BitPackRle works on supported 2- or 4-byte groups.

The default `structuredFilterMask = StructuredFilter::Auto` selects filters per block. Keep the original representation, byte order and element boundaries consistent. CyFold restores bytes; it does not change a floating-point format or serialize a C++ object graph.

## Parallel compression {#threads}

Set `maxThreads` above 1 to use the default worker pool, or provide an `IJobSystem` through `jobSystem`. Values 0 and 1 use the sequential path. Blocks are assembled in input order so worker scheduling does not change the encoded result for fixed options and input.

For textures, see [lossless storage and offline RDO](doc:textures#lossless). For an end-to-end example, see [the C++ API](doc:cpp-api#round-trip).
