# `.cyfold` parallel layout — intra-block parallel LZ on the GPU

Status: opt-in for **every profile** with `CompressOptions::frameLayout = FrameLayout::Parallel`
(CLI: `--layout parallel`). The classic layout stays the default. Classic frames are written
byte for byte as before and decode exactly as before, on the CPU and the GPU.

## 1. Problem

In the classic layout every block (≤ 64 KiB) is one sequential LZ stream. On the GPU, one 32-lane
workgroup decodes one block, and the LZ reconstruction (`DecodeFast.slang`, the LZ phase of
`decodeBalancedPayload`, which Structured and Texture inner payloads also use) runs on lane 0 while
31 lanes idle. One lane reaches ~13 MB/s, so:

* **Latency:** a streaming request of a few MB costs one whole serial block decode, 5 ms or more on
  an RTX 3090, however many blocks run in parallel.
* **Throughput:** good throughput needs hundreds of blocks in flight. Classic Fast reaches ~5.4 GB/s
  on a 32 MB DLL, below the 24-thread CPU path (~22 GB/s).
* **Ratio:** 16-bit offsets and the 64 KiB block cap also limit ratio on large asset packs.

## 2. Options considered

| | A. 32 independent sub-streams per block | B. Single stream, parallel parse + parallel resolve (**chosen**) |
|---|---|---|
| Layout | each block cut into 32 output segments, one independent LZ stream each (lane *i* decodes segment *i*) | one LZ stream per block; token stream encoded so that every per-token cursor is a prefix sum |
| LZ window | segment only: 2 KiB @ 64 KiB blocks, 8 KiB @ 256 KiB | whole block (up to 256 KiB, 24-bit offsets) |
| GPU work balance | per segment, uneven (a literal-heavy segment is slower) | per output word, even (one long match is split over all threads) |
| Decoder complexity | the classic serial decoder per lane | prefix-sum parse + dependency resolution (below) |
| **Measured ratio** (nvcuvid.dll 32 MB, classic Fast = 2.747) | **1.956** @ 64 KiB (−29 %), **2.367** @ 256 KiB (−14 %) | **2.746** @ 64 KiB (−0.04 %), **2.934** @ 256 KiB (+6.8 %) |
| **Measured ratio** (Windows SDK `um` headers 64 MB, classic = 5.204) | **2.688** (−48 %), **3.673** (−29 %) | **5.195** (−0.2 %), **5.780** (+11 %) |

Option A gives away a third to a half of the ratio on real data, which defeats the purpose of a
compressed asset pack. A GDeflate-style lane interleaving of the *bit stream* only parallelises
entropy decoding (the rANS streams already are 32-way). The LZ copy stage still has to be resolved
cooperatively, which is option B's job. **Option B was chosen** and is now implemented for every
profile.

## 3. Container

Same container as the classic layout ([FormatSpec.md](FormatSpec.md)): 48-byte `FrameHeader`,
32-byte `BlockDesc` directory, 4-byte aligned payloads, same checksums. Differences:

* `magic1 = 0x0200444C`: container version byte 2 (`FrameLayout::Parallel`; `FrameLayout::Classic` is
  version byte 1). Decoders accept both, and `FrameInfo::layout` reports which one a frame uses.
* `blockSize` ∈ {16, 32, 64, 128, 256} KiB (`isValidBlockSizeForLayout`). The default
  `DecodeLimits::maxBlockSize` is 262144; classic frames stay capped at 64 KiB by their format.
* All profiles (Fast, Balanced, Structured, Texture, Auto) and all block modes are allowed. A block
  mode's payload is the **parallel variant** of that mode (sections 4–6). StoredRaw is unchanged.
* Encoders keep the zero-expansion rule (StoredRaw fallback) and `minSavingsPercent`.

## 4. Fast payload (`ParallelFastCodec`)

```text
ParallelFastBlockHeader (32 B): tokenCount, literalCount, matchCount, ext8Count,
                                ext16Count, offsetWidth (2|3), reserved0 = 0, reserved1 = 0
offsets  [matchCount * offsetWidth bytes, little-endian]   padded to 4
ext16    [ext16Count * u16]                                 padded to 4
tokens   [tokenCount]
ext8     [ext8Count]
literals [literalCount]
```

The payload must end exactly after the literals (`compressedSize` is exact).

Token: the high nibble L gives the literal run, the low nibble M gives the match (M = 0 means no match).

* `litLen = L` when L < 15. Otherwise read one ext8 byte `e`: `litLen = 15 + e` when `e < 255`, and
  `270 + ext16` when `e == 255` (one ext16 word). Maximum 65805.
* `matchLen = 0` when M = 0, `M + 3` when M < 15. Otherwise read one ext8 byte `e`: `18 + e` when
  `e < 255`, and `273 + ext16` when `e == 255`. Maximum 65808.
* The literal extension is consumed before the match extension. Each match consumes the next offset;
  the offset must satisfy `1 <= offset <= position of the first match byte`.
* Every token emits at least one byte (`litLen + matchLen >= 1`). Output positions therefore strictly
  increase, which the GPU token search relies on.
* All streams must be fully consumed, and the output must be exactly the block's size.

Compared with classic Fast, the 255-continuation chains are gone. The number of ext8 / ext16 entries
a token consumes is known from its nibbles and its ext8 values. Every cursor (ext8, ext16, offset,
literal, output position) is therefore an exclusive prefix sum of token-local values.

Encoder (`encodeParallelFastBlock`): the same greedy hash parse as classic Fast (12-bit hash for
blocks ≤ 64 KiB, identical parse; 14-bit above). Literal runs longer than 65805 bytes become
literal-only tokens; matches longer than 65808 bytes become several tokens with the same offset
(every chunk ≥ 4 bytes). Blocks > 64 KiB are encoded twice, with a full-block window (3-byte offsets)
and with a 64 KiB window (2-byte offsets), and the smaller payload is kept.

## 5. Balanced payload (`encodeParallelBalancedBlock` / `decodeParallelBalancedBlock`)

Same structure as classic Balanced: `BalancedBlockHeader` (48 B), four 32-way rANS streams (literals,
literal-length codes, match-length codes, offset codes) and a raw extra-byte stream, 3 repeat offsets
(initial 1, 4, 8). Differences:

* The window is the whole block (≤ 256 KiB), with 24-bit extension payloads:
  * literal-length code 255 → `255 + u24`;
  * match-length code 255 → `258 + u24`;
  * offset code 255 → `u24` offset.
  Offset codes 195..254 keep their `u8` extra byte.
* The extra bytes a sequence consumes follow from its three codes alone:
  `3·[ll = 255] + 3·[ml = 255] + (oc = 255 ? 3 : oc ≥ 195 ? 1 : 0)`. The extra-stream cursor is
  therefore a prefix sum.
* The encoder uses the classic parsers (fast hash, lazy hash chain, optimal DP) with 32-bit positions,
  a 16-bit hash for blocks > 64 KiB, and costs that account for the 24-bit extensions. For classic
  frames these parsers produce exactly the same output as before.

**Repeat offsets in parallel.** The state (rep0, rep1, rep2) is updated sequentially, but each
sequence applies a function to the triple:
* code 0 → identity;
* code 1 → (r1, r0, r2);
* code 2 → (r2, r0, r1);
* explicit offset X → (X, r0, r1).

Each slot of such a function is either an input slot or a constant. These functions compose
associatively, so the state before every sequence of a round of 32 is one exclusive scan over 32
lanes (5 shuffle steps per slot).

## 6. Structured and Texture payloads

Headers, filters and stream split are unchanged (DeltaZigZag / BitPackRle / ByteShuffle, BC1 / BC4 /
BC5 / BC7 / ASTC). The inner payload (`innerMode` Fast or Balanced) is the parallel Fast / Balanced
payload of sections 4–5, and `filteredSize ≤ blockSize + 4096`. `Profile::Auto` picks among the
parallel candidates per block, with the same rules as in the classic layout.

## 7. GPU decoders

Four shaders, one workgroup per block, sharing the engine `shaders/cyfold/ParallelLzEngine.slang`.
Each shader is compiled twice:
* **128 threads** (4 × 32-lane warps, the Vulkan minimum), `Decode*.cs.spv`;
* **256 threads** (8 warps), `Decode*256.cs.spv`.

`VulkanRunner` uses 256 threads when `maxComputeWorkGroupInvocations` and `maxComputeWorkGroupSize[0]`
are ≥ 256 and the 256-thread SPIR-V is present. `VulkanRunnerConfig::parallelWorkgroupSize` forces 128
or 256; `GpuPlanOptions::parallelWorkgroupSize` and `GpuDispatch::workgroupSize` carry the choice for
other integrations. All phases of a block alias one groupshared pool (≤ 26.1 KiB):
* the four rANS tables;
* then the LZ token records and resolve entries;
* then the Structured filter scratch.

| Shader | Blocks | Scratch |
|---|---|---|
| `DecodeParallelFast` | StoredRaw, Fast | none |
| `DecodeParallelBalanced` | Balanced | 5 slots of `blockSize + 4096` |
| `DecodeParallelStructured` | Structured (classic `DecodeStructured.slang` compiled with `-DCYFOLD_PARALLEL_LAYOUT`) | same |
| `DecodeParallelTexture` | Texture (classic `DecodeTexture.slang` compiled with `-DCYFOLD_PARALLEL_LAYOUT`) | same |

The scratch stride comes from the push constants (`gpuScratchBytesPerBlock`). The shaders bound
every scratch access by `stride / 5`, whatever value the host passes.

LZ blocks are processed in chunks of up to 512 tokens (Fast tokens or Balanced sequences):

1. **Preload:** the chunk's per-token bytes are loaded into groupshared in one round of independent
   loads:
   * Fast: token, ext8 and offset bytes;
   * Balanced: the three code bytes, read from the rANS scratch slots.
2. **Parse:** 32 tokens per round, one per lane. Exclusive scans give every token its stream cursors
   (Fast: four scans; Balanced: two scans + the repeat-offset scan). Every warp computes the same
   parse redundantly (lane = tid & 31), so running totals are uniform across the workgroup without
   cross-warp reductions. Warp 0 stores the token records (output start, match start, literal index,
   offset). Balanced's trailing literals are one final literal-only token.
3. **Resolve:** the chunk's output is produced in steps of 2 words per thread (1 KiB with 128 threads,
   2 KiB with 256). Each thread owns whole
   32-bit words, so there are no byte write races, and one long match is spread over all threads.
   Each byte takes exactly one hop and becomes one of:
   * a literal byte;
   * a copy of a byte that is already final (an earlier step, read back from the destination); the
     periodic formula `q = ms − off + (p − ms) mod off` resolves self-overlapping matches in one hop;
   * a pointer to a byte of the current step.

   Pointers always go strictly backwards, so **pointer jumping** (each round replaces an entry by its
   target's entry) resolves every chain in ≤ log2(step bytes) + 1 rounds (11 / 12), whatever the data. Entries are 16-bit and
   double-buffered, with one barrier per round.
4. **Destinations:** the destination is `gOutput` (Fast, Balanced) or the scratch staging slot
   (Structured / Texture inner payloads, followed by the unchanged inverse filters / reassembly). The
   literals are read from `gCompressed` (Fast) or from the rANS literal slot (Balanced).

**rANS.** The four rANS streams of a Balanced payload (literals, literal-length, match-length and
offset codes) are decoded **concurrently**: warp *k* decodes stream *k* with its 32 interleaved
states, and with 256 threads warps 4–7 only take part in the barriers. Validation and error codes are
those of the classic decoder.

The tables are built in parallel:
* thread *k* validates stream *k*'s sorted (symbol, frequency) entries and computes their cumulative
  frequencies (≤ 256 steps);
* the 4 × 4096 slot fills (slot → symbol) run on the whole workgroup, each thread packing four slots
  per word after a binary search over the cumulative frequencies.

Raw and single-symbol streams are plain parallel copies / fills.

**Structured inverse filters** (bit-exact with the CPU, including odd element counts and tail bytes):
* *ByteUnshuffle*: one output word per thread (as in the classic shader).
* *BitPackRle*: a group's size follows from its control byte (`0x80` → RLE value, else bit width ×
  group length), so the groups are located sequentially. Thread 0 does this walking only control
  bytes, in 4 KiB windows staged in groupshared, batches of 1024 groups; it performs the same
  validation as the CPU. The workgroup then unpacks every located group in parallel, one output word
  per item (two elements for stride 2).
* *DeltaZigZag*: a prefix sum per element lane (u16, u32, u64 with carry, or 4 × u32 lanes for
  strides 2 / 4 / 8 / 16). Each thread sums a contiguous range, a workgroup scan gives every range its
  start value, and each thread rewrites its range.

**Design findings (Fast, RTX 3090 at P0 clocks, 1 MiB request = 16 blocks of 64 KiB):**

| Variant | Kernel time / request |
|---|---|
| classic (lane 0 serial) | 5.1 ms |
| 32 threads, chase source bytes through the token table | 3.95 ms |
| 128 threads + groupshared preload | 3.6 ms (the unbounded chase took 3.3 ms of 3.76) |
| one hop + pointer jumping | 1.39 ms, 1.18 ms with incremental token search |
| 16 KiB ring cache → none | same latency; full-file throughput 10 → 18 GB/s (occupancy) |

The classic 16 KiB ring cache makes sense for one serial lane. For the parallel decoder, sizes from
16 KiB down to 1 KiB gave identical latency (reads of final bytes hit L1/L2 off the critical path).
Removing the ring halved the groupshared footprint, so larger windows cost nothing on the GPU side.

**Security.** The shaders re-validate every count, cursor, offset, code and scratch bound against the
same rules as the CPU decoders, using 32-bit overflow-free arithmetic:
* Fast running totals stay below 2^22 and Balanced totals below 2^31 before any comparison, and
  blocks are ≤ 2^18 bytes.
* Every loop is bounded (≤ 11 jumping rounds, bounded token searches), and every barrier is reached in
  uniform control flow.
* The parallel shaders check the frame's version byte (2); the classic shaders reject anything but 1
  (error code 16).

The GPU tests require the shaders to accept and reject **exactly** the frames the CPU accepts and
rejects, for every profile: random mutations of every profile's payloads, plus crafted hostile
header fields. Accepted frames must decode to identical output.

**Portability (subgroups).** Subgroup operations are used only when every subgroup is exactly one
aligned 32-lane warp. Otherwise a groupshared fallback runs (scans, the repeat-offset scan, any-lane
votes and the rANS byte pack). Both the classic and the parallel shaders are verified bit-exact on Mesa
lavapipe (llvmpipe, 8-lane subgroups) as well as on the RTX 3090.

## 8. Measurements

RTX 3090, 24-thread CPU, level 5, `cyfold_parallel_layout_bench` (section 10). The payload format did not
change, so ratios and CPU speeds are those of the first parallel-layout measurement.

GPU columns compare three decoders:
* **before**: the first parallel-layout decoder (128 threads, rANS streams decoded one after the
  other, lane-0 Structured filters);
* **128**: the current decoder at 128 threads (concurrent rANS streams, parallel tables and filters);
* **256**: the current decoder at 256 threads (`VulkanRunner`'s automatic choice on this GPU).

"GPU GB/s" decodes the whole corpus as one frame. "1 MiB request" is the kernel time of a 1 MiB frame
taken from the middle of the corpus. Classic rows are unchanged. CPU multi-thread figures vary by
±15–25 % from run to run; compare ratios and GPU columns first.

**nvcuvid.dll (32 MB)**

| Profile / layout | Ratio | CPU 24T GB/s | GPU GB/s: before / 128 / 256 | 1 MiB request: before / 128 / 256 |
|---|---|---|---|---|
| Fast / classic 64K | 2.747 | 25.1 | 5.42 | 5.11 ms |
| Fast / parallel 64K | 2.746 | 16.5 | 17.22 / 18.75 / **12.35** | 1.25 / 1.32 / **1.01** ms |
| Fast / parallel 256K | 2.934 | 25.8 | 6.42 / 6.38 / **7.51** | 4.55 / 4.55 / **3.85** ms |
| Balanced / classic 64K | 3.967 | 13.9 | 1.62 | 5.72 ms |
| Balanced / parallel 64K | 3.909 | 14.4 | 5.08 / 6.15 / **6.61** | 1.99 / 1.44 / **1.18** ms |
| Balanced / parallel 256K | 4.557 | 13.7 | 3.63 / 4.31 / **4.80** | 5.68 / 4.82 / **4.20** ms |
| Auto / classic 64K | 3.977 | 15.1 | 1.52 | 5.67 ms |
| Auto / parallel 64K | 3.918 | 14.9 | 4.20 / 5.31 / **6.21** | 1.97 / 1.53 / **1.21** ms |
| Auto / parallel 256K | 4.571 | 9.2 | 2.22 / 3.07 / **3.57** | 5.68 / 4.82 / **4.21** ms |

**Windows SDK `um` headers (64 MiB)**

| Profile / layout | Ratio | CPU 24T GB/s | GPU GB/s: before / 128 / 256 | 1 MiB request: before / 128 / 256 |
|---|---|---|---|---|
| Fast / classic 64K | 5.204 | 32.1 | 4.68 | 4.59 ms |
| Fast / parallel 64K | 5.195 | 33.4 | 21.44 / 17.96 / **20.44** | 1.07 / 1.10 / **0.88** ms |
| Fast / parallel 256K | 5.780 | 35.0 | 14.34 / 14.26 / **14.37** | 3.89 / 3.92 / **3.14** ms |
| Balanced / classic 64K | 7.258 | 26.6 | 2.91 | 5.68 ms |
| Balanced / parallel 64K | 7.138 | 23.4 | 13.19 / 11.74 / **13.82** | 1.54 / 1.31 / **1.16** ms |
| Balanced / parallel 256K | 8.895 | 23.0 | 5.95 / 6.84 / **7.90** | 5.03 / 4.34 / **3.67** ms |
| Auto / classic 64K | 7.258 | 26.5 | 2.92 | 5.67 ms |
| Auto / parallel 64K | 7.138 | 26.6 | 13.04 / 11.42 / **12.24** | 1.66 / 1.35 / **1.14** ms |
| Auto / parallel 256K | 8.895 | 23.0 | 6.05 / 6.82 / **7.94** | 4.79 / 4.35 / **3.64** ms |

**BC1 (32 MiB)**

| Profile / layout | Ratio | CPU 24T GB/s | GPU GB/s: before / 128 / 256 | 1 MiB request: before / 128 / 256 |
|---|---|---|---|---|
| Texture / classic 64K | 2.056 | 10.7 | 1.98 | 7.23 ms |
| Texture / parallel 64K | 2.046 | 11.0 | 7.66 / 6.71 / **7.69** | 2.31 / 1.83 / **1.66** ms |
| Texture / parallel 256K | 2.165 | 9.9 | 3.67 / 4.33 / **4.72** | 7.93 / 6.83 / **6.12** ms |
| Auto / classic 64K | 1.957 | 10.2 | 1.93 | 7.65 ms |
| Auto / parallel 64K | 1.925 | 10.3 | 5.49 / 6.14 / **6.33** | 2.68 / 2.09 / **1.98** ms |
| Auto / parallel 256K | 1.981 | 10.0 | 3.46 / 4.06 / **4.33** | 8.72 / 7.57 / **6.86** ms |

**BC5 (32 MiB)**

| Profile / layout | Ratio | CPU 24T GB/s | GPU GB/s: before / 128 / 256 | 1 MiB request: before / 128 / 256 |
|---|---|---|---|---|
| Texture / classic 64K | 1.279 | 10.3 | 1.88 | 8.97 ms |
| Texture / parallel 64K | 1.275 | 12.4 | 5.88 / 7.48 / **8.02** | 2.76 / 2.14 / **1.80** ms |
| Texture / parallel 256K | 1.317 | 9.5 | 3.51 / 4.20 / **4.60** | 8.28 / 7.12 / **6.48** ms |
| Auto / classic 64K | 1.268 | 14.2 | 1.28 | 8.85 ms |
| Auto / parallel 64K | 1.261 | 14.3 | 5.37 / 4.72 / **6.65** | 2.67 / 2.00 / **1.80** ms |
| Auto / parallel 256K | 1.289 | 6.3 | 3.37 / 3.98 / **4.30** | 8.08 / 6.99 / **6.37** ms |

**BC7 (5.3 MiB)**

| Profile / layout | Ratio | CPU 24T GB/s | GPU GB/s: before / 128 / 256 | 1 MiB request: before / 128 / 256 |
|---|---|---|---|---|
| Texture / classic 64K | 1.480 | 16.7 | 1.11 | 3.61 ms |
| Texture / parallel 64K | 1.479 | 16.1 | 3.45 / 4.11 / **5.32** | 1.07 / 0.89 / **0.68** ms |
| Texture / parallel 256K | 1.543 | 9.1 | 0.89 / 1.01 / **1.16** | 5.74 / 5.05 / **4.41** ms |
| Auto / classic 64K | 1.489 | 14.1 | 1.03 | 4.94 ms |
| Auto / parallel 64K | 1.475 | 13.9 | 3.58 / 4.39 / **5.21** | 1.44 / 1.06 / **0.85** ms |
| Auto / parallel 256K | 1.500 | 9.9 | 0.84 / 0.96 / **1.07** | 6.22 / 5.55 / **4.87** ms |

**half-float render target (28 MiB)**

| Profile / layout | Ratio | CPU 24T GB/s | GPU GB/s: before / 128 / 256 | 1 MiB request: before / 128 / 256 |
|---|---|---|---|---|
| Structured / classic 64K | 1.321 | 9.7 | 1.55 | 8.61 ms |
| Structured / parallel 64K | 1.313 | 9.7 | 2.80 / 7.76 / **8.07** | 4.57 / 1.50 / **1.19** ms |
| Structured / parallel 256K | 1.364 | 7.4 | 0.97 / 3.96 / **4.40** | 18.58 / 6.72 / **5.95** ms |
| Auto / classic 64K | 1.648 | 9.6 | 1.77 | 7.81 ms |
| Auto / parallel 64K | 1.648 | 9.8 | 6.01 / 7.13 / **7.42** | 2.14 / 1.75 / **1.50** ms |
| Auto / parallel 256K | 1.676 | 9.1 | 3.10 / 3.61 / **4.07** | 7.61 / 6.76 / **5.89** ms |

**synthetic float32 SoA (16 MiB)**

| Profile / layout | Ratio | CPU 24T GB/s | GPU GB/s: before / 128 / 256 | 1 MiB request: before / 128 / 256 |
|---|---|---|---|---|
| Structured / classic 64K | 4.185 | 14.7 | 2.98 | 4.78 ms |
| Structured / parallel 64K | 4.181 | 14.1 | 6.30 / 8.90 / **11.56** | 2.09 / 0.90 / **0.70** ms |
| Structured / parallel 256K | 5.091 | 11.6 | 1.92 / 4.17 / **5.36** | 7.12 / 3.54 / **2.84** ms |
| Auto / classic 64K | 4.185 | 14.3 | 2.98 | 4.79 ms |
| Auto / parallel 64K | 4.181 | 13.7 | 6.34 / 8.91 / **11.10** | 2.10 / 0.88 / **0.69** ms |
| Auto / parallel 256K | 5.091 | 12.2 | 1.92 / 4.16 / **5.42** | 7.13 / 3.56 / **2.84** ms |

**synthetic uint16 indices (16 MiB)**

| Profile / layout | Ratio | CPU 24T GB/s | GPU GB/s: before / 128 / 256 | 1 MiB request: before / 128 / 256 |
|---|---|---|---|---|
| Structured / classic 64K | 6.042 | 7.9 | 2.04 | 7.66 ms |
| Structured / parallel 64K | 6.042 | 8.3 | 3.36 / 5.72 / **6.42** | 4.52 / 1.21 / **1.06** ms |
| Structured / parallel 256K | 6.883 | 7.5 | 0.95 / 3.45 / **4.05** | 16.35 / 4.66 / **3.95** ms |
| Auto / classic 64K | 4.134 | 8.0 | 1.92 | 7.11 ms |
| Auto / parallel 64K | 4.116 | 8.0 | 4.76 / 4.61 / **5.10** | 2.92 / 1.57 / **1.33** ms |
| Auto / parallel 256K | 4.597 | 7.2 | 1.47 / 2.64 / **3.19** | 9.99 / 5.99 / **5.02** ms |

**Summary**

* **Latency of a 1 MiB request (64 KiB blocks), before → now (256 threads):**
  * Fast: 1.25 → 1.01 ms (code), 1.07 → 0.88 ms (headers);
  * Balanced: 1.99 → 1.18 ms, 1.54 → 1.16 ms;
  * Texture: 2.31 → 1.66 ms (BC1), 2.76 → 1.80 ms (BC5), 1.07 → 0.68 ms (BC7);
  * Structured: 4.57 → 1.19 ms (render target), 2.09 → 0.70 ms (float SoA), 4.52 → 1.06 ms (indices).
  Against the classic layout, a 1 MiB request now decodes **4.4–7.2×** faster on every profile.
* **256 KiB blocks:** latency drops 15–19 % for Fast and 26–27 % for Balanced, and 2.5–4× for
  Structured: 18.6 → 5.9 ms on the render target, 7.1 → 2.8 ms on float SoA, 16.4 → 3.9 ms on
  indices.
  * The 256-thread workgroups halve the resolve steps but not the parse: tokens are still parsed 32
    per round, redundantly in every warp. Large Fast blocks are therefore parse-bound and gain only
    about 1.2× from 256 threads. 64 KiB blocks remain the latency choice; 256 KiB blocks are the ratio
    choice.
* **Throughput:** the concurrent rANS and parallel filters raise Balanced, Texture and Structured
  throughput by up to 2.9× (Structured render target 2.8 → 8.1 GB/s).
  * At 128 threads, Balanced / Auto on headers and Texture on BC1 lose 11–12 %. Those shaders now
    reserve 26 KiB of groupshared for the four rANS tables, which lowers occupancy. Fast's footprint
    did not change, so its differences at 128 threads (−16 % to +9 %) are run-to-run variation.
  * 256-thread workgroups recover most of that (within 6 % of before, or above). The exception is
    Fast on the DLL: 18.8 GB/s at 128 threads vs 12.4 at 256. Throughput-bound consumers of
    Fast-only frames can force `parallelWorkgroupSize = 128`.

## 9. Limits

* **Per-block latency grows with block size:** a block's resolve steps run one after the other, so
  per-block time grows about linearly with block size (256-thread workgroups halve the step count; see
  section 8). Few large blocks also under-fill the GPU. For latency-sensitive streaming use 64 KiB
  blocks; use 256 KiB for ratio when enough blocks are in flight.
* **Remaining sequential parts:**
  * the token / sequence parse handles 32 tokens per round (redundantly in every warp), so it does not
    speed up with 256 threads; large Fast blocks are parse-bound;
  * each rANS stream is decoded by one warp (32 interleaved states), so a block's rANS time is that of
    its longest stream, usually the literals;
  * the BitPackRle group walk is sequential (control bytes only, from groupshared);
  * the inverse DeltaZigZag needs two passes over its input.
* **Anti-bomb limit:** all-zero 256 KiB blocks compress to about 70 bytes (~4000:1), above the default
  `DecodeLimits::maxExpansionRatio` (1024). Frames of mostly constant data need a higher limit
  (the tests use 0 = disabled for those corpora).
* **CPU decode** of the parallel layout runs at the classic speed (same copy primitives). It is not
  faster: the layout targets the GPU.
* **Hardware coverage:** all GPU suites (classic and parallel shaders, 128 and 256 threads) pass on:

  | GPU | Subgroup size | Path |
  |---|---|---|
  | NVIDIA RTX 3090 (Ampere) | 32 | subgroup shuffles |
  | AMD Radeon iGPU (RDNA2, Ryzen 7900X) | 64 | groupshared fallback |
  | Qualcomm Adreno 740 (Meta Quest 3, Android 14) | 64 | groupshared fallback |
  | Mesa llvmpipe / lavapipe | 8 | groupshared fallback |

  Intel GPUs were not run.
* **Adreno driver workaround:** the Adreno 740 driver miscompiles byte reads at addresses of the form
  `base + i * stride + c` (e.g. `cyfold::readU8RW`). It folds `((x + c) >> 2)` into `(x >> 2) + (c >> 2)`,
  which is wrong whenever the addition carries into bit 2, so the byte is taken from the previous word.
  The Texture reassembly (classic and parallel) therefore reads every record with aligned word loads
  only and extracts the bytes with shifts. Keep that pattern for new strided byte reads.
* **Shared flags are written atomically:** several threads may publish the same value to one
  groupshared word (`s_pendStamp`, the `warpsAreSubgroups` flag). Plain concurrent stores, even of
  an identical value, are a data race under the Vulkan memory model (undefined behaviour), so these
  writes use `InterlockedExchange` / `InterlockedAnd`. The GPU-assisted validation race detector
  found the original plain stores; the change has no measurable cost (RTX 3090, Fast and Balanced).
  Keep any new "any thread sets the flag" pattern atomic.
* **Vulkan validation:** both GPU suites pass with `VK_LAYER_KHRONOS_validation` (1.4.367) with 0
  errors under core validation, synchronization validation and GPU-assisted validation (descriptor,
  buffer-address and shader-sanitizer instrumentation) on the RTX 3090 and the AMD iGPU, plus the
  shared-memory data-race detector on the AMD iGPU (groupshared fallback path). On the RTX 3090 the
  race detector's own instrumentation hangs every parallel dispatch (`VK_ERROR_DEVICE_LOST`, even
  for one 16 KiB block that normally decodes in 0.3 ms), while all other GPU-AV checks pass: disable
  it there with `VK_KHRONOS_VALIDATION_GPUAV_SHARED_MEMORY_DATA_RACE=false`. Best-practices mode only
  reports small dedicated buffer allocations (the runner's grow-only buffer cache, one-time cost).

## 10. Reproducing

```text
cmake -S . -B build/gpu -DCYFOLD_BUILD_TESTS=ON -DCYFOLD_BUILD_GPU_TESTS=ON -DCYFOLD_BUILD_MEASUREMENTS=ON \
      -DCYFOLD_SLANG_DIR=<slang sdk>
cmake --build build/gpu --config Release
ctest --test-dir build/gpu -C Release   # includes cyfold_parallel_layout_regression and cyfold_gpu_parallel_layout_regression
build/gpu/Release/cyfold_parallel_layout_bench code=<dll> text=<dir of headers> bc1=<bc1> bc5=<bc5> bc7=<bc7> \
      f16=<half-float render target> f32syn idxsyn
```

`CYFOLD_BENCH_WG=128|256` forces the parallel shaders' workgroup size (default: automatic).

Hosts without `slangc` (e.g. Linux running lavapipe) can configure with
`-DCYFOLD_PREBUILT_SHADER_DIR=<dir with Decode*.cs.spv>` and run the GPU tests with
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`.

GPU timings use `VulkanRunnerConfig::benchmarkRepeats`. Each timed submission repeats the decode
back to back (32×) after a 0.5 s warm-up, so the GPU stays at its P0 clocks; isolated millisecond-long
submissions run at P5 / P8 clocks (memory at 810 or 405 MHz) and skew timings by 2–3×. GPU times are
per repetition, the best of 5 submissions. CPU times are the best of 3 (1 thread) or 10 (24 threads)
runs. Block checksums are disabled to time the codec alone.
