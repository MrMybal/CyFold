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

Four shaders, one 128-thread workgroup (4 × 32-lane warps) per block, sharing the engine
`shaders/cyfold/ParallelLzEngine.slang` (~21 KiB groupshared):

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
3. **Resolve:** the chunk's output is produced in steps of 256 words (1 KiB). Each thread owns whole
   32-bit words, so there are no byte write races, and one long match is spread over all threads.
   Each byte takes exactly one hop and becomes one of:
   * a literal byte;
   * a copy of a byte that is already final (an earlier step, read back from the destination); the
     periodic formula `q = ms − off + (p − ms) mod off` resolves self-overlapping matches in one hop;
   * a pointer to a byte of the current step.

   Pointers always go strictly backwards, so **pointer jumping** (each round replaces an entry by its
   target's entry) resolves every chain in ≤ 11 rounds, whatever the data. Entries are 16-bit and
   double-buffered, with one barrier per round.
4. **Destinations:** the destination is `gOutput` (Fast, Balanced) or the scratch staging slot
   (Structured / Texture inner payloads, followed by the unchanged inverse filters / reassembly). The
   literals are read from `gCompressed` (Fast) or from the rANS literal slot (Balanced).

**rANS.** The Balanced rANS streams are decoded by lanes 0..31 exactly as in the classic decoder (same
validation and error codes); the other warps only take part in the barriers.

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

RTX 3090, 24-thread CPU, level 5, `cyfold_parallel_layout_bench` (section 10). Columns:
* ratio;
* CPU decode with 1 thread and with 24 threads (GB/s);
* GPU kernel throughput decoding the whole corpus as one frame (GB/s);
* GPU kernel time of one 1 MiB streaming request (a frame of 1 MiB from the middle of the corpus).

CPU multi-thread figures vary by ±15–25 % from run to run on this machine; compare GPU columns and
ratios first.

**nvcuvid.dll (32,166,632 B)**

| Profile / layout | Ratio | CPU 1T | CPU 24T | GPU GB/s | GPU 1 MiB |
|---|---|---|---|---|---|
| Fast / classic 64K | 2.747 | 1.52 | 16.1 | 5.43 | 5.15 ms |
| Fast / parallel 64K | 2.746 | 1.43 | 14.8 | **17.22** | **1.26 ms** |
| Fast / parallel 256K | 2.934 | 1.39 | 13.6 | 6.42 | 4.55 ms |
| Balanced / classic 64K | 3.967 | 0.75 | 8.0 | 1.75 | 5.74 ms |
| Balanced / parallel 64K | 3.909 | 0.82 | 11.0 | **5.08** | **1.99 ms** |
| Balanced / parallel 256K | **4.557** | 0.92 | 10.8 | 3.63 | 5.68 ms |
| Auto / classic 64K | 3.977 | 0.99 | 11.1 | 1.50 | 5.74 ms |
| Auto / parallel 64K | 3.918 | 0.71 | 7.8 | **4.20** | **1.97 ms** |
| Auto / parallel 256K | **4.571** | 0.65 | 7.1 | 2.22 | 5.68 ms |

**Windows SDK 10.0.22621 `um` headers (first 64 MiB of the sorted `*.h` files)**

| Profile / layout | Ratio | CPU 1T | CPU 24T | GPU GB/s | GPU 1 MiB |
|---|---|---|---|---|---|
| Fast / classic 64K | 5.204 | 1.74 | 16.4 | 4.63 | 4.61 ms |
| Fast / parallel 64K | 5.195 | 2.16 | 18.5 | **21.44** | **1.07 ms** |
| Fast / parallel 256K | 5.780 | 2.38 | 17.2 | 14.34 | 3.89 ms |
| Balanced / classic 64K | 7.258 | 1.82 | 18.2 | 2.91 | 5.66 ms |
| Balanced / parallel 64K | 7.138 | 1.83 | 22.4 | **13.19** | **1.54 ms** |
| Balanced / parallel 256K | **8.895** | 1.94 | 24.3 | 5.95 | 5.03 ms |
| Auto / classic 64K | 7.258 | 1.83 | 19.5 | 3.68 | 5.65 ms |
| Auto / parallel 64K | 7.138 | 1.97 | 23.6 | **13.04** | **1.66 ms** |
| Auto / parallel 256K | **8.895** | 1.83 | 18.7 | 6.05 | 4.79 ms |

**Textures (BC1 32 MiB, BC5 32 MiB, BC7 5.3 MiB)**

| Corpus | Profile / layout | Ratio | CPU 1T | CPU 24T | GPU GB/s | GPU 1 MiB |
|---|---|---|---|---|---|---|
| BC1 | Texture / classic 64K | 2.056 | 0.40 | 4.2 | 2.75 | 6.97 ms |
| BC1 | Texture / parallel 64K | 2.046 | 0.50 | 3.5 | **7.66** | **2.31 ms** |
| BC1 | Texture / parallel 256K | 2.165 | 0.49 | 4.3 | 3.67 | 7.93 ms |
| BC1 | Auto / classic 64K | 1.957 | 0.35 | 3.2 | 1.97 | 7.71 ms |
| BC1 | Auto / parallel 64K | 1.925 | 0.51 | 5.5 | 5.49 | 2.68 ms |
| BC1 | Auto / parallel 256K | 1.981 | 0.45 | 5.6 | 3.46 | 8.72 ms |
| BC5 | Texture / classic 64K | 1.279 | 0.83 | 10.0 | 1.89 | 8.91 ms |
| BC5 | Texture / parallel 64K | 1.275 | 0.62 | 6.8 | **5.88** | **2.76 ms** |
| BC5 | Texture / parallel 256K | 1.317 | 0.44 | 4.8 | 3.51 | 8.28 ms |
| BC5 | Auto / classic 64K | 1.268 | 0.69 | 6.9 | 1.29 | 8.75 ms |
| BC5 | Auto / parallel 64K | 1.261 | 0.90 | 10.8 | 5.37 | 2.67 ms |
| BC5 | Auto / parallel 256K | 1.289 | 0.75 | 8.2 | 3.37 | 8.08 ms |
| BC7 | Texture / classic 64K | 1.480 | 1.39 | 14.6 | 1.12 | 3.55 ms |
| BC7 | Texture / parallel 64K | 1.479 | 1.34 | 12.4 | **3.45** | **1.07 ms** |
| BC7 | Texture / parallel 256K | 1.543 | 0.86 | 6.1 | 0.89 | 5.74 ms |
| BC7 | Auto / classic 64K | 1.489 | 1.35 | 11.6 | 1.04 | 4.89 ms |
| BC7 | Auto / parallel 64K | 1.475 | 0.91 | 11.1 | 3.58 | 1.44 ms |
| BC7 | Auto / parallel 256K | 1.500 | 0.72 | 6.1 | 0.84 | 6.22 ms |

**Structured data (half-float render target 28 MiB; synthetic float32 SoA and uint16 indices, 16 MiB each)**

| Corpus | Profile / layout | Ratio | CPU 1T | CPU 24T | GPU GB/s | GPU 1 MiB |
|---|---|---|---|---|---|---|
| RT f16 | Structured s2 / classic 64K | 1.321 | 0.61 | 8.0 | 1.56 | 8.53 ms |
| RT f16 | Structured s2 / parallel 64K | 1.313 | 0.64 | 8.4 | **2.80** | **4.57 ms** |
| RT f16 | Structured s2 / parallel 256K | 1.364 | 0.47 | 5.9 | 0.97 | 18.58 ms |
| RT f16 | Auto / classic 64K | 1.648 | 0.62 | 8.8 | 1.78 | 7.81 ms |
| RT f16 | Auto / parallel 64K | 1.648 | 0.56 | 7.7 | **6.01** | **2.14 ms** |
| RT f16 | Auto / parallel 256K | 1.676 | 0.52 | 6.7 | 3.10 | 7.61 ms |
| f32 SoA | Structured s4 / classic 64K | 4.185 | 1.04 | 12.7 | 2.98 | 4.80 ms |
| f32 SoA | Structured s4 / parallel 64K | 4.181 | 1.05 | 13.3 | **6.30** | **2.09 ms** |
| f32 SoA | Structured s4 / parallel 256K | 5.091 | 0.93 | 10.9 | 1.92 | 7.12 ms |
| u16 idx | Structured s2 / classic 64K | 6.042 | 0.39 | 3.8 | 2.04 | 7.65 ms |
| u16 idx | Structured s2 / parallel 64K | 6.042 | 0.50 | 6.8 | **3.36** | **4.52 ms** |
| u16 idx | Structured s2 / parallel 256K | 6.883 | 0.49 | 5.4 | 0.95 | 16.35 ms |
| u16 idx | Auto / classic 64K | 4.134 | 0.52 | 7.6 | 1.92 | 7.09 ms |
| u16 idx | Auto / parallel 64K | 4.116 | 0.51 | 6.8 | 4.76 | 2.92 ms |
| u16 idx | Auto / parallel 256K | 4.597 | 0.53 | 5.4 | 1.47 | 9.99 ms |

(f32 SoA Auto equals Structured s4 at every layout.)

**Summary**

* **Ratio:** at 64 KiB the parallel layout is within 0 to −1.7 % of classic. Balanced loses up to
  1.7 %: the 24-bit extension payloads and the larger hash change its parse. With 256 KiB blocks it
  gains 3–23 %:
  * Balanced: +15 % on code, +23 % on headers;
  * Fast: +7 % / +11 %;
  * BC textures: +3–5 %;
  * Structured: +3–22 %.
* **GPU latency at 64 KiB:** a 1 MiB request is decoded **2.9–4.3× faster** for Fast, Balanced and
  Texture:
  * Fast: 5.2 → 1.3 ms (code), 4.6 → 1.1 ms (headers);
  * Balanced: 5.7 → 2.0 / 1.5 ms;
  * Texture: 7.0 → 2.3 ms (BC1), 8.9 → 2.8 ms (BC5), 3.6 → 1.1 ms (BC7);
  * Structured: only 1.7–2.3× faster, because its serial inverse filters remain. Auto
    (better ratio than Structured on the render target, so mostly other block modes) gets 3.6×.
* **GPU throughput at 64 KiB:** **1.6–4.6× higher**:
  * Fast: 5.4 → 17.2 GB/s (code), 4.6 → 21.4 GB/s (headers);
  * Balanced: 1.8 → 5.1 GB/s (code), 2.9 → 13.2 GB/s (headers);
  * Texture: 2.8–3.1×;
  * Structured: 1.6–2.1×.
  Fast and Balanced on text now reach the CPU's 24-thread range; on code, textures and Structured data
  the GPU is still below the CPU, limited by the 32-lane rANS phase and the lane-0 filters (section 9).
* **256 KiB blocks** are the ratio option. Per-block GPU time grows about linearly and few blocks fill
  the GPU poorly, so their GPU latency is back near classic (and worse for Structured, whose lane-0
  filters now run on 4× larger blocks).
* **CPU decode** is unchanged within noise. The layout targets the GPU.
* `Auto` at level 5 tries one Structured stride (4), so on u16 indices it stays below Structured with
  stride 2. This behaviour predates the parallel layout and is the same in both layouts.

## 9. Limits

* **Per-block latency grows with block size:** a block's resolve steps run one after the other, so
  64 / 128 / 256 KiB blocks take about 1.2 / 2.4 / 4.5 ms each. Few large blocks also under-fill the
  GPU. For latency-sensitive streaming use 64 KiB blocks; use 256 KiB for ratio when enough blocks are
  in flight. A 256-thread variant (where `maxComputeWorkGroupInvocations` allows) would halve the step
  count.
* **Lane-0 phases remain:**
  * rANS decoding still uses 32 lanes (32 interleaved states);
  * the Structured inverse BitPackRle and DeltaZigZag filters are still serial (lane 0), as in the
    classic shader;
  * the rANS table build is serial.
  These now dominate parallel Balanced / Structured blocks.
* **Anti-bomb limit:** all-zero 256 KiB blocks compress to about 70 bytes (~4000:1), above the default
  `DecodeLimits::maxExpansionRatio` (1024). Frames of mostly constant data need a higher limit
  (the tests use 0 = disabled for those corpora).
* **CPU decode** of the parallel layout runs at the classic speed (same copy primitives). It is not
  faster: the layout targets the GPU.
* **Hardware coverage:** NVIDIA Ampere (RTX 3090) and llvmpipe (8 lanes). AMD wave64 and Intel /
  mobile GPUs take the fallback path but were not run.

## 10. Reproducing

```text
cmake -S . -B build/gpu -DCYFOLD_BUILD_TESTS=ON -DCYFOLD_BUILD_GPU_TESTS=ON -DCYFOLD_BUILD_MEASUREMENTS=ON \
      -DCYFOLD_SLANG_DIR=<slang sdk>
cmake --build build/gpu --config Release
ctest --test-dir build/gpu -C Release   # includes cyfold_parallel_layout_regression and cyfold_gpu_parallel_layout_regression
build/gpu/Release/cyfold_parallel_layout_bench code=<dll> text=<dir of headers> bc7=<bc7 blocks> f32syn idxsyn
```

Hosts without `slangc` (e.g. Linux running lavapipe) can configure with
`-DCYFOLD_PREBUILT_SHADER_DIR=<dir with Decode*.cs.spv>` and run the GPU tests with
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`.

GPU timings use `VulkanRunnerConfig::benchmarkRepeats`. Each timed submission repeats the decode
back to back (32×) after a 0.5 s warm-up, so the GPU stays at its P0 clocks; isolated millisecond-long
submissions run at P5 / P8 clocks (memory at 810 or 405 MHz) and skew timings by 2–3×. GPU times are
per repetition, the best of 5 submissions. CPU times are the best of 3 (1 thread) or 10 (24 threads)
runs. Block checksums are disabled to time the codec alone.
