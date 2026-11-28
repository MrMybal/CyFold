# `.cyfold` Format v2 — intra-block parallel LZ on the GPU

Status: **prototype** (Profile::Fast only), opt-in with `CompressOptions::formatVersion = 2`.
v1 stays the default; v1 frames decode exactly as before on CPU and GPU.

## 1. Problem

In v1 every block (≤ 64 KiB) is one sequential LZ stream. On the GPU, one 32-lane workgroup decodes
one block, and the LZ reconstruction (`DecodeFast.slang`, the LZ phase of `decodeBalancedPayload`)
runs on lane 0 while 31 lanes idle. One lane reaches ~13 MB/s, so:

* **Latency:** a streaming request of a few MB costs one whole serial block decode, about 5 ms on an
  RTX 3090, however many blocks run in parallel.
* **Throughput:** good throughput needs hundreds of blocks in flight. Fast reaches ~5.4 GB/s on a
  32 MB DLL, below the 24-thread CPU path (~22 GB/s).
* **Ratio:** 16-bit offsets and the 64 KiB block cap also limit ratio on large asset packs.

## 2. Options considered

| | A. 32 independent sub-streams per block | B. Single stream, parallel parse + parallel resolve (**chosen**) |
|---|---|---|
| Layout | each block cut into 32 output segments, one independent LZ stream each (lane *i* decodes segment *i*) | one LZ stream per block; token stream re-encoded so every per-token cursor is a prefix sum |
| LZ window | segment only: 2 KiB @ 64 KiB blocks, 8 KiB @ 256 KiB | whole block (up to 256 KiB, 24-bit offsets) |
| GPU work balance | per segment, uneven (a literal-heavy segment is slower) | per output word, even (one long match is split over all threads) |
| Decoder complexity | reuse of the v1 serial decoder per lane | prefix-sum parse + dependency resolution (below) |
| **Measured ratio** (nvcuvid.dll 32 MB, v1 Fast = 2.747) | **1.956** @ 64 KiB (−29 %), **2.367** @ 256 KiB (−14 %) | **2.746** @ 64 KiB (−0.04 %), **2.934** @ 256 KiB (+6.8 %) |
| **Measured ratio** (Windows SDK `um` headers 64 MB, v1 = 5.204) | **2.688** (−48 %), **3.673** (−29 %) | **5.195** (−0.2 %), **5.780** (+11 %) |

Option A gives away a third to a half of the ratio on real data, which defeats the purpose of a
compressed asset pack. A GDeflate-style lane interleaving of the *bit stream* only parallelises
entropy decoding (the v1 rANS streams already are 32-way). The LZ copy stage still has to be resolved
cooperatively, which is option B's job.

**Recommendation: option B.** It keeps the v1 ratio at equal block size, gains 7–11 % with 256 KiB
blocks, and its GPU decoder is 4× lower latency and 3.4× higher throughput than v1 (section 6).

## 3. Container (frame v2)

Same layout as v1 ([FormatSpec.md](FormatSpec.md)): 48-byte `FrameHeader`, 32-byte `BlockDesc`
directory, 4-byte aligned payloads, same checksums. Differences:

* `magic1 = 0x0200444C` (version byte 2). Decoders accept versions 1 and 2. `FrameInfo::formatVersion`
  reports it.
* `blockSize` ∈ {16, 32, 64, 128, 256} KiB (`isValidBlockSizeForLayout`). The default
  `DecodeLimits::maxBlockSize` is now 262144; v1 frames are still capped at 64 KiB by the format.
* The profile id must be `Fast` (0). Block modes are `StoredRaw` (0) or `Fast` (1, with a FastV2 payload).
  Any other mode is rejected by the directory parser (modes 2–4 are reserved for future v2 profiles).
* Encoders keep the zero-expansion rule (StoredRaw fallback) and `minSavingsPercent`.

## 4. FastV2 block payload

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
* All streams must be fully consumed, and the output must be exactly `uncompressedSize` bytes.

Compared with v1 Fast, the 255-continuation chains are gone. The number of ext8 / ext16 entries a
token consumes is known from its nibbles and its ext8 values. Every cursor (ext8, ext16, offset,
literal, output position) is therefore an exclusive prefix sum of token-local values, which is what
makes the parse parallel.

Encoder rules (`encodeParallelFastBlock`):

* Same greedy hash parse as v1 Fast; the hash is 12 bits for blocks ≤ 64 KiB (identical parse to v1)
  and 14 bits above that.
* Literal runs longer than 65805 bytes are split into literal-only tokens. Matches longer than 65808
  bytes are split into several tokens with the same offset, keeping every chunk ≥ 4 bytes.
* For blocks > 64 KiB the block is encoded twice: with a full-block window (3-byte offsets) and with
  a 64 KiB window (2-byte offsets). The smaller payload wins, so far matches are only paid for when
  they save more than one byte per match.

Ratio cost of the format itself, at equal parse: about +0.04 % (one more ext8 byte for 255 ≤ ext < 510,
plus the 32-byte header). The 128 / 256 KiB blocks then gain 4–11 % (table in section 6).

## 5. GPU decoder (`shaders/cyfold/DecodeParallelFast.slang`)

One workgroup of **128 threads** (4 × 32-lane warps) per block, no scratch buffer, **15.5 KiB groupshared**.
The block is processed in chunks of up to 512 tokens.

1. **Preload:** the chunk's token bytes, ext8 bytes and offsets are loaded into groupshared in one
   round of independent loads.
2. **Parse:** 32 tokens per round, one per lane. Four exclusive scans over shuffles give each token its
   ext8 / ext16 / offset / literal / output cursors. Every warp computes the same parse redundantly
   (lane = tid & 31), so every running total is uniform across the workgroup without cross-warp
   reductions. Warp 0 stores the token records (output start, match start, literal index, offset).
3. **Resolve:** the chunk's output is produced in steps of 256 words (1 KiB). Each thread owns whole
   32-bit words, so there are no byte write races, and one long match is spread over all threads.
   Each byte takes exactly one hop and becomes one of:
   * a literal byte;
   * a copy of a byte that is already final (an earlier step, read back from `gOutput`); the
     periodic formula `q = ms - off + (p - ms) % off` resolves self-overlapping matches (offset <
     length) in one hop;
   * a pointer to a byte of the current step.

   Pointers always go strictly backwards, so **pointer jumping** (each round replaces an entry by
   its target's entry) resolves every chain in ≤ 11 rounds, whatever the data. Entries are 16-bit
   and double-buffered, with one barrier per round. Whole-word fast paths cover literal runs and
   matches whose 4 source bytes are already final.
4. **Chunk boundaries:** a word split between two chunks is carried in a groupshared word.
   Barriers between steps use workgroup scope (`OpControlBarrier Workgroup Workgroup
   AcquireRelease|UniformMemory|WorkgroupMemory`), not `AllMemoryBarrierWithGroupSync`, which is
   device scope.

What the measurements changed in the design (RTX 3090, P0 clocks, 1 MiB request = 16 × 64 KiB blocks):

| Variant | Kernel time / request |
|---|---|
| v1 (lane 0 serial) | 5.1 ms |
| 32 threads, chase source bytes through the token table | 3.95 ms |
| 128 threads + groupshared preload | 3.6 ms (the unbounded chase took 3.3 ms of 3.76) |
| one hop + pointer jumping | 1.39 ms, 1.18 ms with incremental token search |
| 16 KiB ring cache → none | same latency; full-file throughput 10 → 18 GB/s (occupancy) |

**Ring cache.** The v1 16 KiB groupshared ring makes sense for a single serial lane. For the
parallel decoder, sizes of 16, 8, 4, 2 and 1 KiB gave identical latency: the reads that are already
final hit L1/L2 and are not on the critical path. Removing the ring halved the groupshared footprint
and lifted throughput 1.8×. Larger windows (24-bit offsets, 256 KiB blocks) therefore cost nothing
on the GPU side.

**Security.** The shader re-validates every count, cursor and offset against the same rules as the
CPU decoder, using 32-bit overflow-free arithmetic: running totals stay below 2^22 before any
comparison, and blocks are ≤ 2^18 bytes. Every loop is bounded (≤ 11 jumping rounds, bounded token
searches) and every barrier is reached in uniform control flow. The v2 shader checks the frame's
version byte (2), and the v1 shaders now reject non-v1 frames (error code 16). The GPU fuzz test
mutates FastV2 payloads and requires the GPU to accept and reject **exactly** the payloads the CPU
does, with identical output when accepted.

**Portability.** The shader needs `maxComputeWorkGroupInvocations ≥ 128` (Vulkan minimum) and
subgroup vote / ballot / shuffle. The parse uses shuffles when every subgroup is one aligned 32-lane
warp. Otherwise a groupshared fallback runs (correct by construction, but **not exercised on this
NVIDIA-only test machine**).

## 6. Measurements

RTX 3090 (P0 clocks, verified with `nvidia-smi`), 24-thread CPU, Profile::Fast level 5,
`cyfold_parallel_layout_bench`. "GPU GB/s" decodes the whole corpus as one frame. "GPU x MiB" is the
kernel time of one streaming request: a frame made from x MiB taken in the middle of the corpus.

**nvcuvid.dll (32,166,632 B)**

| Config | Ratio | Enc MB/s | CPU 1T GB/s | CPU 24T GB/s | GPU GB/s | GPU 1 MiB | GPU 4 MiB | GPU 16 MiB |
|---|---|---|---|---|---|---|---|---|
| v1 Fast 64K | 2.747 | 1357 | 2.00 | 21.6 | 5.38 | 5.18 ms | 5.41 ms | 5.90 ms |
| v2 Fast 64K | 2.746 | 1564 | 2.15 | 26.1 | **18.12** | **1.28 ms** | **1.33 ms** | **1.59 ms** |
| v2 Fast 128K | 2.873 | 933 | 2.22 | 24.7 | 11.62 | 2.39 ms | 2.41 ms | 2.59 ms |
| v2 Fast 256K | **2.934** | 1009 | 2.28 | 24.9 | 6.48 | 4.51 ms | 4.53 ms | 4.53 ms |
| option A, 64K (2 KiB windows) | 1.956 | | | | | | | |
| option A, 256K (8 KiB windows) | 2.367 | | | | | | | |

**Windows SDK 10.0.22621 `um` headers (first 64 MiB of the sorted `*.h` files)**

| Config | Ratio | Enc MB/s | CPU 1T GB/s | CPU 24T GB/s | GPU GB/s | GPU 1 MiB | GPU 4 MiB | GPU 16 MiB |
|---|---|---|---|---|---|---|---|---|
| v1 Fast 64K | 5.204 | 2873 | 3.31 | 30.4 | 4.61 | 4.63 ms | 4.68 ms | 4.92 ms |
| v2 Fast 64K | 5.195 | 2401 | 3.30 | 29.9 | **18.58** | **1.11 ms** | **1.10 ms** | **1.31 ms** |
| v2 Fast 128K | 5.600 | 1597 | 3.42 | 27.1 | 13.56 | 2.03 ms | 2.03 ms | 2.36 ms |
| v2 Fast 256K | **5.780** | 1657 | 3.55 | 32.6 | 14.39 | 3.87 ms | 3.88 ms | 4.41 ms |
| option A, 64K (2 KiB windows) | 2.688 | | | | | | | |
| option A, 256K (8 KiB windows) | 3.673 | | | | | | | |

Summary:

* **Ratio:** v2 at 64 KiB equals v1 (−0.04 % / −0.17 %). 256 KiB blocks gain +6.8 % on the DLL and
  +11 % on the headers.
* **GPU latency** of a streaming request drops **4.0–4.2×** at 64 KiB (5.2 → 1.3 ms, 4.6 → 1.1 ms).
* **GPU throughput** rises **3.4–4.0×** at 64 KiB (5.4 → 18.1 GB/s, 4.6 → 18.6 GB/s). It is still below
  the 24-thread CPU path on this machine (22–30 GB/s). The GPU path now wins on latency and on CPU
  time freed, but not yet on raw bandwidth.
* **CPU decode** is unchanged (v2 within noise of v1; CPU multi-thread numbers vary ±15 % run to run).
* **Large blocks** trade GPU latency for ratio: per-block decode time grows linearly with block size,
  and few large blocks under-fill the GPU (32 MiB = only 123 blocks of 256 KiB).

## 7. Limits and next steps

* **Profiles:** v2 only defines Fast. Balanced v2 would decode the four rANS symbol streams exactly
  as today (already 32-way), then feed the same parallel parse/resolve. Its repeat-offset state
  (rep0..2) is sequential, but each offset code is a function on the triple (permute, or insert a
  literal offset). Such functions compose associatively, so the resolved offsets are one
  log2(32)-step scan per round. Structured / Texture v2 would reuse FastV2 as their inner codec.
* **Large blocks:** the GPU decodes a block's steps sequentially, so per-block latency grows linearly
  (about 1.2 / 2.4 / 4.5 ms for 64 / 128 / 256 KiB). For latency-sensitive streaming use 64 KiB blocks.
  Use 256 KiB for ratio, and when enough blocks are in flight. A 256-thread variant
  (where `maxComputeWorkGroupInvocations` allows) would halve the step count.
* **CPU decode** of FastV2 runs at the same speed as v1 Fast (same wild-copy primitives).
* **Anti-bomb limit:** all-zero 256 KiB blocks compress to about 70 bytes (~4000:1), above the default
  `DecodeLimits::maxExpansionRatio` (1024). Frames that are mostly constant data need a higher limit
  (the tests use 0 = disabled for those corpora).
* **Not yet covered:** non-32 subgroup hardware (AMD wave64, Intel, mobile); the CLI has no
  `--format 2` switch yet.

## 8. Reproducing

```text
cmake -S . -B build/gpu -DCYFOLD_BUILD_TESTS=ON -DCYFOLD_BUILD_GPU_TESTS=ON -DCYFOLD_BUILD_MEASUREMENTS=ON \
      -DCYFOLD_SLANG_DIR=<slang sdk>
cmake --build build/gpu --config Release
ctest --test-dir build/gpu -C Release            # includes cyfold_parallel_layout_regression and cyfold_gpu_parallel_layout_regression
build/gpu/Release/cyfold_parallel_layout_bench <file-or-directory> ...
```

The bench sets `VulkanRunnerConfig::benchmarkRepeats = 64`. Each timed submission repeats the decode
back to back, so the GPU stays at its P0 clocks; isolated millisecond-long submissions run at
P5 / P8 clocks (memory at 810 or 405 MHz) and skew timings by 2–3×. Reported GPU times are per
repetition, the best of 5 submissions after a 0.3 s warm-up. CPU times are the best of 5 (1 thread)
or 10 (all threads) runs. Block checksums are disabled to time the codec alone.
