# CyFold Validation & Benchmarks

## Validation Matrix
| Suite | Target | Coverage |
| --- | --- | --- |
| Contracts | `cyfold_contracts` | `static_assert` 16B C++ ↔ Slang struct alignment, official XXH64 vectors, SIMD dispatch & parity, `maxCompressedSize`, `.cyfold` framing & random block access |
| Fast Profile | `cyfold_fast_regression` | Split-Stream LZ round-trip (levels 1..9), incompressible `StoredRaw` fallback, multi-thread determinism, Scalar == SSE2 == AVX2 == AVX-512 parity |
| Balanced Profile | `cyfold_balanced_rans_regression` | Standalone 32-way `Rans32` SIMD parity, LZ77 rep-offsets across Fast/Lazy/Optimal parsers (levels 1..9), ratio monotonicity (`Optimal >= Lazy >= Fast`) |
| Domain Profiles | `cyfold_domain_regression` | SIMD `ByteShuffle` 2/4/8/16B parity, `Structured` gain over `Balanced` on `float32`/`double64` LWC/`uint32` indices, `Texture` BC1/BC4/BC5/BC7/ASTC lossless & RDO PSNR |
| GPU Parity | `cyfold_gpu_parity_regression` | Headless Vulkan 1.3 on RTX 3090: **GPU == CPU bit-exact parity** on all 4 Slang shaders, mixed-mode (`Auto`) and multi-dispatch frames; crafted malicious frames rejected without device loss; 0 errors from `VK_LAYER_KHRONOS_validation` when the layer is installed (the test reports 0 if it is absent) |
| Security & Fuzz | `cyfold_security_fuzz_regression` | Exhaustive byte-by-byte truncation on all 4 profiles, crafted invalid `Rans32` tables (`sum != 4096`), invalid LZ offsets, OOM bombs, 4500+ bit-flip & random fuzz cases (also validated under ASan) |
| Runtime hardening | `cyfold_runtime_regression` | Wild-copy LZ on every match-offset class and SIMD backend, strict directory rules, streaming API (`frameDirectoryBytes` / `inspectFrameDirectory` / `decodeBlock`), parallel decode, persistent job system (reuse, exception propagation, nesting), optimal-parser time bound on long runs, Structured BitPackRle on 64 KiB blocks, `Profile::Auto`, `minSavingsPercent`, alpha-aware BC1 RDO, ASTC / non-mode-6 BC7 untouched by RDO |
| CyKive Bridge | `cyfold_cykive_bridge_regression` | Live `cykive::ICompressionCodec` round-trip, `ReadLimits` bomb rejection, size mismatch handling |
| Android ARM64 NEON | `scripts/build_android.py` | Real Clang 14.0.6 NDK cross-compile (`arm64-v8a`) of `CyFold::Core` + `src/simd/Neon.cpp` with `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion` (0 warnings) |

## Real-data CPU measurements (single core decode, 64 KB blocks)
Ryzen 9 7900X (AVX-512, 24 threads), MSVC 19.40 Release, checksums verified. 16 MiB slices of real files: a 32 MB Windows DLL (code), C headers + JSON (text), a 2560x1440 RGBA16F render target captured from a shipped game, plus noisy float32 positions and a locally coherent uint32 index buffer.

| Corpus | Profile | Ratio | Decode 1 core (before → after this revision) |
| --- | --- | ---: | ---: |
| Code (DLL) | Fast L5 | 2.51× | 0.69 → 1.66 GB/s |
| Code (DLL) | Balanced L5 | 3.61× | 0.39 → 0.91 GB/s |
| Text | Fast L5 | 4.14× | 0.86 → 2.20 GB/s |
| Text | Balanced L5 | 5.70× | 0.60 → 1.43 GB/s |
| Index u32 | Structured s4 / Auto L5 | 4.39× | 0.81 → 0.98 GB/s |
| Float32 noisy | Fast (stored raw) | 1.00× | 3.0 → 9.3 GB/s |

Balanced L9 on 1 MiB of zeros went from 36 s to < 0.1 s (long-match skip in the optimal parser). XXH64 went from 6.4 to 21 GB/s. The synthetic corpora below are highly repetitive and overstate real ratios and throughput.

## Reference Measurements (8 MiB & 64 MiB / 64 KB Blocks, synthetic corpora)
Measured on Windows x64 (Ryzen 9 7900X, AVX-512 active, 24 hardware threads) + NVIDIA GeForce RTX 3090 (Vulkan 1.3), `cyfold_measurements`:

| Corpus & Profile | Ratio | Encode 1T | Encode NT | CPU Decode 1T | CPU Decode NT | GPU Decode (8 MiB) | GPU Decode (64 MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JSON / `Fast` L3 | 154.41× | 2,584 MB/s | 2,913 MB/s | 3.43 GB/s | 32.1 GB/s | 4.84 GB/s | 6.13 GB/s |
| JSON / `Balanced` L5 | 242.28× | 666 MB/s | 1,560 MB/s | 3.47 GB/s | 30.8 GB/s | 4.85 GB/s | 5.66 GB/s |
| Float32 SoA / `Structured` | 4.75× | 69 MB/s | 391 MB/s | 0.94 GB/s | 11.8 GB/s | 1.43 GB/s | — |
| BC7 Texture / `Texture` | 5.45× | 140 MB/s | 824 MB/s | 2.10 GB/s | 20.9 GB/s | 2.77 GB/s | 3.23 GB/s |

CPU decode NT uses `decompressToBuffer(..., DecodeLimits::streaming(), pool)` with a reused `DefaultJobSystem` and verifies the output. The GPU path decodes LZ on one lane per workgroup, so its throughput depends on having many blocks in flight; on real (less repetitive) data it is below the multi-threaded CPU path. 64 MiB Texture is slower than in 0.1.0 (4.86 → 3.23 GB/s): scratch-using dispatches are now split by the 128 MiB scratch budget and serialised with barriers.
