# CyFold Validation & Benchmarks

## Validation Matrix
| Suite | Target | Coverage |
| --- | --- | --- |
| Contracts | `cyfold_contracts` | `static_assert` 16B C++ ↔ Slang struct alignment, official XXH64 vectors, SIMD dispatch & parity, `maxCompressedSize`, `.cyfold` framing & random block access |
| Fast Profile | `cyfold_fast_regression` | Split-Stream LZ round-trip (levels 1..9), incompressible `StoredRaw` fallback, multi-thread determinism, Scalar == SSE2 == AVX2 == AVX-512 parity |
| Balanced Profile | `cyfold_balanced_rans_regression` | Standalone 32-way `Rans32` SIMD parity, LZ77 rep-offsets across Fast/Lazy/Optimal parsers (levels 1..9), ratio monotonicity (`Optimal >= Lazy >= Fast`) |
| Domain Profiles | `cyfold_domain_regression` | SIMD `ByteShuffle` 2/4/8/16B parity, `Structured` gain over `Balanced` on `float32`/`double64` LWC/`uint32` indices, `Texture` BC1/BC4/BC5/BC7/ASTC lossless & RDO PSNR |
| GPU Parity | `cyfold_gpu_parity_regression` | Headless Vulkan 1.3 on RTX 3090: **GPU == CPU bit-exact parity** on all 4 Slang shaders, mixed-mode (`Auto`) and multi-dispatch frames; crafted malicious frames rejected without device loss; 0 errors from `VK_LAYER_KHRONOS_validation` when the layer is installed (the test reports 0 if it is absent; it prints `validationLayersActive`) |
| Vulkan validation | GPU suites + `VK_ADD_LAYER_PATH` | Khronos layer 1.4.367, both GPU suites (classic and parallel shaders, 128 and 256 threads): 0 errors under core, synchronization and GPU-assisted validation on RTX 3090 and AMD RDNA2 iGPU; the GPU-AV shared-memory race detector (AMD) found concurrent same-value groupshared stores in the parallel LZ engine, now atomic (see `docs/ParallelLayout.md` §9) |
| Security & Fuzz | `cyfold_security_fuzz_regression` | Exhaustive byte-by-byte truncation on all 4 profiles, crafted invalid `Rans32` tables (`sum != 4096`), invalid LZ offsets, OOM bombs, 4500+ bit-flip & random fuzz cases (also validated under ASan) |
| Runtime hardening | `cyfold_runtime_regression` | Wild-copy LZ on every match-offset class and SIMD backend, strict directory rules, streaming API (`frameDirectoryBytes` / `inspectFrameDirectory` / `decodeBlock`), parallel decode, persistent job system (reuse, exception propagation, nesting), optimal-parser time bound on long runs, Structured BitPackRle on 64 KiB blocks, `Profile::Auto`, `minSavingsPercent`, alpha-aware BC1 RDO, ASTC / non-mode-6 BC7 untouched by RDO |
| CyKive Bridge | `cyfold_cykive_bridge_regression` | Live `cykive::ICompressionCodec` round-trip, `ReadLimits` bomb rejection, size mismatch handling |
| Android ARM64 NEON | `scripts/build_android.py --run-on-device` | NDK cross-compile (`arm64-v8a`, 0 warnings with `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion`), then all CPU suites pushed and run over adb on a Meta Quest 3 (Android 14): 6/6 pass, including the direct NEON rANS kernel check |
| Linux GCC | `.github/workflows/ci.yml` | GCC 13 (Ubuntu 24.04): Release and Debug + ASan + UBSan (`halt_on_error`) + LeakSanitizer, 6/6 suites; the external fuzz harness (53,360 frames over both layouts, 16 KiB–256 KiB blocks, with mutations, truncations, streaming and parallel decode) is clean under ASan/UBSan/LSan |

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

CPU decode NT uses `decompressToBuffer(..., DecodeLimits::streaming(), pool)` with a reused `DefaultJobSystem` and verifies the output. The GPU path decodes LZ on one lane per workgroup, so its throughput depends on having many blocks in flight; on real (less repetitive) data it is below the multi-threaded CPU path. GPU timings of scratch-heavy shaders (Balanced, Structured, Texture) vary by 2–3× between runs on a desktop RTX 3090 because the driver drops to low power states (memory clock down to ~810 MHz) between short submissions; the suite keeps the GPU busy ~0.5 s and reports the best of 7 runs, but numbers on a non-idle machine remain indicative. Splitting into several dispatches had no measurable effect.

## Real game textures (CPU, 24 threads for encode / NT decode)
BC blocks extracted from shipped game data (DDS headers stripped): 32 MiB of Crysis diffuse BC1 (40 files), 32 MiB of Crysis BC5 normal maps (64 files), 5 MiB of SteamVR BC7. PSNR is measured with the built-in exact BC decoders.

| Corpus | Config | Ratio | Decode 1T | Decode NT | PSNR |
| --- | --- | ---: | ---: | ---: | ---: |
| BC1 | Balanced L5 | 1.96× | 0.67 GB/s | 11.1 GB/s | lossless |
| BC1 | Texture L5, lossless | 2.06× | 0.74 GB/s | 9.9 GB/s | lossless |
| BC1 | Texture L5, RDO 0.5 | 2.56× | 0.78 GB/s | 11.9 GB/s | 45.0 dB |
| BC1 | Texture L5, RDO 1.5 | 3.27× | 0.92 GB/s | 11.0 GB/s | 39.6 dB |
| BC5 | Texture L5, lossless | 1.28× | 0.68 GB/s | 9.4 GB/s | lossless |
| BC5 | Texture L5, RDO 0.5 | 1.67× | 0.69 GB/s | 9.0 GB/s | 45.0 dB |
| BC7 | Texture L5, lossless | 1.48× | 1.23 GB/s | 12.8 GB/s | lossless |
| BC7 | Texture L5, RDO 1.5 | 1.95× | 0.72 GB/s | 10.0 GB/s | 38.5 dB |

On real data, lossless stream splitting gains at most ~5 % over Balanced; the size reduction for textures comes from RDO. The synthetic BC7 corpus above (5.45×) is not representative.

## Meta Quest 3 (Snapdragon XR2 Gen 2, NEON, 6 threads)
| Corpus | Profile | Ratio | Decode 1 core | Decode 6 threads |
| --- | --- | ---: | ---: | ---: |
| Code (DLL, 8 MiB) | Fast L5 | 2.38× | 1.00 GB/s | 3.7 GB/s |
| Code (DLL, 8 MiB) | Balanced L5 | 3.30× | 0.44 GB/s | 1.7 GB/s |
| Text | Fast L5 | 4.14× | 1.35 GB/s | 4.2 GB/s |
| Text | Balanced L5 | 5.70× | 0.76 GB/s | 2.1 GB/s |
| Index u32 | Auto L5 | 4.39× | 0.54 GB/s | 2.0 GB/s |

The branch-free rANS renormalisation doubled Balanced decoding on this device (rANS 0.18 → 0.38 GB/s on code). Without gathers, the NEON rANS kernel is slower than the branch-free scalar one, so the NEON backend uses the scalar kernel for rANS.
