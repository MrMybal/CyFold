# CyFold Validation & Benchmarks

## Validation Matrix
| Suite | Target | Coverage |
| --- | --- | --- |
| Contracts | `cyfold_contracts` | `static_assert` 16B C++ ↔ Slang struct alignment, official XXH64 vectors, SIMD dispatch & parity, `maxCompressedSize`, `.cyfold` framing & random block access |
| Fast Profile | `cyfold_fast_regression` | Split-Stream LZ round-trip (levels 1..9), incompressible `StoredRaw` fallback, multi-thread determinism, Scalar == SSE2 == AVX2 == AVX-512 parity |
| Balanced Profile | `cyfold_balanced_rans_regression` | Standalone 32-way `Rans32` SIMD parity, LZ77 rep-offsets across Fast/Lazy/Optimal parsers (levels 1..9), ratio monotonicity (`Optimal >= Lazy >= Fast`) |
| Domain Profiles | `cyfold_domain_regression` | SIMD `ByteShuffle` 2/4/8/16B parity, `Structured` gain over `Balanced` on `float32`/`double64` LWC/`uint32` indices, `Texture` BC1/BC4/BC5/BC7/ASTC lossless & RDO PSNR |
| GPU Parity | `cyfold_gpu_parity_regression` | Headless Vulkan 1.3 on RTX 3090: **GPU == CPU bit-exact parity** on all 4 Slang shaders & all profiles + **0 Vulkan Validation Layer errors** (`VK_LAYER_KHRONOS_validation`) |
| Security & Fuzz | `cyfold_security_fuzz_regression` | Exhaustive byte-by-byte truncation on all 4 profiles, crafted invalid `Rans32` tables (`sum != 4096`), invalid LZ offsets, OOM bombs, 4500+ bit-flip & random fuzz cases (also validated under ASan) |
| CyKive Bridge | `cyfold_cykive_bridge_regression` | Live `cykive::ICompressionCodec` round-trip, `ReadLimits` bomb rejection, size mismatch handling |
| Android ARM64 NEON | `scripts/build_android.py` | Real Clang 14.0.6 NDK cross-compile (`arm64-v8a`) of `CyFold::Core` + `src/simd/Neon.cpp` with `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion` (0 warnings) |

## Reference Measurements (8 MiB & 64 MiB / 64 KB Blocks)
Measured on Windows x64 (AVX-512 active, 24 hardware threads) + NVIDIA GeForce RTX 3090 (Vulkan 1.3, 16 KB `groupshared` ring cache + Vulkan Subgroups `WaveReadLaneAt`):

| Corpus & Profile | Ratio | Encode 1T | Encode NT | CPU Decode 1T | CPU Decode NT | GPU Decode (8 MiB) | GPU Decode (64 MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JSON / `Fast` L3 | 154.41× | 1,664.9 MB/s | 2,208.1 MB/s | 2.92 GB/s | 4.89 GB/s | **4.84 GB/s** | 4.00 GB/s |
| JSON / `Balanced` L5 | 242.28× | 553.7 MB/s | 1,482.5 MB/s | 2.84 GB/s | **5.27 GB/s** | **4.33 GB/s** | 2.63 GB/s |
| Float32 SoA / `Structured` | 4.75× | 72.0 MB/s | 378.1 MB/s | 0.60 GB/s | 3.23 GB/s | **0.65 GB/s** | — |
| BC7 Texture / `Texture` | 5.45× | 134.2 MB/s | 826.5 MB/s | 0.95 GB/s | 4.08 GB/s | 0.83 GB/s | **4.86 GB/s** |
