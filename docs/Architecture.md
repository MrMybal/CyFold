# CyFold Architecture

## CMake Targets
| Target | Kind | Purpose | Dependencies |
| --- | --- | --- | --- |
| `CyFold::Core` | `STATIC` | `.cyfold` container, all 4 profiles (`Fast`, `Balanced`, `Structured`, `Texture`), `Rans32`, XXH64, runtime SIMD dispatch, `IJobSystem`, `buildGpuDispatchPlan()`. | None (pure C++20 STL) |
| `CyFold::GpuShaders` | `INTERFACE` | Slang decode shaders (`DecodeFast`, `DecodeRans32`, `DecodeStructured`, `DecodeTexture`) + shared C++20 ↔ Slang headers + `CyFold_SHADERS_DIR`. | `CyFold::Core` |
| `CyFold::CyFold` | `INTERFACE` | Umbrella target linking `Core` + `GpuShaders`. | `CyFold::Core`, `CyFold::GpuShaders` |
| `CyFold::CyKiveCodec` | `STATIC` *(opt-in)* | Implements `cykive::ICompressionCodec` (`codecId = "CYF1"`). | `CyFold::Core`, `CyKive::Core` |
| `CyFold::VulkanRunner` | `STATIC` *(opt-in tests/CLI)* | Minimal headless Vulkan 1.3 runner for GPU==CPU verification and GPU timestamp benchmarking. | `CyFold::GpuShaders`, vendored `volk` |

## Runtime SIMD Dispatch
Each ISA backend lives in its own translation unit (`cmake/SimdTargets.cmake`). All TUs are compiled with the project's **baseline** flags and guard themselves on the target architecture (`include/cyfold/core/SimdConfig.h`), which keeps multi-architecture builds (macOS universal binaries) consistent:
- `src/simd/Scalar.cpp` — baseline portable reference; also hosts the single optimised Fast LZ decoder used by every backend (LZ reconstruction is ISA-independent).
- `src/simd/Avx2.cpp` / `src/simd/Avx512.cpp` — intrinsic functions are marked `__attribute__((target(...)))` on GCC/Clang (`src/simd/SimdTarget.h`); MSVC needs no `/arch`. No TU is compiled with `-mavx512f` / `/arch:AVX512`: inline functions from shared headers emitted there could be picked by the linker for the whole program and crash CPUs without AVX-512.
- `src/simd/Neon.cpp` — ARM64 NEON (`vld4q_u8`/`vst4q_u8` ByteShuffle, 4-way `Rans32`).

rANS decoding keeps lane states and cursors in vector registers and renormalises with masked gathers. On CPUs whose 512-bit gathers are slower than two 256-bit ones (AMD Zen 4, `CpuFeatures::slowGather512`), the AVX-512 backend routes rANS to the AVX2 kernel; output is bit-identical either way.

## Decode hot path
- LZ copies (`src/codec/LzCopy.h`) use 16-byte wild copies with in-bounds overrun and periodic-pattern expansion for offsets < 16.
- Block decoders use per-thread reusable scratch (`src/core/Scratch.*`): no heap allocation per block in steady state.
- XXH64 uses single unaligned loads; checksum and limit checks are unchanged.

Global `-march=native` and `-ffast-math` / `/fp:fast` are strictly forbidden and checked by `scripts/verify_simd.py`.

## Determinism & Threading
`FrameCodec::compress()` splits inputs into independent blocks (`16 KB`, `32 KB`, or `64 KB`) and schedules them through an injectable `IJobSystem` (or `DefaultJobSystem`). Each block encodes independently and is assembled in strict index order, guaranteeing **bit-identical output** for `maxThreads = 1` vs `maxThreads = N`. Encoder heuristics use integer-only cost models (`src/core/FixedMath.h`) and GCC/Clang build with `-ffp-contract=off`, so the same input compresses to the same bytes on every platform.

`DefaultJobSystem` is a persistent pool (threads created on first use, reused afterwards). Task exceptions are rethrown on the caller after the batch; nested `parallelFor` calls run inline. `decompressToBuffer(..., IJobSystem&)` decodes blocks in parallel.
