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
Each ISA backend is compiled as an isolated translation unit via `cmake/SimdTargets.cmake`:
- `src/simd/Scalar.cpp` — baseline portable reference (always compiled).
- `src/simd/Avx2.cpp` — compiled with `/arch:AVX2` (MSVC) or `-mavx2` (GCC/Clang).
- `src/simd/Avx512.cpp` — compiled with `/arch:AVX512` (MSVC) or `-mavx512f -mavx512bw -mavx512vl -mavx512dq`.
- `src/simd/Neon.cpp` — ARM64 NEON (`vld4q_u8`/`vst4q_u8` ByteShuffle, 4-way `Rans32`, vector match copy).

Global `-march=native` and `-ffast-math` / `/fp:fast` are strictly forbidden and checked by `scripts/verify_simd.py`.

## Determinism & Threading
`FrameCodec::compress()` splits inputs into independent blocks (`16 KB`, `32 KB`, or `64 KB`) and schedules them through an injectable `IJobSystem` (or `DefaultJobSystem`). Each block encodes independently and is assembled in strict index order, guaranteeing **bit-identical output** for `maxThreads = 1` vs `maxThreads = N`.
