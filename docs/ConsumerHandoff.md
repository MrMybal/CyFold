# CyFold — Consumer Handoff (`CyKive`, `Cyveyl`, `Cyprisme`)

This document defines the exact CMake, C++20, and Slang integration contracts for downstream **Cyngine** consumers.

---

## 1. CMake Package Discovery (`find_package`)

After installing CyFold (`cmake --install build/windows-msvc-gpu --config Release --prefix <CYFOLD_PREFIX>`):

```cmake
find_package(CyFold CONFIG REQUIRED)
```

Exported CMake targets & variables:
- **`CyFold::Core`**: Pure C++20 compression/decompression runtime (zero external dependencies).
- **`CyFold::GpuShaders`**: Shared C++20 ↔ Slang headers (`include/cyfold/shared/`) + `CyFold::Core`.
- **`CyFold::CyFold`**: Umbrella target (`Core` + `GpuShaders`).
- **`CyFold::CyKiveCodec`**: Optional adapter implementing `cykive::ICompressionCodec` (exported whenever built against `CyKive::Core`).
- **`CyFold_SHADERS_DIR`**: Absolute path to installed Slang shaders (`<prefix>/share/CyFold/shaders`), containing `cyfold/CyFoldShared.slang`, `cyfold/DecodeFast.slang`, `cyfold/DecodeRans32.slang`, `cyfold/DecodeStructured.slang`, and `cyfold/DecodeTexture.slang`.
- **`CyFold_SHARED_HEADERS_DIR`**: Absolute path to `<prefix>/include/cyfold/shared` (pass via `-I` to `slangc`).

---

## 2. Integration with `CyKive`

Link `CyFold::CyKiveCodec` and register `cyfold::bridge::CyKiveCompressionCodec` anywhere `cykive::ICompressionCodec` is accepted:

```cmake
find_package(CyKive CONFIG REQUIRED)
find_package(CyFold CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE CyKive::CyKive CyFold::CyKiveCodec)
```

```cpp
#include "cyfold/bridge/CyKiveCodec.h"

cyfold::CompressOptions opts{};
opts.profile = cyfold::Profile::Balanced;
opts.level = 5;
opts.maxThreads = 4;

cyfold::bridge::CyKiveCompressionCodec codec(opts);
// Codec ID = 0x43594631 ("CYF1")
// Enforces cykive::ReadLimits::maxTotalAllocationBytes and verifyChecksum automatically.
```

---

## 3. Integration with `Cyveyl` (Vulkan 1.3 GPU Decompression)

`Cyveyl` compiles the CyFold Slang shaders offline (or via `ShaderSystem`) using `CyFold_SHADERS_DIR` and `CyFold_SHARED_HEADERS_DIR`:

```cmake
find_package(CyFold CONFIG REQUIRED)
target_link_libraries(CyveylCore PUBLIC CyFold::CyFold)

# Pass CyFold shader include roots to cyveyl_compile_slang_shader:
list(APPEND _cyveyl_shader_includes
    "${CyFold_SHADERS_DIR}"
    "${CyFold_SHADERS_DIR}/cyfold"
    "${CyFold_SHARED_HEADERS_DIR}"
)
```

Runtime GPU streaming flow inside `Cyveyl::StreamingManager`:
1. Call `cyfold::buildGpuDispatchPlan(compressedFrame, limits, planOptions)` on CPU (or `buildGpuDispatchPlanFromInfo` with an already parsed `FrameInfo`). Set `GpuPlanOptions` from the device limits (`maxComputeWorkGroupCount[0]`, `maxStorageBufferRange`, scratch budget).
2. DMA-upload raw `.cyfold` bytes into a `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT` VRAM buffer (`plan.requiredInputBytes`).
3. Bind the 4 storage buffers (Set 0, Bindings `0..3`: `gCompressed`, `gOutput`, `gScratch`, `gErrorFlags`). Fill `gErrorFlags` with `plan.errorFlagClearValue` (`0xFFFFFFFF`). Then execute **every** entry of `plan.dispatches` in order: blocks are routed to the shader owning their storage mode (a frame may need several shaders, e.g. `Profile::Auto`), and large frames are split to respect the plan options:
   ```cpp
   for (const cyfold::GpuDispatch& d : plan.dispatches) {
       vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[size_t(d.shader)]);
       vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, &d.pushConstants);
       vkCmdDispatch(cmd, d.groupCountX, d.groupCountY, d.groupCountZ);
       if (d.usesScratch) { /* compute -> compute memory barrier: scratch is shared between dispatches */ }
   }
   ```
   The legacy `plan.shader` / `plan.groupCountX` fields only describe `plan.dispatches.front()`. Any error flag left non-zero (including `0xFFFFFFFF`) means that block's output must not be consumed. The shaders do not compute XXH64: verify checksums on the decoded bytes if the input is untrusted.
4. Insert a `VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT` -> consumer stage barrier (`COMPUTE` / `VERTEX_SHADER` / `TRANSFER` for `vkCmdCopyBufferToImage` on BCn textures).
5. **Bit-exactness guarantee**: VRAM bytes produced by `DecodeFast` / `DecodeRans32` / `DecodeStructured` / `DecodeTexture` are **bit-for-bit identical** to `cyfold::decompress()`.

---

## 4. Integration with `Cyprisme` (Geometry Pages, Quantized Buffers & LWC)

Recommended profiles per `Cyprisme` data stream:
| Data Stream | Recommended Profile | Settings | Typical Benefit |
| --- | --- | --- | --- |
| Double64 LWC cluster origins / planet tiles | `Profile::Structured` | `structuredStride = 8`, `StructuredFilter::Auto` | ~2.5× smaller than raw `Balanced`, GPU-decodable |
| Float32 SoA attributes / bounds / normals | `Profile::Structured` | `structuredStride = 4`, `StructuredFilter::Auto` | ~2.6× smaller than raw `Balanced` |
| Monotonic / delta-correlated triangle & meshlet indices | `Profile::Structured` | `structuredStride = 4`, `DeltaZigZag \| BitPackRle` or `Auto` | Up to 10–75× smaller |
| General `.cyprisme` metadata / DAG cut tables | `Profile::Balanced` | `level = 5` (runtime) or `level = 8..9` (offline cooking) | Optimal Parser + 32-way rANS |
| BC1 / BC4 / BC5 / BC7 / ASTC textures | `Profile::Texture` | `rdoLambda = 0.0f` (lossless) or `0.5f..1.5f` (offline cook RDO) | Direct VRAM reassembly via `DecodeTexture.slang` |
| Ultra-fast runtime streaming / snapshots | `Profile::Fast` | `level = 1..3`, `blockSize = 65536`, `minSavingsPercent = 5` | ~1.7–2.2 GB/s per CPU core on real code/text, scales with cores |
| Mixed / unknown asset packs | `Profile::Auto` | `level = 5..6`, `minSavingsPercent = 5` | Per-block raw / Fast / Balanced / Structured choice weighing decode speed |

Every `.cyfold` frame supports selected-block decoding without decompressing unrelated payloads. For streaming, parse the directory once (`frameDirectoryBytes` + `inspectFrameDirectory`, from the first bytes of the file only) and decode each block from its own payload bytes with `cyfold::decodeBlock(info, i, payload, out)` on any worker thread. Whole frames decode in parallel with `decompressToBuffer(frame, out, cyfold::DecodeLimits::streaming(), jobSystem)`.
