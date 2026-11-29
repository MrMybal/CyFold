# GPU Decompression (Slang & Vulkan 1.3)

CyFold decodes `.cyfold` frames directly in VRAM. Classic-layout frames use 4 Slang compute shaders (`[numthreads(32, 1, 1)]`, 1 workgroup per independent block):
- `shaders/cyfold/DecodeFast.slang` (`csDecodeFast`)
- `shaders/cyfold/DecodeRans32.slang` (`csDecodeRans32`)
- `shaders/cyfold/DecodeStructured.slang` (`csDecodeStructured`)
- `shaders/cyfold/DecodeTexture.slang` (`csDecodeTexture`)

Parallel-layout frames (`FrameLayout::Parallel`, container version 2, see [ParallelLayout.md](ParallelLayout.md))
use four more shaders with the same descriptor layout and the shared engine
`shaders/cyfold/ParallelLzEngine.slang` (≤ 26.1 KiB groupshared). Each is compiled for 128 threads
(`Decode*.cs.spv`) and for 256 threads (`Decode*256.cs.spv`). `VulkanRunner` uses 256 when the
device allows it (`VulkanRunnerConfig::parallelWorkgroupSize` forces either); plans carry the size in
`GpuPlanOptions::parallelWorkgroupSize` / `GpuDispatch::workgroupSize`:
- `DecodeParallelFast.slang` (`csDecodeParallelFast`): StoredRaw + Fast, no scratch.
- `DecodeParallelBalanced.slang` (`csDecodeParallelBalanced`).
- `DecodeParallelStructured.slang` / `DecodeParallelTexture.slang` (`csDecodeParallelStructured` /
  `csDecodeParallelTexture`): the classic sources compiled with `-DCYFOLD_PARALLEL_LAYOUT`.

The dispatch plan routes every block of a parallel-layout frame to them; their per-workgroup scratch
stride is `5 * (blockSize + 4096)` (`gpuScratchBytesPerBlock`, also reported as
`GpuDispatchPlan::scratchStrideBytes`), so frames with 64 KiB blocks use the classic 348,160 B. The
classic shaders reject frames whose version byte is not 1 and the parallel ones frames whose byte is
not 2 (error code 16). All shaders run on any subgroup size: subgroup operations are used when the
subgroups are 32-lane warps, a groupshared fallback otherwise (verified on Mesa lavapipe, 8 lanes).

The shaders are verified on NVIDIA (32-lane subgroups), AMD RDNA2 and Adreno 740 (64 lanes) and
lavapipe (8 lanes). The Adreno 740 driver miscompiles strided byte reads of the form
`base + i * stride + c`, which can return the previous word, so the Texture reassembly reads aligned
words and shifts (see [ParallelLayout.md](ParallelLayout.md), section 9).

Without `slangc`, configure with `-DCYFOLD_PREBUILT_SHADER_DIR=<dir>` to reuse `Decode*.cs.spv`
compiled elsewhere (SPIR-V does not depend on the host).

## Unified Vulkan Descriptor Set Layout (Set 0)
All 4 shaders share the exact same pipeline layout:
- **Binding 0** (`STORAGE_BUFFER`, read-only): `ByteAddressBuffer gCompressed` — raw `.cyfold` frame bytes.
- **Binding 1** (`STORAGE_BUFFER`, read/write): `RWByteAddressBuffer gOutput` — destination decompressed buffer (`alignUp4(uncompressedSize)` bytes).
- **Binding 2** (`STORAGE_BUFFER`, read/write): `RWByteAddressBuffer gScratch` — per-workgroup scratch, `kGpuScratchBytesPerBlock` (348,160 B = 5 slots of 69,632 B) per group of the largest scratch-using dispatch (`plan.requiredScratchBytes`); 16B dummy buffer for Fast/StoredRaw-only frames.
- **Binding 3** (`STORAGE_BUFFER`, read/write): `RWStructuredBuffer<uint> gErrorFlags` — `blockCount * 4` bytes, filled with `0xFFFFFFFF` (`plan.errorFlagClearValue`) before the dispatches; each block is set to 0 on success or to a non-zero error code.

## Dispatch plan
`buildGpuDispatchPlan()` returns `plan.dispatches`: blocks are routed by storage mode (`StoredRaw`/`Fast` → `DecodeFast`, `Balanced` → `DecodeRans32`, `Structured` → `DecodeStructured`, `Texture` → `DecodeTexture`) and split so that no dispatch exceeds `GpuPlanOptions::maxGroupsPerDispatch` (default 65,535) or `maxScratchBytesPerDispatch` (default 128 MiB). Execute all of them; insert a compute→compute barrier between scratch-using dispatches (they share `gScratch`). Frames above 4 GiB and unaligned directories/outputs are rejected by the plan.

## Robustness contract
Shaders re-validate every field they use (overflow-safe 32-bit bounds, Structured/Texture headers, StoredRaw sizes, scratch slot bounds) and reject exactly what the CPU decoder rejects, without out-of-bounds access. They do not compute XXH64: `VulkanRunner` verifies block/frame checksums on the host after readback according to `DecodeLimits`; other integrations must do the same for untrusted input.
- **Push Constants** (`COMPUTE_BIT`, 32 bytes): `cyfold::gpu::DispatchDesc`.

## Hardware Portability Guarantees
- **Shared memory footprint**: the Balanced shader uses a 16 KiB LZ ring cache in addition to its 4 KiB slot table, 1 KiB frequency table and lane state. Budget more than 21 KiB per workgroup and check the compiled shader's requirements against the target device.
- **Zero `shaderInt64` requirement**: 64-bit `DeltaZigZag` (stride 8) uses pure 32-bit `(lo, hi)` unsigned carry arithmetic.
- **Zero global atomics**: 32-lane `rANS32` packs bytes in shared memory before coalesced 32-bit stores; LZ reconstruction uses a race-free 32-bit word register accumulator (`WordStreamWriter`); `DecodeTexture` writes disjoint 8B/16B BCn blocks across all 32 lanes in parallel.
- **Required Vulkan 1.3 device features**: `scalarBlockLayout = VK_TRUE` (Vulkan 1.2 core), `synchronization2 = VK_TRUE` (Vulkan 1.3 core).
