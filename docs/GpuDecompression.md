# GPU Decompression (Slang & Vulkan 1.3)

CyFold decodes `.cyfold` frames directly in VRAM using 4 Slang compute shaders (`[numthreads(32, 1, 1)]`, 1 workgroup per independent block):
- `shaders/cyfold/DecodeFast.slang` (`csDecodeFast`)
- `shaders/cyfold/DecodeRans32.slang` (`csDecodeRans32`)
- `shaders/cyfold/DecodeStructured.slang` (`csDecodeStructured`)
- `shaders/cyfold/DecodeTexture.slang` (`csDecodeTexture`)

Format v2 frames (see [ParallelLayout.md](ParallelLayout.md)) use a fifth shader, `shaders/cyfold/DecodeParallelFast.slang`
(`csDecodeParallelFast`, `[numthreads(128, 1, 1)]`, 15.5 KiB groupshared, no scratch), which decodes each
block with all 128 threads; the dispatch plan routes every block of a v2 frame to it. The v1 shaders
reject frames whose version byte is not 1 (error code 16).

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
