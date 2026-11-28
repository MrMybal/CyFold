# GPU Decompression (Slang & Vulkan 1.3)

CyFold decodes `.cyfold` frames directly in VRAM using 4 Slang compute shaders (`[numthreads(32, 1, 1)]`, 1 workgroup per independent block):
- `shaders/cyfold/DecodeFast.slang` (`csDecodeFast`)
- `shaders/cyfold/DecodeRans32.slang` (`csDecodeRans32`)
- `shaders/cyfold/DecodeStructured.slang` (`csDecodeStructured`)
- `shaders/cyfold/DecodeTexture.slang` (`csDecodeTexture`)

## Unified Vulkan Descriptor Set Layout (Set 0)
All 4 shaders share the exact same pipeline layout:
- **Binding 0** (`STORAGE_BUFFER`, read-only): `ByteAddressBuffer gCompressed` — raw `.cyfold` frame bytes.
- **Binding 1** (`STORAGE_BUFFER`, read/write): `RWByteAddressBuffer gOutput` — destination decompressed buffer (`alignUp4(uncompressedSize)` bytes).
- **Binding 2** (`STORAGE_BUFFER`, read/write): `RWByteAddressBuffer gScratch` — per-block scratch (`256 KB * blockCount` when decoding Balanced/Structured/Texture; 16B dummy buffer for Fast-only).
- **Binding 3** (`STORAGE_BUFFER`, read/write): `RWStructuredBuffer<uint> gErrorFlags` — `blockCount * 4` bytes, zero-initialized; non-zero indicates malformed/corrupted block.
- **Push Constants** (`COMPUTE_BIT`, 32 bytes): `cyfold::gpu::DispatchDesc`.

## Hardware Portability Guarantees
- **Shared memory footprint**: the Balanced shader uses a 16 KiB LZ ring cache in addition to its 4 KiB slot table, 1 KiB frequency table and lane state. Budget more than 21 KiB per workgroup and check the compiled shader's requirements against the target device.
- **Zero `shaderInt64` requirement**: 64-bit `DeltaZigZag` (stride 8) uses pure 32-bit `(lo, hi)` unsigned carry arithmetic.
- **Zero global atomics**: 32-lane `rANS32` packs bytes in shared memory before coalesced 32-bit stores; LZ reconstruction uses a race-free 32-bit word register accumulator (`WordStreamWriter`); `DecodeTexture` writes disjoint 8B/16B BCn blocks across all 32 lanes in parallel.
- **Required Vulkan 1.3 device features**: `scalarBlockLayout = VK_TRUE` (Vulkan 1.2 core), `synchronization2 = VK_TRUE` (Vulkan 1.3 core).
