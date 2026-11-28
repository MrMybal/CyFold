---
id: gpu
title: GPU decompression
description: Build Slang shaders and dispatch a frame through Vulkan 1.3.
section: Integration
parent: overview
order: 40
revision: 2
previous: cpp-api
next: integration
---

## Build the GPU tools {#build}

Provide a Slang SDK containing `bin/slangc`. The CMake helper emits SPIR-V 1.6. The optional headless runner uses the vendored Vulkan headers and volk; it needs a Vulkan loader and suitable driver at runtime.

```sh
cmake --preset windows-msvc-gpu -DCYFOLD_SLANG_DIR="<slang-sdk>"
cmake --build --preset windows-msvc-gpu
```

Replace `<slang-sdk>` with your SDK directory. Compiled shaders go under `build/windows-msvc-gpu/shaders`. `CyFold::VulkanRunner` is a build-tree utility for the optional GPU tests and CLI, rather than an installed exported target. Consumers can use their own Vulkan renderer.

Vulkan 1.3, `scalarBlockLayout` and `synchronization2` are required. The shaders use 32-thread workgroups and subgroup operations; validate the relevant compute capabilities on your device. They do not require `shaderInt64`. Balanced includes a 16 KiB shared ring buffer in addition to its rANS tables, so do not size shared-memory requirements from the tables alone.

## Build a dispatch plan {#dispatch}

Include `cyfold/gpu/GpuDispatchDesc.h` and call `buildGpuDispatchPlan(frame, limits)`. Check the returned result before accessing it. Planning validates the frame and its directory; it does not decode or verify all payload bytes.

Allocate storage buffers using the returned sizes, including required padding. Upload the compressed frame and fill the error flags with `plan.errorFlagClearValue` (`0xFFFFFFFF`): a block that no dispatch decodes keeps that value and reports an error. Use a small valid dummy buffer if no dispatch needs scratch storage.

| Set 0 binding | Buffer | Allocation |
| --- | --- | --- |
| `0` | `gCompressed`, read-only | `requiredInputBytes` |
| `1` | `gOutput`, read/write | `requiredOutputBytes` |
| `2` | `gScratch`, read/write | `requiredScratchBytes` or a valid dummy |
| `3` | `gErrorFlags`, read/write | `requiredErrorFlagBytes`, filled with `errorFlagClearValue` |

Execute every entry of `plan.dispatches` in order. Each one names its shader, its 32-byte push constants and its group counts. Blocks are routed by their storage mode, so a frame can need several shaders, and large frames are split so that no dispatch exceeds `GpuPlanOptions::maxGroupsPerDispatch` or `maxScratchBytesPerDispatch`. Dispatches that use scratch share one buffer: insert a compute-to-compute memory barrier between them. The legacy `plan.shader` and `plan.groupCountX` fields describe only the first dispatch.

Scratch takes 348,160 bytes per workgroup for the Balanced, Structured and Texture shaders, bounded per dispatch by the plan options. Check the plan against your GPU memory budget before allocating. `exactUncompressedBytes` excludes output padding. Planning rejects frames that the 32-bit GPU path cannot address, such as frames larger than 4 GiB.

## Synchronize and consume {#synchronization}

Use Vulkan barriers between the upload, compute writes and the next consumer. For texture uploads, synchronize before copying decoded BCn/ASTC blocks into an image. Wait for completion before reading error flags. A nonzero block error means its output must not be consumed.

The shaders reconstruct the same decoded bytes as the CPU path, including post-RDO texture data, and reject the same malformed input. They do not compute XXH64: verify block or frame checksums on the decoded output when your input policy requires it, as `VulkanRunner` does. Error flags do not replace application authentication.

Use `cyfold_cli verify-gpu sample.cyfold --shaders build/windows-msvc-gpu/shaders` to compare a frame with the CPU decoder in a GPU-enabled build. This requires a compatible runtime device; successful shader compilation alone does not establish runtime compatibility.
