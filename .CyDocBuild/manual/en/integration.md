---
id: integration
title: CMake and consumer integration
description: Use installed targets, the CyKive adapter and shared shader paths.
section: Integration
parent: overview
order: 50
revision: 2
previous: gpu
next: format
---

## Installed CMake package {#cmake}

After [installing CyFold](doc:quickstart#install), configure your application with `-DCMAKE_PREFIX_PATH=<cyfold-prefix>`. Link the CPU runtime as follows:

```cmake
cmake_minimum_required(VERSION 3.24)
project(Example LANGUAGES CXX)
find_package(CyFold CONFIG REQUIRED)
add_executable(example main.cpp)
target_link_libraries(example PRIVATE CyFold::Core)
```

| Target | Purpose |
| --- | --- |
| `CyFold::Core` | Static C++20 runtime, profiles, SIMD dispatch and GPU planning |
| `CyFold::GpuShaders` | Interface target depending on Core; shader sources are installed separately |
| `CyFold::CyFold` | Umbrella interface for Core and GpuShaders |
| `CyFold::CyKiveCodec` | Optional static CyKive adapter, exported only when built |

`CyFold_SHADERS_DIR` points to installed Slang sources and `CyFold_SHARED_HEADERS_DIR` to shared C++/Slang headers. Include those paths in your shader compiler invocation. Linking an interface target does not create Vulkan pipelines or dispatch work.

## CyKive adapter {#cykive}

Build CyFold with an installed CyKive package visible through `CMAKE_PREFIX_PATH`. `CYFOLD_BUILD_CYKIVE_BRIDGE` defaults to ON, but the adapter is skipped when CyKive is not found. Without one, the build looks in the official prefixes of sibling `CyKive`, `CySkalyr` and `CySokl` checkouts (`build/install` on Windows, `build/install-linux` on Linux): the CyKive package needs the CySkalyr and CySokl packages it was installed against. Use OFF for a standalone build that must not discover a nearby CyKive installation.

```cmake
find_package(CyKive CONFIG REQUIRED)
find_package(CyFold CONFIG REQUIRED)
target_link_libraries(example PRIVATE CyKive::Core CyFold::CyKiveCodec)
```

```cpp
#include <cyfold/bridge/CyKiveCodec.h>
cyfold::CompressOptions options{};
options.profile = cyfold::Profile::Balanced;
cyfold::bridge::CyKiveCompressionCodec codec(options);
```

Register `codec` through the consumer’s `cykive::ICompressionCodec` integration and keep its lifetime valid. Its codec ID is `0x43594631` (`CYF1`). The adapter checks decoded sizes and maps CyKive read limits. An installed CyFold package containing this adapter also needs CyKive discoverable by the downstream consumer.

## Rendering and geometry consumers {#rendering}

A renderer such as Cyveyl can upload a frame, call `buildGpuDispatchPlan` and use [the Vulkan buffer contract](doc:gpu#dispatch). CyFold does not own the renderer’s synchronization or image layouts.

For numerical geometry pages, try Structured with stride 4 for float32 attributes or indices and stride 8 for double64 positions. Use Balanced for general metadata and Texture for existing BCn/ASTC blocks. Measure your actual page distribution rather than assuming fixed compression ratios.

The repository’s `examples/` directory contains `CompressAndStreamBlocks`, `StructuredSoaCompression`, `TextureBc7RdoCompression` and `CyveylGpuDecompressHook`. Enable `CYFOLD_BUILD_EXAMPLES` to compile them. The GPU hook example builds a dispatch plan; integrate its output into your renderer separately.
