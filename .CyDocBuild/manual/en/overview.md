---
id: overview
title: CyFold
description: Compress independent blocks for CPU decoding and GPU streaming.
section: Guides
order: 0
revision: 5
next: quickstart
---

## What CyFold does {#purpose}

CyFold 0.3.1 is a C++20 compression library for applications that store or stream binary data. The same `.cyfold` frame can be decoded on the CPU or by the supplied Slang compute shaders. Compression runs on the CPU. GPU decoding targets Vulkan 1.3.

Use it for asset pages, numerical arrays, snapshots or already block-compressed textures. The default core has no external library dependencies. [Optional CyInsightLib instrumentation](doc:tracing#build) adds a common tracing runtime. A command-line tool is available when built from source.

## Choose a workflow {#workflows}

- [Build and try the CLI](doc:quickstart#build) to compress, inspect and restore a file.
- [Integrate the C++ API](doc:cpp-api#round-trip) to work with byte spans and error results.
- [Choose a profile](doc:profiles#selection) for your data.
- [Decode on the GPU](doc:gpu#dispatch) with the shared buffer layout.
- [Connect a consumer](doc:integration#cmake) through the installed CMake package.

## Independent blocks {#blocks}

Frames use 16, 32 or 64 KiB blocks. Each directory entry describes a compressed payload and its output range. You can decode a selected block without decoding unrelated payloads. Header and directory inspection still validates the frame and processes its directory.

```diagram
{"type":"flow","title":"One frame, two decoding paths","description":"CPU compression produces a frame that either decoder can consume.","nodes":[{"id":"input","label":"Input bytes","x":0,"y":0},{"id":"frame","label":"CPU compression / .cyfold frame","x":260,"y":0},{"id":"cpu","label":"CPU output","x":540,"y":0},{"id":"gpu","label":"GPU buffer","x":540,"y":140}],"edges":[{"from":"input","to":"frame"},{"from":"frame","to":"cpu"},{"from":"frame","to":"gpu"}]}
```

## Integrity and portability {#integrity}

Checksums detect accidental corruption; they do not authenticate a frame. `DecodeLimits` caps output size, block count and expansion ratio. Keep these limits appropriate to your application, especially for external files.

CPU backends include scalar, SSE2, AVX2, AVX-512 and ARM64 NEON where supported by the build and processor. SVE is a reserved selector, without a dedicated implementation. CPU and GPU decoders are designed to produce identical decoded bytes. With texture RDO enabled, those are the post-RDO bytes; [RDO can change the original texture blocks](doc:textures#rdo).

See [the format](doc:format#layout), [troubleshooting](doc:troubleshooting#decode-errors) and [licenses](doc:licensing#product).
