---
id: cpp-api
title: C++ API
description: Compress byte spans, inspect frames and handle decode limits.
section: Reference
parent: overview
order: 30
revision: 2
previous: profiles
next: gpu
kind: api
---

## Round trip {#round-trip}

Include `cyfold/CyFold.h` and link `CyFold::Core` or `CyFold::CyFold`. This complete example compresses a byte vector, checks each result and compares the restored bytes:

```cpp
#include <cyfold/CyFold.h>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    std::vector<uint8_t> input(4096, 42);
    cyfold::CompressOptions options{};
    options.profile = cyfold::Profile::Balanced;
    options.maxThreads = 4;
    auto encoded = cyfold::compress(input, options);
    if (!encoded) {
        std::cerr << encoded.status().toString();
        return 1;
    }
    cyfold::DecodeLimits limits{};
    limits.maxUncompressedBytes = 16ULL * 1024 * 1024;
    auto decoded = cyfold::decompress(encoded.value(), limits);
    if (!decoded) {
        std::cerr << decoded.status().toString();
        return 1;
    }
    return decoded.value() == input ? 0 : 2;
}
```

## Frame operations {#functions}

The declarations are in `cyfold/codec/FrameCodec.h`. Inputs are `std::span<const uint8_t>`; caller-owned outputs are `std::span<uint8_t>`. Default options and limits may be omitted.

| Function | Result and use |
| --- | --- |
| `maxCompressedSize(inputSize, blockSize)` | `size_t` upper bound for allocating compressed output |
| `compress(input, options)` | `Result<std::vector<uint8_t>>` containing a complete frame |
| `compressToBuffer(input, output, options)` | `Result<size_t>` with the exact number of bytes written |
| `inspectFrame(compressed, limits)` | `Result<FrameInfo>`; validates header/directory without decoding payloads |
| `decompress(compressed, limits)` | `Result<std::vector<uint8_t>>` containing restored bytes |
| `decompressToBuffer(compressed, output, limits)` | `Result<size_t>` with bytes written |
| `decompressToBuffer(compressed, output, limits, jobs)` | Same output, blocks decoded in parallel through an `IJobSystem` |
| `decompressBlock(compressed, blockIndex, output, limits)` | `Result<size_t>` for one block; index is zero-based; parses the directory on each call |
| `decompressBlock(info, compressed, blockIndex, output, limits)` | Same, with a `FrameInfo` parsed once |

`FrameInfo` provides `uncompressedSize`, `blockSize`, `blockCount`, `profile`, flags, checksum and the `blocks` directory. A buffer that is too small produces `OutputBufferTooSmall`; do not read `.value()` after a failed result. Keep input spans alive for the duration of each call and use separate input and output storage.

## Decode limits and errors {#limits}

`DecodeLimits` defaults to a 512 MiB output ceiling, 1,048,576 blocks, 64 KiB maximum block size and expansion ratio 1024. Header, frame and block checksum verification are enabled. A ratio cap of 0 disables that particular cap; the other limits remain independent.

Set limits from your application’s expected data sizes before processing external frames. Highly repetitive legitimate input may exceed the default ratio. Raise a limit deliberately after inspecting the expected size, rather than disabling every check.

`Result<T>` exposes `isOk()`, a boolean conversion, `status()` and `value()`. `Status::code` identifies errors such as `TruncatedInput`, `ChecksumMismatch`, `LimitExceeded`, `InvalidBlockIndex` or `InvalidLzOffset`. `Status::toString()` supplies a readable message. Invalid input is returned as a failed result; allocating operations still require your normal C++ allocation-failure policy.

For partial access, inspect the frame once, allocate the selected block’s uncompressed size, and call the `FrameInfo` overload of `decompressBlock`. The overload without `FrameInfo` parses the whole directory on every call, which becomes expensive for frames with thousands of blocks.

## Streaming blocks from storage {#streaming}

A game or asset loader usually reads only the bytes it needs. Parse the header and directory once, then decode any block from its own payload bytes, on any thread:

```cpp
// 1. Read the first 48 bytes, then the header + directory.
auto dirBytes = cyfold::frameDirectoryBytes(header48);
auto info = cyfold::inspectFrameDirectory(headerAndDirectory, fileSize);
// 2. For block i, read blocks[i].compressedSize bytes at blockCompressedOffset(blocks[i]).
auto written = cyfold::decodeBlock(info.value(), i, payload, destination);
```

`inspectFrameDirectory` validates payload offsets against `fileSize` without the payload bytes. `decodeBlock` requires exactly `compressedSize` payload bytes and verifies the block checksum when the frame stores one. Decoders keep reusable per-thread scratch buffers, so steady-state decoding performs no heap allocation; call `releaseThreadDecodeScratch()` on a long-lived worker to return that memory after a loading burst.

## Parallel decoding {#parallel}

Pass an `IJobSystem` to `decompressToBuffer` to decode independent blocks concurrently. Output is identical to the sequential call. `DefaultJobSystem` is a persistent pool: create it once and reuse it, since its threads are started on first use. An exception thrown by a task is rethrown from `parallelFor` on the calling thread.

The frame XXH64 is one sequential pass over the whole output. For trusted packages already verified at installation, `DecodeLimits::streaming()` keeps the per-block checksums and skips that pass.
