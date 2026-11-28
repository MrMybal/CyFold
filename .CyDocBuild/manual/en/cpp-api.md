---
id: cpp-api
title: C++ API
description: Compress byte spans, inspect frames and handle decode limits.
section: Reference
parent: overview
order: 30
revision: 1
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
| `decompressBlock(compressed, blockIndex, output, limits)` | `Result<size_t>` for one block; index is zero-based |

`FrameInfo` provides `uncompressedSize`, `blockSize`, `blockCount`, `profile`, flags, checksum and the `blocks` directory. A buffer that is too small produces `OutputBufferTooSmall`; do not read `.value()` after a failed result. Keep input spans alive for the duration of each call and use separate input and output storage.

## Decode limits and errors {#limits}

`DecodeLimits` defaults to a 512 MiB output ceiling, 1,048,576 blocks, 64 KiB maximum block size and expansion ratio 1024. Header, frame and block checksum verification are enabled. A ratio cap of 0 disables that particular cap; the other limits remain independent.

Set limits from your application’s expected data sizes before processing external frames. Highly repetitive legitimate input may exceed the default ratio. Raise a limit deliberately after inspecting the expected size, rather than disabling every check.

`Result<T>` exposes `isOk()`, a boolean conversion, `status()` and `value()`. `Status::code` identifies errors such as `TruncatedInput`, `ChecksumMismatch`, `LimitExceeded`, `InvalidBlockIndex` or `InvalidLzOffset`. `Status::toString()` supplies a readable message. Invalid input is returned as a failed result; allocating operations still require your normal C++ allocation-failure policy.

For partial access, inspect the frame, allocate the selected block’s uncompressed size, and call `decompressBlock`. This avoids decoding unrelated payloads, but each call still inspects the frame directory.
