#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "cyfold/core/Limits.h"
#include "cyfold/core/Status.h"
#include "cyfold/core/Types.h"
#include "cyfold/shared/GpuFrameDesc.h"

namespace cyfold {

struct FrameInfo {
    uint64_t uncompressedSize = 0ULL;
    uint32_t blockSize = kDefaultBlockSize;
    uint32_t blockCount = 0u;
    Profile profile = Profile::Fast;
    uint8_t level = 5u;
    uint16_t flags = 0u;
    uint32_t extraParam = 0u;
    uint64_t frameChecksumXxh64 = 0ULL;
    uint32_t directoryOffset = sizeof(gpu::FrameHeader);
    std::vector<gpu::BlockDesc> blocks;
};

// Returns a strict upper bound on the compressed .cyfold frame size for any input of size inputSize.
[[nodiscard]] size_t maxCompressedSize(size_t inputSize, uint32_t blockSize = kDefaultBlockSize) noexcept;

// Parses and validates the .cyfold FrameHeader + BlockDirectory without decompressing payloads.
[[nodiscard]] Result<FrameInfo> inspectFrame(
    std::span<const uint8_t> compressed,
    const DecodeLimits& limits = {}) noexcept;

// Compresses input into a complete .cyfold frame (deterministic regardless of thread count).
[[nodiscard]] Result<std::vector<uint8_t>> compress(
    std::span<const uint8_t> input,
    const CompressOptions& options = {});

// Compresses input into a caller-provided output buffer, returning exact written byte count.
[[nodiscard]] Result<size_t> compressToBuffer(
    std::span<const uint8_t> input,
    std::span<uint8_t> output,
    const CompressOptions& options = {});

// Decompresses a complete .cyfold frame into a newly allocated vector.
[[nodiscard]] Result<std::vector<uint8_t>> decompress(
    std::span<const uint8_t> compressed,
    const DecodeLimits& limits = {});

// Decompresses a complete .cyfold frame into a caller-provided output buffer.
[[nodiscard]] Result<size_t> decompressToBuffer(
    std::span<const uint8_t> compressed,
    std::span<uint8_t> output,
    const DecodeLimits& limits = {});

// Random-access decompression of a single independent block by index.
[[nodiscard]] Result<size_t> decompressBlock(
    std::span<const uint8_t> compressed,
    uint32_t blockIndex,
    std::span<uint8_t> blockOutput,
    const DecodeLimits& limits = {});

// Internal block codec hooks (implemented progressively across Jalons 1..3).
namespace detail {
[[nodiscard]] Status encodeBlock(
    std::span<const uint8_t> input,
    const CompressOptions& options,
    std::vector<uint8_t>& outPayload,
    BlockCodecMode& outMode,
    uint8_t& outSubMode,
    uint8_t& outParam0,
    uint8_t& outParam1);

[[nodiscard]] Status decodeBlockPayload(
    std::span<const uint8_t> payload,
    const gpu::BlockDesc& desc,
    std::span<uint8_t> output);
} // namespace detail

} // namespace cyfold
