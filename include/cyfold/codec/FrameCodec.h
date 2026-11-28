#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "cyfold/core/JobSystem.h"
#include "cyfold/core/Limits.h"
#include "cyfold/core/Status.h"
#include "cyfold/core/Types.h"
#include "cyfold/shared/GpuFrameDesc.h"

namespace cyfold {

struct FrameInfo {
    FrameLayout layout = FrameLayout::Classic; // payload layout (= container version byte)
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
// Validation is strict: directoryOffset == 48, every block except the last holds exactly blockSize
// bytes, payload offsets are 4-byte aligned, increasing and non-overlapping, and lie inside the frame.
[[nodiscard]] Result<FrameInfo> inspectFrame(
    std::span<const uint8_t> compressed,
    const DecodeLimits& limits = {});

// ---------------------------------------------------------------------------------------------
// Streaming API (game / asset-pack usage): parse the header and directory once, then decode any
// block from just its own payload bytes, e.g. read from disk at blocks[i].compressedOffset.
//
//   1. read 48 bytes                     -> frameDirectoryBytes(header)   = bytes to read in total
//   2. read header + directory           -> inspectFrameDirectory(bytes, fileSize)
//   3. per block: read its payload        -> decodeBlock(info, i, payload, out)   (any thread)
// ---------------------------------------------------------------------------------------------

// Size of FrameHeader + BlockDirectory for the frame whose first >= 48 bytes are `header`.
[[nodiscard]] Result<size_t> frameDirectoryBytes(
    std::span<const uint8_t> header,
    const DecodeLimits& limits = {});

// Parses header + directory only. `totalFrameBytes` is the size of the complete frame (payload
// offsets are validated against it); headerAndDirectory must hold at least frameDirectoryBytes().
[[nodiscard]] Result<FrameInfo> inspectFrameDirectory(
    std::span<const uint8_t> headerAndDirectory,
    uint64_t totalFrameBytes,
    const DecodeLimits& limits = {});

// Byte offset of block `desc` inside the frame / inside the decoded output.
[[nodiscard]] constexpr uint64_t blockCompressedOffset(const gpu::BlockDesc& desc) noexcept {
    return static_cast<uint64_t>(desc.compressedOffsetLo) | (static_cast<uint64_t>(desc.compressedOffsetHi) << 32u);
}
[[nodiscard]] constexpr uint64_t blockUncompressedOffset(const gpu::BlockDesc& desc) noexcept {
    return static_cast<uint64_t>(desc.uncompressedOffsetLo) | (static_cast<uint64_t>(desc.uncompressedOffsetHi) << 32u);
}

// Decodes block `blockIndex` of a parsed frame from its payload bytes alone
// (blockPayload.size() must equal blocks[blockIndex].compressedSize). Thread-safe, no heap
// allocation in steady state (per-thread scratch, see releaseThreadDecodeScratch()).
[[nodiscard]] Result<size_t> decodeBlock(
    const FrameInfo& info,
    uint32_t blockIndex,
    std::span<const uint8_t> blockPayload,
    std::span<uint8_t> blockOutput,
    const DecodeLimits& limits = {});

// Random access into an in-memory frame with a pre-parsed FrameInfo (no directory re-parse).
[[nodiscard]] Result<size_t> decompressBlock(
    const FrameInfo& info,
    std::span<const uint8_t> compressed,
    uint32_t blockIndex,
    std::span<uint8_t> blockOutput,
    const DecodeLimits& limits = {});

// Frees the calling thread's decode scratch buffers (they are otherwise kept for reuse and freed at
// thread exit). Call from long-lived worker threads after a loading burst to return the memory.
void releaseThreadDecodeScratch() noexcept;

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

// Same, decoding independent blocks in parallel through `jobs` (e.g. the engine's job system).
// Output is identical to the single-threaded call. Tip: DecodeLimits::streaming() skips the serial
// whole-frame hash while keeping per-block checksums.
[[nodiscard]] Result<size_t> decompressToBuffer(
    std::span<const uint8_t> compressed,
    std::span<uint8_t> output,
    const DecodeLimits& limits,
    IJobSystem& jobs);

// Random-access decompression of a single independent block by index.
// Parses the directory on every call: prefer the FrameInfo overload when decoding many blocks.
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

// Layout-aware variant (the 3-argument overload decodes classic-layout payloads).
[[nodiscard]] Status decodeBlockPayload(
    std::span<const uint8_t> payload,
    const gpu::BlockDesc& desc,
    std::span<uint8_t> output,
    FrameLayout layout);
} // namespace detail

} // namespace cyfold
