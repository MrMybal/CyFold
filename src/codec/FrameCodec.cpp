#include "core/Trace.h"

#include "cyfold/codec/FrameCodec.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

#include "cyfold/codec/BalancedCodec.h"
#include "cyfold/codec/FastCodec.h"
#include "cyfold/codec/ParallelFastCodec.h"
#include "LayoutCodecs.h"
#include "cyfold/codec/StructuredCodec.h"
#include "cyfold/codec/TextureCodec.h"
#include "cyfold/core/Cpu.h"
#include "cyfold/core/Hash.h"
#include "cyfold/core/JobSystem.h"

namespace cyfold {

namespace {

inline uint32_t readLe32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline void writeLe32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline uint64_t packU64(uint32_t lo, uint32_t hi) noexcept {
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
}

inline size_t alignUp4(size_t v) noexcept {
    return (v + 3u) & ~size_t{3u};
}

void serializeFrameHeader(const gpu::FrameHeader& h, uint8_t* dst) noexcept {
    writeLe32(dst + 0, h.magic0);
    writeLe32(dst + 4, h.magic1);
    writeLe32(dst + 8, h.uncompressedSizeLo);
    writeLe32(dst + 12, h.uncompressedSizeHi);
    writeLe32(dst + 16, h.blockSize);
    writeLe32(dst + 20, h.blockCount);
    writeLe32(dst + 24, h.profileAndFlags);
    writeLe32(dst + 28, h.extraParam);
    writeLe32(dst + 32, h.checksumLo);
    writeLe32(dst + 36, h.checksumHi);
    writeLe32(dst + 40, h.directoryOffset);
    writeLe32(dst + 44, h.headerChecksum);
}

gpu::FrameHeader deserializeFrameHeader(const uint8_t* src) noexcept {
    gpu::FrameHeader h{};
    h.magic0 = readLe32(src + 0);
    h.magic1 = readLe32(src + 4);
    h.uncompressedSizeLo = readLe32(src + 8);
    h.uncompressedSizeHi = readLe32(src + 12);
    h.blockSize = readLe32(src + 16);
    h.blockCount = readLe32(src + 20);
    h.profileAndFlags = readLe32(src + 24);
    h.extraParam = readLe32(src + 28);
    h.checksumLo = readLe32(src + 32);
    h.checksumHi = readLe32(src + 36);
    h.directoryOffset = readLe32(src + 40);
    h.headerChecksum = readLe32(src + 44);
    return h;
}

void serializeBlockDesc(const gpu::BlockDesc& b, uint8_t* dst) noexcept {
    writeLe32(dst + 0, b.compressedOffsetLo);
    writeLe32(dst + 4, b.compressedOffsetHi);
    writeLe32(dst + 8, b.compressedSize);
    writeLe32(dst + 12, b.uncompressedSize);
    writeLe32(dst + 16, b.uncompressedOffsetLo);
    writeLe32(dst + 20, b.uncompressedOffsetHi);
    writeLe32(dst + 24, b.blockCodecMode);
    writeLe32(dst + 28, b.blockChecksum32);
}

gpu::BlockDesc deserializeBlockDesc(const uint8_t* src) noexcept {
    gpu::BlockDesc b{};
    b.compressedOffsetLo = readLe32(src + 0);
    b.compressedOffsetHi = readLe32(src + 4);
    b.compressedSize = readLe32(src + 8);
    b.uncompressedSize = readLe32(src + 12);
    b.uncompressedOffsetLo = readLe32(src + 16);
    b.uncompressedOffsetHi = readLe32(src + 20);
    b.blockCodecMode = readLe32(src + 24);
    b.blockChecksum32 = readLe32(src + 28);
    return b;
}

uint32_t packBlockMode(BlockCodecMode mode, uint8_t subMode, uint8_t p0, uint8_t p1) noexcept {
    return static_cast<uint32_t>(mode) |
           (static_cast<uint32_t>(subMode) << 8u) |
           (static_cast<uint32_t>(p0) << 16u) |
           (static_cast<uint32_t>(p1) << 24u);
}

// True when `payloadBytes` is strictly smaller than `rawBytes` and saves at least minSavingsPercent.
inline bool savesEnough(size_t payloadBytes, size_t rawBytes, uint8_t minSavingsPercent) noexcept {
    if (payloadBytes >= rawBytes) {
        return false;
    }
    return static_cast<uint64_t>(payloadBytes) * 100u <=
           static_cast<uint64_t>(rawBytes) * (100u - static_cast<uint64_t>(minSavingsPercent));
}

// Decode-speed class of an encoded block: 0 = memcpy, 1 = LZ only, 2 = rANS + LZ.
inline uint32_t decodeCostClass(BlockCodecMode mode, std::span<const uint8_t> payload) noexcept {
    switch (mode) {
        case BlockCodecMode::StoredRaw: return 0u;
        case BlockCodecMode::Fast: return 1u;
        case BlockCodecMode::Balanced: return 2u;
        case BlockCodecMode::Structured: {
            const uint32_t inner = payload.size() >= sizeof(gpu::StructuredBlockHeader) ? readLe32(payload.data() + 8u) : 0u;
            return inner == gpu::kBlockModeBalanced ? 2u : 1u;
        }
        case BlockCodecMode::Texture: return 2u;
    }
    return 2u;
}

} // namespace

namespace detail {

Status encodeBlock(
    std::span<const uint8_t> input,
    const CompressOptions& options,
    std::vector<uint8_t>& outPayload,
    BlockCodecMode& outMode,
    uint8_t& outSubMode,
    uint8_t& outParam0,
    uint8_t& outParam1) {
    CYFOLD_TRACE_SCOPE("CyFold.SelectCodec");
    outSubMode = 0u;
    outParam0 = 0u;
    outParam1 = 0u;

    switch (options.profile) {
        case Profile::Fast: {
            outMode = BlockCodecMode::Fast;
            return encodeFastForLayout(options.frameLayout, input, options.level, outPayload);
        }
        case Profile::Balanced: {
            outMode = BlockCodecMode::Balanced;
            return encodeBalancedForLayout(options.frameLayout, input, options.level, outPayload);
        }
        case Profile::Structured: {
            outMode = BlockCodecMode::Structured;
            return encodeStructuredBlock(input, options, outPayload, outSubMode, outParam0);
        }
        case Profile::Texture: {
            outMode = BlockCodecMode::Texture;
            return encodeTextureBlock(input, options, outPayload, outSubMode);
        }
        case Profile::Auto: {
            // Candidates (deterministic, level-dependent effort): Fast, Balanced (level >= 3) and
            // Structured with automatic filters (level >= 2): levels 2..5 encode the single stride
            // the O(n) estimator ranks best among 2/4/8; level >= 6 fully encodes all three.
            struct Candidate {
                std::vector<uint8_t> payload;
                BlockCodecMode mode = BlockCodecMode::StoredRaw;
                uint8_t subMode = 0u;
                uint8_t param0 = 0u;
            };
            Candidate best[3]; // best per decode-cost class (index = class)
            bool hasBest[3] = {false, false, false};
            auto offer = [&](Candidate&& c) {
                const uint32_t cls = decodeCostClass(c.mode, c.payload);
                if (!hasBest[cls] || c.payload.size() < best[cls].payload.size()) {
                    best[cls] = std::move(c);
                    hasBest[cls] = true;
                }
            };

            {
                Candidate c;
                c.mode = BlockCodecMode::Fast;
                Status st = encodeFastForLayout(options.frameLayout, input, options.level, c.payload);
                if (!st.isOk()) return st;
                offer(std::move(c));
            }
            if (options.level >= 3u) {
                Candidate c;
                c.mode = BlockCodecMode::Balanced;
                Status st = encodeBalancedForLayout(options.frameLayout, input, options.level, c.payload);
                if (!st.isOk()) return st;
                offer(std::move(c));
            }
            if (options.level >= 2u) {
                const uint8_t estimated[] = {estimateBestStructuredStride(input)};
                const uint8_t strides248[] = {2u, 4u, 8u};
                const std::span<const uint8_t> strides =
                    options.level >= 6u ? std::span<const uint8_t>(strides248) : std::span<const uint8_t>(estimated);
                for (uint8_t stride : strides) {
                    CompressOptions so = options;
                    so.structuredStride = stride;
                    so.structuredFilterMask = static_cast<uint8_t>(StructuredFilter::Auto);
                    Candidate c;
                    c.mode = BlockCodecMode::Structured;
                    Status st = encodeStructuredBlock(input, so, c.payload, c.subMode, c.param0);
                    if (!st.isOk()) return st;
                    offer(std::move(c));
                }
            }

            // Prefer the fast-to-decode winner unless the rANS-based one is clearly smaller.
            uint32_t pick = hasBest[1] ? 1u : 2u;
            if (hasBest[1] && hasBest[2]) {
                const uint64_t fastBytes = best[1].payload.size();
                const uint64_t slowBytes = best[2].payload.size();
                if (slowBytes * 100u <= fastBytes * (100u - options.autoSlowerModeMinGainPercent)) {
                    pick = 2u;
                }
            }
            outPayload = std::move(best[pick].payload);
            outMode = best[pick].mode;
            outSubMode = best[pick].subMode;
            outParam0 = best[pick].param0;
            return Status::ok();
        }
        default: {
            outPayload.assign(input.begin(), input.end());
            outMode = BlockCodecMode::StoredRaw;
            return Status::ok();
        }
    }
}

Status decodeBlockPayload(
    std::span<const uint8_t> payload,
    const gpu::BlockDesc& desc,
    std::span<uint8_t> output,
    FrameLayout layout) {
    const auto mode = static_cast<BlockCodecMode>(desc.blockCodecMode & 0xFFu);
    if (output.size() < desc.uncompressedSize) {
        return Status::error(ErrorCode::OutputBufferTooSmall, "Block output buffer is too small");
    }
    if (!isValidFrameLayout(layout)) {
        return Status::error(ErrorCode::UnsupportedVersion, "Unsupported .cyfold frame layout");
    }

    switch (mode) {
        case BlockCodecMode::StoredRaw:
            if (payload.size() != desc.uncompressedSize) {
                return Status::error(
                    ErrorCode::CorruptedStream,
                    "StoredRaw block compressedSize does not match uncompressedSize");
            }
            if (desc.uncompressedSize > 0u) {
                std::memcpy(output.data(), payload.data(), desc.uncompressedSize);
            }
            return Status::ok();
        case BlockCodecMode::Fast:
            return decodeFastForLayout(layout, payload, output.first(desc.uncompressedSize));
        case BlockCodecMode::Balanced:
            return decodeBalancedForLayout(layout, payload, output.first(desc.uncompressedSize));
        case BlockCodecMode::Structured:
            return decodeStructuredBlock(payload, output.first(desc.uncompressedSize), layout);
        case BlockCodecMode::Texture:
            return decodeTextureBlock(payload, output.first(desc.uncompressedSize), layout);
        default:
            return Status::error(ErrorCode::UnsupportedProfile, "Unsupported block codec mode");
    }
}

Status decodeBlockPayload(
    std::span<const uint8_t> payload,
    const gpu::BlockDesc& desc,
    std::span<uint8_t> output) {
    return decodeBlockPayload(payload, desc, output, FrameLayout::Classic);
}

} // namespace detail

size_t maxCompressedSize(size_t inputSize, uint32_t blockSize) noexcept {
    const uint32_t effectiveBlockSize = isValidBlockSizeForLayout(blockSize, FrameLayout::Parallel) ? blockSize : kDefaultBlockSize;
    const size_t blockCount =
        inputSize == 0u ? 0u : ((inputSize + effectiveBlockSize - 1u) / effectiveBlockSize);
    const size_t headerBytes = sizeof(gpu::FrameHeader);
    const size_t dirBytes = blockCount * sizeof(gpu::BlockDesc);
    // Zero-expansion guarantee: each block falls back to StoredRaw if not smaller, plus up to 3B alignment pad.
    const size_t payloadWorst = inputSize + blockCount * 4u;
    return headerBytes + dirBytes + payloadWorst;
}

namespace {

// Validates the 48-byte FrameHeader and returns it; shared by every parsing entry point.
Status validateFrameHeader(
    std::span<const uint8_t> bytes,
    uint64_t totalFrameBytes,
    const DecodeLimits& limits,
    gpu::FrameHeader& outHdr) {
    if (bytes.size() < sizeof(gpu::FrameHeader) || totalFrameBytes < sizeof(gpu::FrameHeader)) {
        return Status::error(ErrorCode::TruncatedInput, "Compressed buffer smaller than FrameHeader");
    }

    const gpu::FrameHeader hdr = deserializeFrameHeader(bytes.data());
    if (hdr.magic0 != gpu::kFrameMagic0 || (hdr.magic1 & 0x00FFFFFFu) != (gpu::kFrameMagic1 & 0x00FFFFFFu)) {
        return Status::error(ErrorCode::InvalidMagic, "Invalid .cyfold frame magic");
    }
    const auto layout = static_cast<FrameLayout>((hdr.magic1 >> 24u) & 0xFFu);
    if (!isValidFrameLayout(layout)) {
        return Status::error(ErrorCode::UnsupportedVersion, "Unsupported .cyfold format version");
    }

    if (limits.verifyHeaderChecksum) {
        const uint32_t expectedHdrCrc = static_cast<uint32_t>(xxh64(bytes.data(), 44u, 0ULL));
        if (hdr.headerChecksum != expectedHdrCrc) {
            return Status::error(ErrorCode::CorruptedHeader, "FrameHeader checksum mismatch");
        }
    }

    if (!isValidBlockSizeForLayout(hdr.blockSize, layout) || hdr.blockSize > limits.maxBlockSize) {
        return Status::error(ErrorCode::CorruptedHeader, "Invalid or disallowed blockSize");
    }

    const uint64_t uncompressedSize = packU64(hdr.uncompressedSizeLo, hdr.uncompressedSizeHi);
    if (uncompressedSize > limits.maxUncompressedBytes) {
        return Status::error(
            ErrorCode::LimitExceeded,
            "Frame uncompressedSize exceeds DecodeLimits::maxUncompressedBytes");
    }
    if (hdr.blockCount > limits.maxBlockCount) {
        return Status::error(
            ErrorCode::LimitExceeded,
            "Frame blockCount exceeds DecodeLimits::maxBlockCount");
    }

    // uncompressedSize <= maxUncompressedBytes: guard the rounding addition against wrap-around.
    const uint64_t expectedBlocks =
        uncompressedSize == 0ULL ? 0ULL
                                 : (uncompressedSize / hdr.blockSize + ((uncompressedSize % hdr.blockSize) != 0u ? 1u : 0u));
    if (expectedBlocks != static_cast<uint64_t>(hdr.blockCount)) {
        return Status::error(
            ErrorCode::CorruptedHeader,
            "Frame blockCount inconsistent with uncompressedSize and blockSize");
    }

    if (limits.maxExpansionRatio > 0u && uncompressedSize > 0ULL) {
        const uint64_t maxAllowed = totalFrameBytes * static_cast<uint64_t>(limits.maxExpansionRatio);
        const bool overflowed = totalFrameBytes != 0u && maxAllowed / totalFrameBytes != limits.maxExpansionRatio;
        if (!overflowed && uncompressedSize > maxAllowed &&
            uncompressedSize > static_cast<uint64_t>(hdr.blockSize)) {
            return Status::error(
                ErrorCode::LimitExceeded,
                "Frame expansion ratio exceeds DecodeLimits::maxExpansionRatio");
        }
    }

    const uint8_t profileRaw = static_cast<uint8_t>(hdr.profileAndFlags & 0xFFu);
    if (profileRaw > static_cast<uint8_t>(Profile::Auto)) {
        return Status::error(ErrorCode::UnsupportedProfile, "Unknown profile id in FrameHeader");
    }

    // The block directory always follows the header immediately (spec: directoryOffset == 48);
    // GPU decoders address it with 32-bit word loads, so any other value is rejected.
    if (hdr.directoryOffset != sizeof(gpu::FrameHeader)) {
        return Status::error(ErrorCode::CorruptedHeader, "Invalid BlockDirectory offset");
    }

    const uint64_t dirBytes = static_cast<uint64_t>(hdr.blockCount) * sizeof(gpu::BlockDesc);
    if (dirBytes > totalFrameBytes - hdr.directoryOffset) {
        return Status::error(ErrorCode::TruncatedInput, "BlockDirectory extends past end of frame");
    }

    outHdr = hdr;
    return Status::ok();
}

Result<FrameInfo> parseFrame(
    std::span<const uint8_t> headerAndDirectory,
    uint64_t totalFrameBytes,
    const DecodeLimits& limits) {
    gpu::FrameHeader hdr{};
    Status st = validateFrameHeader(headerAndDirectory, totalFrameBytes, limits, hdr);
    if (!st.isOk()) {
        return st;
    }

    const uint64_t dirBytes = static_cast<uint64_t>(hdr.blockCount) * sizeof(gpu::BlockDesc);
    const uint64_t dirEnd = static_cast<uint64_t>(hdr.directoryOffset) + dirBytes;
    if (dirEnd > headerAndDirectory.size()) {
        return Status::error(ErrorCode::TruncatedInput, "BlockDirectory bytes not provided");
    }

    const uint64_t uncompressedSize = packU64(hdr.uncompressedSizeLo, hdr.uncompressedSizeHi);
    const uint8_t profileRaw = static_cast<uint8_t>(hdr.profileAndFlags & 0xFFu);

    FrameInfo info{};
    info.layout = static_cast<FrameLayout>((hdr.magic1 >> 24u) & 0xFFu);
    info.uncompressedSize = uncompressedSize;
    info.blockSize = hdr.blockSize;
    info.blockCount = hdr.blockCount;
    info.profile = static_cast<Profile>(profileRaw);
    info.level = static_cast<uint8_t>((hdr.profileAndFlags >> 8u) & 0xFFu);
    info.flags = static_cast<uint16_t>((hdr.profileAndFlags >> 16u) & 0xFFFFu);
    info.extraParam = hdr.extraParam;
    info.frameChecksumXxh64 = packU64(hdr.checksumLo, hdr.checksumHi);
    info.directoryOffset = hdr.directoryOffset;
    info.blocks.resize(hdr.blockCount);

    uint64_t runningUncompressed = 0ULL;
    uint64_t nextPayloadMin = dirEnd; // payloads follow the directory, in block order, without overlap

    for (uint32_t i = 0u; i < hdr.blockCount; ++i) {
        const size_t entryOffset =
            static_cast<size_t>(hdr.directoryOffset) + static_cast<size_t>(i) * sizeof(gpu::BlockDesc);
        const gpu::BlockDesc b = deserializeBlockDesc(headerAndDirectory.data() + entryOffset);

        const uint64_t compOff = packU64(b.compressedOffsetLo, b.compressedOffsetHi);
        const uint64_t uncompOff = packU64(b.uncompressedOffsetLo, b.uncompressedOffsetHi);

        // Every block but the last holds exactly blockSize bytes; the last holds the remainder.
        const uint64_t expectedSize = std::min<uint64_t>(hdr.blockSize, uncompressedSize - runningUncompressed);
        if (b.uncompressedSize == 0u || b.uncompressedSize != expectedSize) {
            return Status::error(ErrorCode::CorruptedHeader, "Invalid block uncompressedSize");
        }
        if (uncompOff != runningUncompressed) {
            return Status::error(ErrorCode::CorruptedHeader, "Non-contiguous block uncompressedOffset");
        }
        if ((compOff & 3u) != 0u) {
            return Status::error(ErrorCode::CorruptedHeader, "Block payload offset not 4-byte aligned");
        }
        if (compOff < nextPayloadMin) {
            return Status::error(ErrorCode::CorruptedHeader, "Block payloads overlap or are out of order");
        }
        if (compOff > totalFrameBytes ||
            static_cast<uint64_t>(b.compressedSize) > totalFrameBytes - compOff) {
            return Status::error(ErrorCode::TruncatedInput, "Block compressed payload out of bounds");
        }
        const uint32_t mode = b.blockCodecMode & 0xFFu;
        if (mode > gpu::kBlockModeTexture) {
            return Status::error(ErrorCode::UnsupportedProfile, "Unknown BlockCodecMode in directory");
        }

        info.blocks[i] = b;
        runningUncompressed += b.uncompressedSize;
        nextPayloadMin = compOff + b.compressedSize;
    }

    if (runningUncompressed != uncompressedSize) {
        return Status::error(ErrorCode::CorruptedHeader, "Sum of block sizes != frame uncompressedSize");
    }

    return info;
}

// Decodes block bi of an in-memory frame (payload bounds already validated by parseFrame).
Status decodeOneBlock(
    const FrameInfo& info,
    uint32_t bi,
    std::span<const uint8_t> payload,
    std::span<uint8_t> outSlice,
    const DecodeLimits& limits) {
    CYFOLD_TRACE_SCOPE("CyFold.DecodeOneBlock");
    const gpu::BlockDesc& desc = info.blocks[bi];
    Status st = detail::decodeBlockPayload(payload, desc, outSlice, info.layout);
    if (!st.isOk()) {
        return st;
    }
    if (limits.verifyBlockChecksums && (info.flags & kFrameFlagHasBlockChecksums) != 0u) {
        const uint32_t actualCrc = static_cast<uint32_t>(xxh64(outSlice.data(), desc.uncompressedSize));
        if (actualCrc != desc.blockChecksum32) {
            return Status::error(ErrorCode::ChecksumMismatch, "Block XXH64 checksum mismatch");
        }
    }
    return Status::ok();
}

Result<size_t> decompressFrameInto(
    const FrameInfo& info,
    std::span<const uint8_t> compressed,
    std::span<uint8_t> output,
    const DecodeLimits& limits,
    IJobSystem* jobs) {
    CYFOLD_TRACE_SCOPE("CyFold.DecodeFrame");
    CYFOLD_TRACE_VALUE(decompressInputBytes, compressed.size());
    CYFOLD_TRACE_VALUE(blockCount, info.blockCount);
    if (output.size() < info.uncompressedSize) {
        return Status::error(ErrorCode::OutputBufferTooSmall, "Output buffer smaller than uncompressedSize");
    }

    auto blockSpans = [&](uint32_t bi, std::span<const uint8_t>& payload, std::span<uint8_t>& outSlice) {
        const gpu::BlockDesc& desc = info.blocks[bi];
        payload = compressed.subspan(static_cast<size_t>(blockCompressedOffset(desc)), desc.compressedSize);
        outSlice = output.subspan(static_cast<size_t>(blockUncompressedOffset(desc)), desc.uncompressedSize);
    };

    if (jobs != nullptr && info.blockCount > 1u) {
        // Each worker writes only its own block's output range and its own status slot.
        std::vector<Status> statuses(info.blockCount);
        jobs->parallelFor(info.blockCount, [&](uint32_t bi) {
            std::span<const uint8_t> payload;
            std::span<uint8_t> outSlice;
            blockSpans(bi, payload, outSlice);
            statuses[bi] = decodeOneBlock(info, bi, payload, outSlice, limits);
        });
        for (auto& s : statuses) {
            if (!s.isOk()) {
                return std::move(s);
            }
        }
    } else {
        for (uint32_t bi = 0u; bi < info.blockCount; ++bi) {
            std::span<const uint8_t> payload;
            std::span<uint8_t> outSlice;
            blockSpans(bi, payload, outSlice);
            Status st = decodeOneBlock(info, bi, payload, outSlice, limits);
            if (!st.isOk()) {
                return st;
            }
        }
    }

    if (limits.verifyFrameChecksum && (info.flags & kFrameFlagHasFrameChecksum) != 0u) {
        const uint64_t actualHash = xxh64(output.data(), static_cast<size_t>(info.uncompressedSize));
        if (actualHash != info.frameChecksumXxh64) {
            return Status::error(ErrorCode::ChecksumMismatch, "Frame XXH64 checksum mismatch");
        }
    }

    CYFOLD_TRACE_VALUE(decompressOutputBytes, info.uncompressedSize);
    return static_cast<size_t>(info.uncompressedSize);
}

} // namespace

Result<FrameInfo> inspectFrame(
    std::span<const uint8_t> compressed,
    const DecodeLimits& limits) {
    CYFOLD_TRACE_SCOPE("CyFold.InspectFrame");
    auto result = parseFrame(compressed, compressed.size(), limits);
    if (!result.isOk()) {
        CYFOLD_TRACE_LOG(Error, "CyFold.Frame", result.status().message.c_str());
    }
    return result;
}

Result<size_t> frameDirectoryBytes(
    std::span<const uint8_t> header,
    const DecodeLimits& limits) {
    CYFOLD_TRACE_SCOPE("CyFold.DirectoryBytes");
    gpu::FrameHeader hdr{};
    // Total frame size is not known yet: validate the header against the largest possible frame.
    Status st = validateFrameHeader(header, (std::numeric_limits<uint64_t>::max)(), limits, hdr);
    if (!st.isOk()) {
        return st;
    }
    return static_cast<size_t>(hdr.directoryOffset) +
           static_cast<size_t>(hdr.blockCount) * sizeof(gpu::BlockDesc);
}

Result<FrameInfo> inspectFrameDirectory(
    std::span<const uint8_t> headerAndDirectory,
    uint64_t totalFrameBytes,
    const DecodeLimits& limits) {
    CYFOLD_TRACE_SCOPE("CyFold.InspectDirectory");
    return parseFrame(headerAndDirectory, totalFrameBytes, limits);
}

Result<size_t> decodeBlock(
    const FrameInfo& info,
    uint32_t blockIndex,
    std::span<const uint8_t> blockPayload,
    std::span<uint8_t> blockOutput,
    const DecodeLimits& limits) {
    CYFOLD_TRACE_SCOPE("CyFold.DecodeBlock");
    if (blockIndex >= info.blockCount || blockIndex >= info.blocks.size()) {
        return Status::error(ErrorCode::InvalidBlockIndex, "Block index out of range");
    }
    const gpu::BlockDesc& desc = info.blocks[blockIndex];
    if (blockPayload.size() != desc.compressedSize) {
        return Status::error(ErrorCode::TruncatedInput, "Block payload size != directory compressedSize");
    }
    if (blockOutput.size() < desc.uncompressedSize) {
        return Status::error(ErrorCode::OutputBufferTooSmall, "Block output buffer is too small");
    }
    Status st = decodeOneBlock(info, blockIndex, blockPayload, blockOutput.first(desc.uncompressedSize), limits);
    if (!st.isOk()) {
        return st;
    }
    return static_cast<size_t>(desc.uncompressedSize);
}

Result<size_t> decompressBlock(
    const FrameInfo& info,
    std::span<const uint8_t> compressed,
    uint32_t blockIndex,
    std::span<uint8_t> blockOutput,
    const DecodeLimits& limits) {
    CYFOLD_TRACE_SCOPE("CyFold.DecompressBlock");
    if (blockIndex >= info.blockCount || blockIndex >= info.blocks.size()) {
        return Status::error(ErrorCode::InvalidBlockIndex, "Block index out of range");
    }
    const gpu::BlockDesc& desc = info.blocks[blockIndex];
    const uint64_t compOff = blockCompressedOffset(desc);
    if (compOff > compressed.size() || desc.compressedSize > compressed.size() - compOff) {
        return Status::error(ErrorCode::TruncatedInput, "Block compressed payload out of bounds");
    }
    return decodeBlock(info, blockIndex, compressed.subspan(static_cast<size_t>(compOff), desc.compressedSize),
                       blockOutput, limits);
}

Result<std::vector<uint8_t>> compress(
    std::span<const uint8_t> input,
    const CompressOptions& options) {
    CYFOLD_TRACE_SCOPE("CyFold.Compress");
    CYFOLD_TRACE_VALUE(compressInputBytes, input.size());
    if (!isValidFrameLayout(options.frameLayout)) {
        return Status::error(ErrorCode::InvalidArgument, "Unknown frameLayout");
    }
    const bool parallelLayout = options.frameLayout == FrameLayout::Parallel;
    if (!isValidBlockSizeForLayout(options.blockSize, options.frameLayout)) {
        return Status::error(ErrorCode::InvalidArgument,
                             parallelLayout ? "blockSize must be 16384, 32768, 65536, 131072 or 262144"
                                            : "blockSize must be 16384, 32768, or 65536");
    }
    if (options.level < 1u || options.level > 9u) {
        return Status::error(ErrorCode::InvalidArgument, "Compression level must be in [1, 9]");
    }
    if (static_cast<uint8_t>(options.profile) > static_cast<uint8_t>(Profile::Auto)) {
        return Status::error(ErrorCode::InvalidArgument, "Unknown compression profile");
    }
    if (options.minSavingsPercent > 99u || options.autoSlowerModeMinGainPercent > 99u) {
        return Status::error(ErrorCode::InvalidArgument, "Percent options must be in [0, 99]");
    }

    // For Texture RDO mode, precondition per block and keep RDO only when it strictly improves size
    // over lossless (guarantees size(RDO) <= size(Lossless) and exact XXH64 checksum consistency).
    const bool useTextureRdo =
        (options.profile == Profile::Texture && options.rdoLambda > 0.0f && !options.forceStoredRaw &&
         !input.empty());
    std::vector<uint8_t> finalDecodedInput;
    if (useTextureRdo) {
        finalDecodedInput.assign(input.begin(), input.end());
    }

    const uint32_t blockSize = options.blockSize;
    const uint64_t totalSize = static_cast<uint64_t>(input.size());
    const uint64_t blockCount64 =
        totalSize == 0ULL ? 0ULL : ((totalSize + blockSize - 1ULL) / blockSize);
    if (blockCount64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        return Status::error(ErrorCode::LimitExceeded, "Input exceeds maximum block count");
    }
    const uint32_t blockCount = static_cast<uint32_t>(blockCount64);

    struct EncodedBlock {
        std::vector<uint8_t> payload;
        BlockCodecMode mode = BlockCodecMode::StoredRaw;
        uint8_t subMode = 0u;
        uint8_t param0 = 0u;
        uint8_t param1 = 0u;
        uint32_t uncompressedSize = 0u;
        uint64_t uncompressedOffset = 0ULL;
        uint32_t blockChecksum32 = 0u;
        Status status = Status::ok();
    };

    std::vector<EncodedBlock> encodedBlocks(blockCount);

    auto encodeOne = [&](uint32_t bi) {
        const uint64_t offset = static_cast<uint64_t>(bi) * static_cast<uint64_t>(blockSize);
        const uint32_t len = static_cast<uint32_t>(
            std::min<uint64_t>(blockSize, totalSize - offset));
        const std::span<const uint8_t> slice(input.data() + offset, len);

        EncodedBlock& dst = encodedBlocks[bi];
        dst.uncompressedSize = len;
        dst.uncompressedOffset = offset;

        if (options.forceStoredRaw) {
            dst.payload.assign(slice.begin(), slice.end());
            dst.mode = BlockCodecMode::StoredRaw;
            dst.subMode = 0u;
            dst.param0 = 0u;
            dst.param1 = 0u;
            if (options.writeBlockChecksums) {
                dst.blockChecksum32 = static_cast<uint32_t>(xxh64(slice));
            }
            return;
        }

        if (useTextureRdo) {
            CompressOptions losslessOpts = options;
            losslessOpts.rdoLambda = 0.0f;

            std::vector<uint8_t> losslessPayload;
            BlockCodecMode losslessMode = BlockCodecMode::Texture;
            uint8_t losslessSub = 0u, losslessP0 = 0u, losslessP1 = 0u;
            Status stL = detail::encodeBlock(
                slice, losslessOpts, losslessPayload, losslessMode, losslessSub, losslessP0, losslessP1);
            if (!stL.isOk()) {
                dst.status = std::move(stL);
                return;
            }

            std::vector<uint8_t> rdoSlice;
            preconditionTextureRdo(options.textureFormat, slice, options.rdoLambda, rdoSlice);

            std::vector<uint8_t> rdoPayload;
            BlockCodecMode rdoMode = BlockCodecMode::Texture;
            uint8_t rdoSub = 0u, rdoP0 = 0u, rdoP1 = 0u;
            Status stR = detail::encodeBlock(
                rdoSlice, losslessOpts, rdoPayload, rdoMode, rdoSub, rdoP0, rdoP1);
            if (!stR.isOk()) {
                dst.status = std::move(stR);
                return;
            }

            if (rdoPayload.size() < losslessPayload.size()) {
                // Mark RDO flag bit in TextureBlockHeader (offset 12)
                if (rdoPayload.size() >= sizeof(gpu::TextureBlockHeader)) {
                    writeLe32(rdoPayload.data() + 12u, 1u);
                }
                dst.payload = std::move(rdoPayload);
                dst.mode = rdoMode;
                dst.subMode = rdoSub;
                dst.param0 = rdoP0;
                dst.param1 = rdoP1;
                std::memcpy(finalDecodedInput.data() + offset, rdoSlice.data(), len);
                if (options.writeBlockChecksums) {
                    dst.blockChecksum32 = static_cast<uint32_t>(xxh64(rdoSlice));
                }
            } else {
                dst.payload = std::move(losslessPayload);
                dst.mode = losslessMode;
                dst.subMode = losslessSub;
                dst.param0 = losslessP0;
                dst.param1 = losslessP1;
                if (options.writeBlockChecksums) {
                    dst.blockChecksum32 = static_cast<uint32_t>(xxh64(slice));
                }
            }

            if (dst.mode != BlockCodecMode::StoredRaw &&
                !savesEnough(dst.payload.size(), len, options.minSavingsPercent)) {
                const std::span<const uint8_t> rawFinal(
                    finalDecodedInput.data() + offset, len);
                dst.payload.assign(rawFinal.begin(), rawFinal.end());
                dst.mode = BlockCodecMode::StoredRaw;
                dst.subMode = 0u;
                dst.param0 = 0u;
                dst.param1 = 0u;
            }
            return;
        }

        if (options.writeBlockChecksums) {
            dst.blockChecksum32 = static_cast<uint32_t>(xxh64(slice));
        }

        Status st = detail::encodeBlock(
            slice, options, dst.payload, dst.mode, dst.subMode, dst.param0, dst.param1);
        if (!st.isOk()) {
            dst.status = std::move(st);
            return;
        }

        // Strict zero-expansion guarantee: fallback to StoredRaw if encoded payload is not strictly
        // smaller, or does not save at least minSavingsPercent (raw blocks decode at memcpy speed).
        if (dst.mode != BlockCodecMode::StoredRaw && !savesEnough(dst.payload.size(), len, options.minSavingsPercent)) {
            dst.payload.assign(slice.begin(), slice.end());
            dst.mode = BlockCodecMode::StoredRaw;
            dst.subMode = 0u;
            dst.param0 = 0u;
            dst.param1 = 0u;
        }
    };

    if (blockCount > 0u) {
        if (options.jobSystem != nullptr) {
            options.jobSystem->parallelFor(blockCount, encodeOne);
        } else if (options.maxThreads > 1u && blockCount > 1u) {
            DefaultJobSystem pool(options.maxThreads);
            pool.parallelFor(blockCount, encodeOne);
        } else {
            InlineJobSystem inlineJobs;
            inlineJobs.parallelFor(blockCount, encodeOne);
        }
    }

    for (const auto& eb : encodedBlocks) {
        if (!eb.status.isOk()) {
            return eb.status;
        }
    }

    const size_t headerBytes = sizeof(gpu::FrameHeader);
    const size_t dirBytes = static_cast<size_t>(blockCount) * sizeof(gpu::BlockDesc);
    size_t totalCompressedBytes = headerBytes + dirBytes;
    for (const auto& eb : encodedBlocks) {
        totalCompressedBytes += alignUp4(eb.payload.size());
    }

    std::vector<uint8_t> out(totalCompressedBytes, 0u);

    uint16_t flags = kFrameFlagDeterministic;
    if (options.writeFrameChecksum) {
        flags = static_cast<uint16_t>(flags | kFrameFlagHasFrameChecksum);
    }
    if (options.writeBlockChecksums) {
        flags = static_cast<uint16_t>(flags | kFrameFlagHasBlockChecksums);
    }

    const std::span<const uint8_t> hashTarget = useTextureRdo ? std::span<const uint8_t>(finalDecodedInput) : input;
    const uint64_t frameHash = options.writeFrameChecksum ? xxh64(hashTarget) : 0ULL;

    uint32_t extraParam = 0u;
    if (options.profile == Profile::Structured) {
        extraParam = options.structuredStride;
    } else if (options.profile == Profile::Texture) {
        extraParam = static_cast<uint32_t>(options.textureFormat);
    }

    gpu::FrameHeader hdr{};
    hdr.magic0 = gpu::kFrameMagic0;
    hdr.magic1 = parallelLayout ? gpu::kFrameMagic1Parallel : gpu::kFrameMagic1;
    hdr.uncompressedSizeLo = static_cast<uint32_t>(totalSize & 0xFFFFFFFFULL);
    hdr.uncompressedSizeHi = static_cast<uint32_t>((totalSize >> 32u) & 0xFFFFFFFFULL);
    hdr.blockSize = blockSize;
    hdr.blockCount = blockCount;
    hdr.profileAndFlags = static_cast<uint32_t>(options.profile) |
                          (static_cast<uint32_t>(options.level) << 8u) |
                          (static_cast<uint32_t>(flags) << 16u);
    hdr.extraParam = extraParam;
    hdr.checksumLo = static_cast<uint32_t>(frameHash & 0xFFFFFFFFULL);
    hdr.checksumHi = static_cast<uint32_t>((frameHash >> 32u) & 0xFFFFFFFFULL);
    hdr.directoryOffset = static_cast<uint32_t>(headerBytes);
    hdr.headerChecksum = 0u;

    serializeFrameHeader(hdr, out.data());
    hdr.headerChecksum = static_cast<uint32_t>(xxh64(out.data(), 44u, 0ULL));
    writeLe32(out.data() + 44u, hdr.headerChecksum);

    size_t writeCursor = headerBytes + dirBytes;
    for (uint32_t bi = 0u; bi < blockCount; ++bi) {
        const EncodedBlock& eb = encodedBlocks[bi];
        gpu::BlockDesc desc{};
        desc.compressedOffsetLo = static_cast<uint32_t>(writeCursor & 0xFFFFFFFFULL);
        desc.compressedOffsetHi = static_cast<uint32_t>((static_cast<uint64_t>(writeCursor) >> 32u) & 0xFFFFFFFFULL);
        desc.compressedSize = static_cast<uint32_t>(eb.payload.size());
        desc.uncompressedSize = eb.uncompressedSize;
        desc.uncompressedOffsetLo = static_cast<uint32_t>(eb.uncompressedOffset & 0xFFFFFFFFULL);
        desc.uncompressedOffsetHi = static_cast<uint32_t>((eb.uncompressedOffset >> 32u) & 0xFFFFFFFFULL);
        desc.blockCodecMode = packBlockMode(eb.mode, eb.subMode, eb.param0, eb.param1);
        desc.blockChecksum32 = eb.blockChecksum32;

        serializeBlockDesc(desc, out.data() + headerBytes + static_cast<size_t>(bi) * sizeof(gpu::BlockDesc));
        if (!eb.payload.empty()) {
            bulkCopyBytes(out.data() + writeCursor, eb.payload.data(), eb.payload.size());
        }
        writeCursor += alignUp4(eb.payload.size());
    }

    CYFOLD_TRACE_VALUE(compressOutputBytes, out.size());
    return out;
}

Result<size_t> compressToBuffer(
    std::span<const uint8_t> input,
    std::span<uint8_t> output,
    const CompressOptions& options) {
    CYFOLD_TRACE_SCOPE("CyFold.CompressToBuffer");
    auto res = compress(input, options);
    if (!res.isOk()) {
        return res.status();
    }
    const auto& bytes = res.value();
    if (bytes.size() > output.size()) {
        return Status::error(ErrorCode::OutputBufferTooSmall, "Provided output buffer is too small");
    }
    if (!bytes.empty()) {
        bulkCopyBytes(output.data(), bytes.data(), bytes.size());
    }
    return bytes.size();
}

Result<size_t> decompressBlock(
    std::span<const uint8_t> compressed,
    uint32_t blockIndex,
    std::span<uint8_t> blockOutput,
    const DecodeLimits& limits) {
    CYFOLD_TRACE_SCOPE("CyFold.DecompressBlock");
    auto infoRes = inspectFrame(compressed, limits);
    if (!infoRes.isOk()) {
        return infoRes.status();
    }
    return decompressBlock(infoRes.value(), compressed, blockIndex, blockOutput, limits);
}

Result<size_t> decompressToBuffer(
    std::span<const uint8_t> compressed,
    std::span<uint8_t> output,
    const DecodeLimits& limits) {
    CYFOLD_TRACE_SCOPE("CyFold.DecompressToBuffer");
    auto infoRes = inspectFrame(compressed, limits);
    if (!infoRes.isOk()) {
        return infoRes.status();
    }
    return decompressFrameInto(infoRes.value(), compressed, output, limits, nullptr);
}

Result<size_t> decompressToBuffer(
    std::span<const uint8_t> compressed,
    std::span<uint8_t> output,
    const DecodeLimits& limits,
    IJobSystem& jobs) {
    CYFOLD_TRACE_SCOPE("CyFold.DecompressToBuffer");
    auto infoRes = inspectFrame(compressed, limits);
    if (!infoRes.isOk()) {
        return infoRes.status();
    }
    return decompressFrameInto(infoRes.value(), compressed, output, limits, &jobs);
}

Result<std::vector<uint8_t>> decompress(
    std::span<const uint8_t> compressed,
    const DecodeLimits& limits) {
    CYFOLD_TRACE_SCOPE("CyFold.Decompress");
    auto infoRes = inspectFrame(compressed, limits);
    if (!infoRes.isOk()) {
        return infoRes.status();
    }
    const FrameInfo& info = infoRes.value();
    std::vector<uint8_t> out(static_cast<size_t>(info.uncompressedSize));
    auto decRes = decompressFrameInto(info, compressed, out, limits, nullptr);
    if (!decRes.isOk()) {
        return decRes.status();
    }
    return out;
}

} // namespace cyfold
