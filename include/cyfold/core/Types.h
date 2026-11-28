#pragma once

#include <cstdint>
#include <string_view>

namespace cyfold {

enum class Profile : uint8_t {
    Fast = 0,
    Balanced = 1,
    Structured = 2,
    Texture = 3,
    // Per-block automatic choice between StoredRaw / Fast / Balanced / Structured, weighing size
    // against decode speed (see CompressOptions::autoSlowerModeMinGainPercent). Frames written with
    // Auto mix block modes; the frame header records profile id 4.
    Auto = 4
};

[[nodiscard]] constexpr std::string_view profileName(Profile profile) noexcept {
    switch (profile) {
        case Profile::Fast: return "Fast";
        case Profile::Balanced: return "Balanced";
        case Profile::Structured: return "Structured";
        case Profile::Texture: return "Texture";
        case Profile::Auto: return "Auto";
    }
    return "Unknown";
}

enum class BlockCodecMode : uint8_t {
    StoredRaw = 0,
    Fast = 1,
    Balanced = 2,
    Structured = 3,
    Texture = 4
};

[[nodiscard]] constexpr std::string_view blockCodecModeName(BlockCodecMode mode) noexcept {
    switch (mode) {
        case BlockCodecMode::StoredRaw: return "StoredRaw";
        case BlockCodecMode::Fast: return "Fast";
        case BlockCodecMode::Balanced: return "Balanced";
        case BlockCodecMode::Structured: return "Structured";
        case BlockCodecMode::Texture: return "Texture";
    }
    return "Unknown";
}

enum class StructuredFilter : uint8_t {
    None = 0,
    ByteShuffle = 1u << 0,
    DeltaZigZag = 1u << 1,
    BitPackRle = 1u << 2,
    Auto = 0x80u
};

[[nodiscard]] constexpr uint8_t operator|(StructuredFilter a, StructuredFilter b) noexcept {
    return static_cast<uint8_t>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}

enum class TextureFormat : uint8_t {
    BC1 = 0,
    BC4 = 1,
    BC5 = 2,
    BC7 = 3,
    ASTC = 4
};

[[nodiscard]] constexpr std::string_view textureFormatName(TextureFormat fmt) noexcept {
    switch (fmt) {
        case TextureFormat::BC1: return "BC1";
        case TextureFormat::BC4: return "BC4";
        case TextureFormat::BC5: return "BC5";
        case TextureFormat::BC7: return "BC7";
        case TextureFormat::ASTC: return "ASTC";
    }
    return "Unknown";
}

[[nodiscard]] constexpr uint32_t textureBlockBytes(TextureFormat fmt) noexcept {
    switch (fmt) {
        case TextureFormat::BC1: return 8u;
        case TextureFormat::BC4: return 8u;
        case TextureFormat::BC5: return 16u;
        case TextureFormat::BC7: return 16u;
        case TextureFormat::ASTC: return 16u;
    }
    return 16u;
}

enum FrameFlags : uint16_t {
    kFrameFlagNone = 0u,
    kFrameFlagHasFrameChecksum = 1u << 0,
    kFrameFlagHasBlockChecksums = 1u << 1,
    kFrameFlagDeterministic = 1u << 2
};

inline constexpr uint32_t kMinBlockSize = 16384u;
inline constexpr uint32_t kMediumBlockSize = 32768u;
inline constexpr uint32_t kDefaultBlockSize = 65536u;
inline constexpr uint32_t kMaxBlockSize = 65536u;

[[nodiscard]] constexpr bool isValidBlockSize(uint32_t blockSize) noexcept {
    return blockSize == kMinBlockSize ||
           blockSize == kMediumBlockSize ||
           blockSize == kDefaultBlockSize;
}

// Block payload layout of a .cyfold frame. The value is the container version byte (magic1 bits 24..31).
//  * Classic : the original layout (default). Each LZ block is one sequential stream; blocks <= 64 KiB.
//  * Parallel: every profile uses LZ streams whose tokens can be parsed with prefix sums, so the GPU
//              decodes each block with a whole workgroup (docs/ParallelLayout.md); blocks up to
//              256 KiB with a whole-block LZ window (24-bit offsets).
enum class FrameLayout : uint8_t {
    Classic = 1,
    Parallel = 2
};

[[nodiscard]] constexpr std::string_view frameLayoutName(FrameLayout layout) noexcept {
    switch (layout) {
        case FrameLayout::Classic: return "Classic";
        case FrameLayout::Parallel: return "Parallel";
    }
    return "Unknown";
}

// The parallel layout additionally allows 128 KiB and 256 KiB blocks.
inline constexpr uint32_t kParallelLayoutBlockSize128K = 131072u;
inline constexpr uint32_t kParallelLayoutMaxBlockSize = 262144u;

[[nodiscard]] constexpr bool isValidFrameLayout(FrameLayout layout) noexcept {
    return layout == FrameLayout::Classic || layout == FrameLayout::Parallel;
}

[[nodiscard]] constexpr uint32_t maxBlockSizeForLayout(FrameLayout layout) noexcept {
    return layout == FrameLayout::Parallel ? kParallelLayoutMaxBlockSize : kMaxBlockSize;
}

[[nodiscard]] constexpr bool isValidBlockSizeForLayout(uint32_t blockSize, FrameLayout layout) noexcept {
    if (layout == FrameLayout::Classic) {
        return isValidBlockSize(blockSize);
    }
    if (layout == FrameLayout::Parallel) {
        return isValidBlockSize(blockSize) || blockSize == kParallelLayoutBlockSize128K ||
               blockSize == kParallelLayoutMaxBlockSize;
    }
    return false;
}

class IJobSystem;

struct CompressOptions {
    Profile profile = Profile::Fast;
    uint8_t level = 5; // 1..9
    uint32_t blockSize = kDefaultBlockSize; // 16384, 32768, or 65536 (parallel layout: also 131072, 262144)
    // Payload layout to write (every profile supports both). Parallel decodes several times faster on
    // the GPU per block and allows 256 KiB blocks; Classic is the default and the most compact on CPU.
    FrameLayout frameLayout = FrameLayout::Classic;
    bool writeFrameChecksum = true;
    bool writeBlockChecksums = true;
    bool forceStoredRaw = false;

    // Structured profile options
    uint8_t structuredStride = 4; // 2, 4, 8, or 16 bytes
    uint8_t structuredFilterMask = static_cast<uint8_t>(StructuredFilter::Auto);

    // Texture profile options
    TextureFormat textureFormat = TextureFormat::BC7;
    float rdoLambda = 0.0f; // 0.0 = strictly lossless; > 0.0 = offline RDO pre-conditioning

    // Store a block raw unless compression saves at least this percentage of its size (0 = any saving).
    // Runtime asset packs typically use 3..10: a block that barely compresses costs far more to decode
    // (~1 GB/s) than to copy (> 10 GB/s).
    uint8_t minSavingsPercent = 0;

    // Profile::Auto only: a slower-to-decode mode (Balanced, or Structured with a Balanced inner codec)
    // is chosen over the best fast-to-decode candidate only if it is at least this much smaller.
    uint8_t autoSlowerModeMinGainPercent = 3;

    // Optional parallelism (0 = single-threaded; >1 uses default pool if jobSystem == nullptr)
    uint32_t maxThreads = 1;
    IJobSystem* jobSystem = nullptr;
};

} // namespace cyfold
