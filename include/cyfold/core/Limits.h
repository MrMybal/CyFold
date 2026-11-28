#pragma once

#include <cstdint>

namespace cyfold {

// Security & anti-decompression-bomb limits enforced on every decode call.
struct DecodeLimits {
    uint64_t maxUncompressedBytes = 512ULL * 1024ULL * 1024ULL; // 512 MiB default ceiling
    uint32_t maxBlockCount = 1'048'576u;
    uint32_t maxBlockSize = 262144u; // v1 frames are capped at 65536 by the format itself
    uint32_t maxExpansionRatio = 1024u; // 0 disables ratio cap
    bool verifyHeaderChecksum = true;
    bool verifyFrameChecksum = true;
    bool verifyBlockChecksums = true;

    // Preset for runtime streaming of trusted, already-verified packages (e.g. game asset packs):
    // keeps per-block checksums (parallel, catches storage corruption) but skips the whole-frame
    // XXH64, which is a serial pass over all decoded bytes.
    [[nodiscard]] static constexpr DecodeLimits streaming() noexcept {
        DecodeLimits l{};
        l.verifyFrameChecksum = false;
        return l;
    }
};

} // namespace cyfold
