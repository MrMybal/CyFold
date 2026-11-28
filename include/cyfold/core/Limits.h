#pragma once

#include <cstdint>

namespace cyfold {

// Security & anti-decompression-bomb limits enforced on every decode call.
struct DecodeLimits {
    uint64_t maxUncompressedBytes = 512ULL * 1024ULL * 1024ULL; // 512 MiB default ceiling
    uint32_t maxBlockCount = 1'048'576u;
    uint32_t maxBlockSize = 65536u;
    uint32_t maxExpansionRatio = 1024u; // 0 disables ratio cap
    bool verifyHeaderChecksum = true;
    bool verifyFrameChecksum = true;
    bool verifyBlockChecksums = true;
};

} // namespace cyfold
