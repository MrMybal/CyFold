#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "cyfold/core/Status.h"

namespace cyfold {

// Encodes a single independent block (<= 64 KB) using LZ77 with 3 repeat offsets + 32-way rANS.
// Levels: 1..3 Fast Hash, 4..6 Lazy Hash-Chain, 7..9 Optimal DP Parser.
[[nodiscard]] Status encodeBalancedBlock(
    std::span<const uint8_t> input,
    uint8_t level,
    std::vector<uint8_t>& outPayload);

// Decodes a Balanced block payload into output (uses runtime SIMD rANS32 + match copy).
[[nodiscard]] Status decodeBalancedBlock(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output);

} // namespace cyfold
