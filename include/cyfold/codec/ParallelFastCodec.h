#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "cyfold/core/Status.h"

namespace cyfold {

// Parallel Fast = Fast profile payload of the parallel frame layout (docs/ParallelLayout.md).
//
// Same split-stream LZ as classic Fast (token nibbles + separate offset / literal streams) with three
// changes that make every token decodable in parallel from prefix sums alone:
//   * a 15 nibble is extended by exactly one ext8 byte; ext8 == 255 adds one ext16 word
//     (no 255-continuation chains), so per-token stream cursors are prefix sums of local flags;
//   * offsets have a fixed per-block width (2 or 3 bytes, 24-bit window for blocks > 64 KiB);
//   * every token emits >= 1 byte (output positions are strictly increasing).

inline constexpr uint32_t kParallelFastMaxLiteralRun = 15u + 255u + 65535u; // 65805
inline constexpr uint32_t kParallelFastMaxMatchLen = 18u + 255u + 65535u;   // 65808

// Encodes one independent block (<= 256 KiB). For blocks > 64 KiB the encoder tries a 64 KiB window
// (2-byte offsets) and the full-block window (3-byte offsets) and keeps the smaller payload.
[[nodiscard]] Status encodeParallelFastBlock(
    std::span<const uint8_t> input,
    uint8_t level,
    std::vector<uint8_t>& outPayload);

// Decodes a parallel Fast payload; output.size() must equal the block's uncompressed size.
[[nodiscard]] Status decodeParallelFastBlock(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output);

} // namespace cyfold
