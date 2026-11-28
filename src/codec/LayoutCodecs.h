#pragma once

// Internal (not installed): the Fast / Balanced LZ codec of each FrameLayout. Structured, Texture and
// Auto pick their inner codecs through these helpers, so every profile follows the frame's layout.

#include <cstdint>
#include <span>
#include <vector>

#include "cyfold/codec/BalancedCodec.h"
#include "cyfold/codec/FastCodec.h"
#include "cyfold/codec/ParallelFastCodec.h"
#include "cyfold/core/Status.h"
#include "cyfold/core/Types.h"

namespace cyfold::detail {

[[nodiscard]] inline Status encodeFastForLayout(
    FrameLayout layout, std::span<const uint8_t> input, uint8_t level, std::vector<uint8_t>& out) {
    return layout == FrameLayout::Parallel ? encodeParallelFastBlock(input, level, out)
                                           : encodeFastBlock(input, level, out);
}

[[nodiscard]] inline Status decodeFastForLayout(
    FrameLayout layout, std::span<const uint8_t> payload, std::span<uint8_t> output) {
    return layout == FrameLayout::Parallel ? decodeParallelFastBlock(payload, output)
                                           : decodeFastBlock(payload, output);
}

[[nodiscard]] inline Status encodeBalancedForLayout(
    FrameLayout layout, std::span<const uint8_t> input, uint8_t level, std::vector<uint8_t>& out) {
    return layout == FrameLayout::Parallel ? encodeParallelBalancedBlock(input, level, out)
                                           : encodeBalancedBlock(input, level, out);
}

[[nodiscard]] inline Status decodeBalancedForLayout(
    FrameLayout layout, std::span<const uint8_t> payload, std::span<uint8_t> output) {
    return layout == FrameLayout::Parallel ? decodeParallelBalancedBlock(payload, output)
                                           : decodeBalancedBlock(payload, output);
}

} // namespace cyfold::detail
