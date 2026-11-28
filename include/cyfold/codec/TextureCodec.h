#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "cyfold/core/Status.h"
#include "cyfold/core/Types.h"

namespace cyfold {

struct TextureQualityMetrics {
    double mse = 0.0;
    double rmse = 0.0;
    double psnrDb = 99.0; // 99.0 represents identical / lossless (MSE == 0)
    // Blocks that differ but cannot be decoded exactly by the built-in decoders (BC7 modes other than 6,
    // ASTC); excluded from mse / psnrDb. Always 0 for frames produced by CyFold's own RDO.
    uint32_t unmeasuredBlocks = 0u;
};

// Lossless stream-split / reassemble for BC1, BC4, BC5, BC7, ASTC blocks.
void textureSplitStreams(
    TextureFormat format,
    std::span<const uint8_t> src,
    std::span<uint8_t> dst) noexcept;

void textureReassembleStreams(
    TextureFormat format,
    std::span<const uint8_t> src,
    std::span<uint8_t> dst) noexcept;

// Offline deterministic Rate-Distortion Optimization pre-conditioning (rdoLambda > 0.0f).
// When rdoLambda <= 0.0f, copies input verbatim (strictly lossless).
// Coverage: BC1 (RGBA-aware, incl. 3-colour/transparent mode), BC4, BC5, BC7 mode-6 blocks only.
// BC7 blocks in other modes and ASTC textures are left untouched (no exact decoder to bound error).
void preconditionTextureRdo(
    TextureFormat format,
    std::span<const uint8_t> input,
    float rdoLambda,
    std::vector<uint8_t>& output);

// Computes perceptual RMSE / PSNR between original and RDO-conditioned BCn/ASTC blocks.
[[nodiscard]] TextureQualityMetrics evaluateTextureQuality(
    TextureFormat format,
    std::span<const uint8_t> reference,
    std::span<const uint8_t> candidate) noexcept;

// Encodes/decodes a Texture profile block (optional RDO + stream-split + inner Balanced/Fast codec).
[[nodiscard]] Status encodeTextureBlock(
    std::span<const uint8_t> input,
    const CompressOptions& options,
    std::vector<uint8_t>& outPayload,
    uint8_t& outFormatId);

// The inner Fast / Balanced payload follows `layout` (the frame's layout); options.frameLayout on encode.
[[nodiscard]] Status decodeTextureBlock(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output,
    FrameLayout layout = FrameLayout::Classic);

} // namespace cyfold
