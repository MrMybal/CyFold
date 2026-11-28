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

[[nodiscard]] Status decodeTextureBlock(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output);

} // namespace cyfold
