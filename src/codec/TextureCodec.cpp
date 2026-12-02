#include "core/Trace.h"

#include "cyfold/codec/TextureCodec.h"

#include "../core/Scratch.h"
#include "LayoutCodecs.h"
#include "LzCopy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "cyfold/codec/BalancedCodec.h"
#include "cyfold/codec/FastCodec.h"
#include "cyfold/core/Cpu.h"
#include "cyfold/shared/GpuFrameDesc.h"

namespace cyfold {

namespace {

inline uint16_t readLe16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

inline uint32_t readLe32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint64_t readLe64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(readLe32(p)) | (static_cast<uint64_t>(readLe32(p + 4u)) << 32u);
}

inline void writeLe32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

// Decoded texel. Alpha matters for the RDO metric: BC1 3-colour mode has a transparent index and
// BC7 mode 6 carries RGBA endpoints, so ignoring alpha could silently make texels (in)visible.
struct Rgb8 {
    uint8_t r = 0u;
    uint8_t g = 0u;
    uint8_t b = 0u;
    uint8_t a = 255u;
};

Rgb8 unpackRgb565(uint16_t c) noexcept {
    const uint32_t r5 = (c >> 11u) & 0x1Fu;
    const uint32_t g6 = (c >> 5u) & 0x3Fu;
    const uint32_t b5 = c & 0x1Fu;
    return Rgb8{
        static_cast<uint8_t>((r5 << 3u) | (r5 >> 2u)),
        static_cast<uint8_t>((g6 << 2u) | (g6 >> 4u)),
        static_cast<uint8_t>((b5 << 3u) | (b5 >> 2u)),
        255u,
    };
}

void buildBc1Palette(uint16_t c0Raw, uint16_t c1Raw, std::array<Rgb8, 4>& pal) noexcept {
    pal[0] = unpackRgb565(c0Raw);
    pal[1] = unpackRgb565(c1Raw);
    if (c0Raw > c1Raw) {
        pal[2] = Rgb8{
            static_cast<uint8_t>((2u * pal[0].r + pal[1].r + 1u) / 3u),
            static_cast<uint8_t>((2u * pal[0].g + pal[1].g + 1u) / 3u),
            static_cast<uint8_t>((2u * pal[0].b + pal[1].b + 1u) / 3u),
            255u,
        };
        pal[3] = Rgb8{
            static_cast<uint8_t>((pal[0].r + 2u * pal[1].r + 1u) / 3u),
            static_cast<uint8_t>((pal[0].g + 2u * pal[1].g + 1u) / 3u),
            static_cast<uint8_t>((pal[0].b + 2u * pal[1].b + 1u) / 3u),
            255u,
        };
    } else {
        pal[2] = Rgb8{
            static_cast<uint8_t>((pal[0].r + pal[1].r) / 2u),
            static_cast<uint8_t>((pal[0].g + pal[1].g) / 2u),
            static_cast<uint8_t>((pal[0].b + pal[1].b) / 2u),
            255u,
        };
        pal[3] = Rgb8{0u, 0u, 0u, 0u}; // 3-colour mode: index 3 is transparent black (BC1 / DXT1a)
    }
}

void decodeBc1Block(const uint8_t* block, std::array<Rgb8, 16>& outTexels) noexcept {
    const uint16_t c0 = readLe16(block + 0u);
    const uint16_t c1 = readLe16(block + 2u);
    const uint32_t bits = readLe32(block + 4u);
    std::array<Rgb8, 4> pal{};
    buildBc1Palette(c0, c1, pal);
    for (uint32_t i = 0u; i < 16u; ++i) {
        outTexels[i] = pal[(bits >> (i * 2u)) & 3u];
    }
}

void buildBc4Palette(uint8_t a0, uint8_t a1, std::array<uint8_t, 8>& pal) noexcept {
    pal[0] = a0;
    pal[1] = a1;
    if (a0 > a1) {
        for (uint32_t i = 1u; i <= 6u; ++i) {
            pal[i + 1u] = static_cast<uint8_t>(((7u - i) * a0 + i * a1 + 3u) / 7u);
        }
    } else {
        for (uint32_t i = 1u; i <= 4u; ++i) {
            pal[i + 1u] = static_cast<uint8_t>(((5u - i) * a0 + i * a1 + 2u) / 5u);
        }
        pal[6] = 0u;
        pal[7] = 255u;
    }
}

void decodeBc4Block(const uint8_t* block, std::array<uint8_t, 16>& outTexels) noexcept {
    std::array<uint8_t, 8> pal{};
    buildBc4Palette(block[0], block[1], pal);
    uint64_t bits = 0ULL;
    for (uint32_t b = 0u; b < 6u; ++b) {
        bits |= (static_cast<uint64_t>(block[2u + b]) << (b * 8u));
    }
    for (uint32_t i = 0u; i < 16u; ++i) {
        outTexels[i] = pal[static_cast<size_t>((bits >> (i * 3u)) & 7ULL)];
    }
}

double rgbPerceptualMse(const std::array<Rgb8, 16>& a, const std::array<Rgb8, 16>& b) noexcept {
    double sum = 0.0;
    for (size_t i = 0u; i < 16u; ++i) {
        const double dr = static_cast<double>(a[i].r) - static_cast<double>(b[i].r);
        const double dg = static_cast<double>(a[i].g) - static_cast<double>(b[i].g);
        const double db = static_cast<double>(a[i].b) - static_cast<double>(b[i].b);
        const double da = static_cast<double>(a[i].a) - static_cast<double>(b[i].a);
        sum += 0.299 * dr * dr + 0.587 * dg * dg + 0.114 * db * db + da * da;
    }
    return sum / 16.0;
}

double scalarChannelMse(const std::array<uint8_t, 16>& a, const std::array<uint8_t, 16>& b) noexcept {
    double sum = 0.0;
    for (size_t i = 0u; i < 16u; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += d * d;
    }
    return sum / 16.0;
}

// Exact BC7 mode 6 decoder (single subset, 7-bit RGBA endpoints + p-bits + 4-bit indices).
// Returns false for every other BC7 mode: RDO and quality metrics only touch blocks they can decode
// exactly (comparing raw bitstream bytes is not a distortion measure).
bool decodeBc7Mode6(const uint8_t* block, std::array<Rgb8, 16>& outTexels) noexcept {
    if ((block[0] & 0x7Fu) != 0x40u) {
        return false;
    }
    const uint64_t lo = readLe64(block + 0u);
    const uint64_t hi = readLe64(block + 8u);
    auto getBits = [&](uint32_t bitPos, uint32_t count) -> uint32_t {
        if (bitPos + count <= 64u) {
            return static_cast<uint32_t>((lo >> bitPos) & ((1ULL << count) - 1ULL));
        }
        if (bitPos >= 64u) {
            return static_cast<uint32_t>((hi >> (bitPos - 64u)) & ((1ULL << count) - 1ULL));
        }
        const uint32_t loBits = 64u - bitPos;
        const uint64_t partLo = lo >> bitPos;
        const uint64_t partHi = hi & ((1ULL << (count - loBits)) - 1ULL);
        return static_cast<uint32_t>(partLo | (partHi << loBits));
    };

    const uint32_t p0 = getBits(63u, 1u);
    const uint32_t p1 = getBits(64u, 1u);
    const uint32_t R0 = (getBits(7u, 7u) << 1u) | p0;
    const uint32_t R1 = (getBits(14u, 7u) << 1u) | p1;
    const uint32_t G0 = (getBits(21u, 7u) << 1u) | p0;
    const uint32_t G1 = (getBits(28u, 7u) << 1u) | p1;
    const uint32_t B0 = (getBits(35u, 7u) << 1u) | p0;
    const uint32_t B1 = (getBits(42u, 7u) << 1u) | p1;
    const uint32_t A0 = (getBits(49u, 7u) << 1u) | p0;
    const uint32_t A1 = (getBits(56u, 7u) << 1u) | p1;

    static constexpr uint32_t kWeights4[16] = {
        0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

    uint32_t bitCursor = 65u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t idxBits = (i == 0u) ? 3u : 4u; // anchor index drops its MSB
        const uint32_t wIdx = getBits(bitCursor, idxBits);
        bitCursor += idxBits;
        const uint32_t w = kWeights4[wIdx & 15u];
        outTexels[i] = Rgb8{
            static_cast<uint8_t>(((64u - w) * R0 + w * R1 + 32u) >> 6u),
            static_cast<uint8_t>(((64u - w) * G0 + w * G1 + 32u) >> 6u),
            static_cast<uint8_t>(((64u - w) * B0 + w * B1 + 32u) >> 6u),
            static_cast<uint8_t>(((64u - w) * A0 + w * A1 + 32u) >> 6u),
        };
    }
    return true;
}

uint32_t quantizeBc1Indices(
    const std::array<Rgb8, 16>& target,
    uint16_t c0,
    uint16_t c1,
    double& outMse) noexcept {
    std::array<Rgb8, 4> pal{};
    buildBc1Palette(c0, c1, pal);
    uint32_t bits = 0u;
    double sumErr = 0.0;
    for (uint32_t i = 0u; i < 16u; ++i) {
        uint32_t bestIdx = 0u;
        double bestErr = (std::numeric_limits<double>::max)();
        for (uint32_t p = 0u; p < 4u; ++p) {
            const double dr = static_cast<double>(target[i].r) - static_cast<double>(pal[p].r);
            const double dg = static_cast<double>(target[i].g) - static_cast<double>(pal[p].g);
            const double db = static_cast<double>(target[i].b) - static_cast<double>(pal[p].b);
            const double da = static_cast<double>(target[i].a) - static_cast<double>(pal[p].a);
            const double err = 0.299 * dr * dr + 0.587 * dg * dg + 0.114 * db * db + da * da;
            if (err < bestErr) {
                bestErr = err;
                bestIdx = p;
            }
        }
        bits |= (bestIdx << (i * 2u));
        sumErr += bestErr;
    }
    outMse = sumErr / 16.0;
    return bits;
}

void quantizeBc4Indices(
    const std::array<uint8_t, 16>& target,
    uint8_t a0,
    uint8_t a1,
    uint8_t outIdxBytes[6],
    double& outMse) noexcept {
    std::array<uint8_t, 8> pal{};
    buildBc4Palette(a0, a1, pal);
    uint64_t bits = 0ULL;
    double sumErr = 0.0;
    for (uint32_t i = 0u; i < 16u; ++i) {
        uint32_t bestIdx = 0u;
        double bestErr = (std::numeric_limits<double>::max)();
        for (uint32_t p = 0u; p < 8u; ++p) {
            const double d = static_cast<double>(target[i]) - static_cast<double>(pal[p]);
            const double err = d * d;
            if (err < bestErr) {
                bestErr = err;
                bestIdx = p;
            }
        }
        bits |= (static_cast<uint64_t>(bestIdx) << (i * 3u));
        sumErr += bestErr;
    }
    for (uint32_t b = 0u; b < 6u; ++b) {
        outIdxBytes[b] = static_cast<uint8_t>((bits >> (b * 8u)) & 0xFFULL);
    }
    outMse = sumErr / 16.0;
}

} // namespace

void textureSplitStreams(
    TextureFormat format,
    std::span<const uint8_t> src,
    std::span<uint8_t> dst) noexcept {
    CYFOLD_TRACE_SCOPE("CyFold.Texture.Split");
    const size_t n = src.size();
    if (n == 0u || dst.size() < n) {
        return;
    }
    const uint32_t blockBytes = textureBlockBytes(format);
    const size_t k = n / blockBytes;
    const size_t aligned = k * blockBytes;

    const uint8_t* s = src.data();
    uint8_t* d = dst.data();

    switch (format) {
        case TextureFormat::BC1: {
            uint8_t* s0 = d;          // 4B endpoints
            uint8_t* s1 = d + k * 4u; // 4B indices
            for (size_t i = 0u; i < k; ++i) {
                const uint8_t* blk = s + i * 8u;
                std::memcpy(s0 + i * 4u, blk + 0u, 4u);
                std::memcpy(s1 + i * 4u, blk + 4u, 4u);
            }
            break;
        }
        case TextureFormat::BC4: {
            uint8_t* s0 = d;          // 2B endpoints
            uint8_t* s1 = d + k * 2u; // 6B indices
            for (size_t i = 0u; i < k; ++i) {
                const uint8_t* blk = s + i * 8u;
                std::memcpy(s0 + i * 2u, blk + 0u, 2u);
                std::memcpy(s1 + i * 6u, blk + 2u, 6u);
            }
            break;
        }
        case TextureFormat::BC5: {
            uint8_t* s0 = d;           // 4B (r0, r1, g0, g1)
            uint8_t* s1 = d + k * 4u;  // 6B R indices
            uint8_t* s2 = d + k * 10u; // 6B G indices
            for (size_t i = 0u; i < k; ++i) {
                const uint8_t* blk = s + i * 16u;
                s0[i * 4u + 0u] = blk[0];
                s0[i * 4u + 1u] = blk[1];
                s0[i * 4u + 2u] = blk[8];
                s0[i * 4u + 3u] = blk[9];
                std::memcpy(s1 + i * 6u, blk + 2u, 6u);
                std::memcpy(s2 + i * 6u, blk + 10u, 6u);
            }
            break;
        }
        case TextureFormat::BC7: {
            uint8_t* s0 = d;           // 2B mode + partition
            uint8_t* s1 = d + k * 2u;  // 4B endpoints low
            uint8_t* s2 = d + k * 6u;  // 4B endpoints high
            uint8_t* s3 = d + k * 10u; // 6B indices
            for (size_t i = 0u; i < k; ++i) {
                const uint8_t* blk = s + i * 16u;
                std::memcpy(s0 + i * 2u, blk + 0u, 2u);
                std::memcpy(s1 + i * 4u, blk + 2u, 4u);
                std::memcpy(s2 + i * 4u, blk + 6u, 4u);
                std::memcpy(s3 + i * 6u, blk + 10u, 6u);
            }
            break;
        }
        case TextureFormat::ASTC: {
            uint8_t* s0 = d;           // 4B block mode + CEM header
            uint8_t* s1 = d + k * 4u;  // 6B endpoints
            uint8_t* s2 = d + k * 10u; // 6B weight grid
            for (size_t i = 0u; i < k; ++i) {
                const uint8_t* blk = s + i * 16u;
                std::memcpy(s0 + i * 4u, blk + 0u, 4u);
                std::memcpy(s1 + i * 6u, blk + 4u, 6u);
                std::memcpy(s2 + i * 6u, blk + 10u, 6u);
            }
            break;
        }
    }

    if (aligned < n) {
        std::memcpy(d + aligned, s + aligned, n - aligned);
    }
}

void textureReassembleStreams(
    TextureFormat format,
    std::span<const uint8_t> src,
    std::span<uint8_t> dst) noexcept {
    CYFOLD_TRACE_SCOPE("CyFold.Texture.Reassemble");
    const size_t n = src.size();
    if (n == 0u || dst.size() < n) {
        return;
    }
    const uint32_t blockBytes = textureBlockBytes(format);
    const size_t k = n / blockBytes;
    const size_t aligned = k * blockBytes;

    const uint8_t* s = src.data();
    uint8_t* d = dst.data();

    switch (format) {
        case TextureFormat::BC1: {
            const uint8_t* s0 = s;
            const uint8_t* s1 = s + k * 4u;
            for (size_t i = 0u; i < k; ++i) {
                uint8_t* blk = d + i * 8u;
                std::memcpy(blk + 0u, s0 + i * 4u, 4u);
                std::memcpy(blk + 4u, s1 + i * 4u, 4u);
            }
            break;
        }
        case TextureFormat::BC4: {
            const uint8_t* s0 = s;
            const uint8_t* s1 = s + k * 2u;
            for (size_t i = 0u; i < k; ++i) {
                uint8_t* blk = d + i * 8u;
                std::memcpy(blk + 0u, s0 + i * 2u, 2u);
                std::memcpy(blk + 2u, s1 + i * 6u, 6u);
            }
            break;
        }
        case TextureFormat::BC5: {
            const uint8_t* s0 = s;
            const uint8_t* s1 = s + k * 4u;
            const uint8_t* s2 = s + k * 10u;
            for (size_t i = 0u; i < k; ++i) {
                uint8_t* blk = d + i * 16u;
                blk[0] = s0[i * 4u + 0u];
                blk[1] = s0[i * 4u + 1u];
                std::memcpy(blk + 2u, s1 + i * 6u, 6u);
                blk[8] = s0[i * 4u + 2u];
                blk[9] = s0[i * 4u + 3u];
                std::memcpy(blk + 10u, s2 + i * 6u, 6u);
            }
            break;
        }
        case TextureFormat::BC7: {
            const uint8_t* s0 = s;
            const uint8_t* s1 = s + k * 2u;
            const uint8_t* s2 = s + k * 6u;
            const uint8_t* s3 = s + k * 10u;
            for (size_t i = 0u; i < k; ++i) {
                uint8_t* blk = d + i * 16u;
                std::memcpy(blk + 0u, s0 + i * 2u, 2u);
                std::memcpy(blk + 2u, s1 + i * 4u, 4u);
                std::memcpy(blk + 6u, s2 + i * 4u, 4u);
                std::memcpy(blk + 10u, s3 + i * 6u, 6u);
            }
            break;
        }
        case TextureFormat::ASTC: {
            const uint8_t* s0 = s;
            const uint8_t* s1 = s + k * 4u;
            const uint8_t* s2 = s + k * 10u;
            for (size_t i = 0u; i < k; ++i) {
                uint8_t* blk = d + i * 16u;
                std::memcpy(blk + 0u, s0 + i * 4u, 4u);
                std::memcpy(blk + 4u, s1 + i * 6u, 6u);
                std::memcpy(blk + 10u, s2 + i * 6u, 6u);
            }
            break;
        }
    }

    if (aligned < n) {
        std::memcpy(d + aligned, s + aligned, n - aligned);
    }
}

void preconditionTextureRdo(
    TextureFormat format,
    std::span<const uint8_t> input,
    float rdoLambda,
    std::vector<uint8_t>& output) {
    CYFOLD_TRACE_SCOPE("CyFold.Texture.RDO");
    output.assign(input.begin(), input.end());
    if (rdoLambda <= 0.0f) {
        return;
    }

    const uint32_t blockBytes = textureBlockBytes(format);
    const size_t k = input.size() / blockBytes;
    if (k <= 1u) {
        return;
    }

    // Controlled perceptual MSE ceiling proportional to rdoLambda.
    // E.g. lambda=1.0 -> maxMse=25.0 (~34 dB worst-case block, typically > 40 dB overall).
    const double maxMse = static_cast<double>(rdoLambda) * 25.0;
    constexpr size_t kWindow = 32u;

    if (format == TextureFormat::BC1) {
        std::vector<std::array<Rgb8, 16>> decodedCache(k);
        for (size_t i = 0u; i < k; ++i) {
            decodeBc1Block(input.data() + i * 8u, decodedCache[i]);
        }

        for (size_t i = 1u; i < k; ++i) {
            const auto& origTex = decodedCache[i];
            const size_t winStart = (i > kWindow) ? (i - kWindow) : 0u;

            uint8_t bestBlock[8];
            std::memcpy(bestBlock, output.data() + i * 8u, 8u);
            double bestCost = maxMse + 1.0;

            for (size_t j = winStart; j < i; ++j) {
                const uint8_t* candBlk = output.data() + j * 8u;

                // Option 1: full block reuse (highest rate savings)
                std::array<Rgb8, 16> candTex{};
                decodeBc1Block(candBlk, candTex);
                const double fullMse = rgbPerceptualMse(origTex, candTex);
                if (fullMse <= maxMse) {
                    const double score = fullMse; // strong preference for full block reuse
                    if (score < bestCost) {
                        bestCost = score;
                        std::memcpy(bestBlock, candBlk, 8u);
                    }
                    continue;
                }

                // Option 2: endpoint reuse with re-quantized optimal 2-bit indices
                // (only useful when endpoints actually differ from the original block)
                if (std::memcmp(candBlk, input.data() + i * 8u, 4u) == 0) {
                    continue;
                }
                const uint16_t c0 = readLe16(candBlk + 0u);
                const uint16_t c1 = readLe16(candBlk + 2u);
                double epMse = 0.0;
                const uint32_t newIdx = quantizeBc1Indices(origTex, c0, c1, epMse);
                if (epMse <= maxMse * 0.7) {
                    const double score = epMse + maxMse * 0.25;
                    if (score < bestCost) {
                        bestCost = score;
                        std::memcpy(bestBlock + 0u, candBlk + 0u, 4u);
                        writeLe32(bestBlock + 4u, newIdx);
                    }
                }
            }

            std::memcpy(output.data() + i * 8u, bestBlock, 8u);
        }
    } else if (format == TextureFormat::BC4) {
        std::vector<std::array<uint8_t, 16>> decodedCache(k);
        for (size_t i = 0u; i < k; ++i) {
            decodeBc4Block(input.data() + i * 8u, decodedCache[i]);
        }

        for (size_t i = 1u; i < k; ++i) {
            const auto& origTex = decodedCache[i];
            const size_t winStart = (i > kWindow) ? (i - kWindow) : 0u;
            uint8_t bestBlock[8];
            std::memcpy(bestBlock, output.data() + i * 8u, 8u);
            double bestCost = maxMse + 1.0;

            for (size_t j = winStart; j < i; ++j) {
                const uint8_t* candBlk = output.data() + j * 8u;
                std::array<uint8_t, 16> candTex{};
                decodeBc4Block(candBlk, candTex);
                const double fullMse = scalarChannelMse(origTex, candTex);
                if (fullMse <= maxMse && fullMse < bestCost) {
                    bestCost = fullMse;
                    std::memcpy(bestBlock, candBlk, 8u);
                    continue;
                }

                if (candBlk[0] == input[i * 8u + 0u] && candBlk[1] == input[i * 8u + 1u]) {
                    continue;
                }
                uint8_t newIdx[6];
                double epMse = 0.0;
                quantizeBc4Indices(origTex, candBlk[0], candBlk[1], newIdx, epMse);
                if (epMse <= maxMse * 0.7) {
                    const double score = epMse + maxMse * 0.25;
                    if (score < bestCost) {
                        bestCost = score;
                        bestBlock[0] = candBlk[0];
                        bestBlock[1] = candBlk[1];
                        std::memcpy(bestBlock + 2u, newIdx, 6u);
                    }
                }
            }
            std::memcpy(output.data() + i * 8u, bestBlock, 8u);
        }
    } else if (format == TextureFormat::BC5) {
        // Optimize R and G BC4 channels independently!
        std::vector<std::array<uint8_t, 16>> origR(k), origG(k);
        for (size_t i = 0u; i < k; ++i) {
            decodeBc4Block(input.data() + i * 16u + 0u, origR[i]);
            decodeBc4Block(input.data() + i * 16u + 8u, origG[i]);
        }

        for (size_t i = 1u; i < k; ++i) {
            const size_t winStart = (i > kWindow) ? (i - kWindow) : 0u;
            for (size_t ch = 0u; ch < 2u; ++ch) {
                const size_t chOff = ch * 8u;
                const auto& origTex = (ch == 0u) ? origR[i] : origG[i];
                uint8_t bestSub[8];
                std::memcpy(bestSub, output.data() + i * 16u + chOff, 8u);
                double bestCost = maxMse + 1.0;

                for (size_t j = winStart; j < i; ++j) {
                    const uint8_t* candSub = output.data() + j * 16u + chOff;
                    std::array<uint8_t, 16> candTex{};
                    decodeBc4Block(candSub, candTex);
                    const double fullMse = scalarChannelMse(origTex, candTex);
                    if (fullMse <= maxMse && fullMse < bestCost) {
                        bestCost = fullMse;
                        std::memcpy(bestSub, candSub, 8u);
                        continue;
                    }
                    const uint8_t* origSub = input.data() + i * 16u + chOff;
                    if (candSub[0] == origSub[0] && candSub[1] == origSub[1]) {
                        continue;
                    }
                    uint8_t newIdx[6];
                    double epMse = 0.0;
                    quantizeBc4Indices(origTex, candSub[0], candSub[1], newIdx, epMse);
                    if (epMse <= maxMse * 0.7) {
                        const double score = epMse + maxMse * 0.25;
                        if (score < bestCost) {
                            bestCost = score;
                            bestSub[0] = candSub[0];
                            bestSub[1] = candSub[1];
                            std::memcpy(bestSub + 2u, newIdx, 6u);
                        }
                    }
                }
                std::memcpy(output.data() + i * 16u + chOff, bestSub, 8u);
            }
        }
    } else if (format == TextureFormat::BC7) {
        // BC7: full-block reuse restricted to mode-6 blocks (exactly decodable). Blocks in other modes
        // are never modified and never used as candidates. ASTC has no exact decoder here: no RDO.
        std::vector<std::array<Rgb8, 16>> decodedCache(k);
        std::vector<uint8_t> decodable(k, 0u);
        for (size_t i = 0u; i < k; ++i) {
            decodable[i] = decodeBc7Mode6(input.data() + i * 16u, decodedCache[i]) ? 1u : 0u;
        }
        for (size_t i = 1u; i < k; ++i) {
            if (decodable[i] == 0u) {
                continue;
            }
            const auto& origTex = decodedCache[i];
            const size_t winStart = (i > kWindow) ? (i - kWindow) : 0u;
            uint8_t bestBlock[16];
            std::memcpy(bestBlock, output.data() + i * 16u, 16u);
            double bestCost = maxMse + 1.0;

            for (size_t j = winStart; j < i; ++j) {
                const uint8_t* candBlk = output.data() + j * 16u;
                std::array<Rgb8, 16> candTex{};
                if (!decodeBc7Mode6(candBlk, candTex)) {
                    continue;
                }
                const double fullMse = rgbPerceptualMse(origTex, candTex);
                if (fullMse <= maxMse && fullMse < bestCost) {
                    bestCost = fullMse;
                    std::memcpy(bestBlock, candBlk, 16u);
                }
            }
            std::memcpy(output.data() + i * 16u, bestBlock, 16u);
        }
    }
    // ASTC: lossless passthrough (output already holds the input).
}

TextureQualityMetrics evaluateTextureQuality(
    TextureFormat format,
    std::span<const uint8_t> reference,
    std::span<const uint8_t> candidate) noexcept {
    TextureQualityMetrics m{};
    if (reference.size() != candidate.size() || reference.empty()) {
        return m;
    }
    const uint32_t blockBytes = textureBlockBytes(format);
    const size_t k = reference.size() / blockBytes;
    if (k == 0u) {
        return m;
    }

    double totalMse = 0.0;
    for (size_t i = 0u; i < k; ++i) {
        const uint8_t* a = reference.data() + i * blockBytes;
        const uint8_t* b = candidate.data() + i * blockBytes;
        if (std::memcmp(a, b, blockBytes) == 0) {
            continue;
        }
        if (format == TextureFormat::BC1) {
            std::array<Rgb8, 16> ta{}, tb{};
            decodeBc1Block(a, ta);
            decodeBc1Block(b, tb);
            totalMse += rgbPerceptualMse(ta, tb);
        } else if (format == TextureFormat::BC4) {
            std::array<uint8_t, 16> ta{}, tb{};
            decodeBc4Block(a, ta);
            decodeBc4Block(b, tb);
            totalMse += scalarChannelMse(ta, tb);
        } else if (format == TextureFormat::BC5) {
            std::array<uint8_t, 16> ra{}, rb{}, ga{}, gb{};
            decodeBc4Block(a + 0u, ra);
            decodeBc4Block(b + 0u, rb);
            decodeBc4Block(a + 8u, ga);
            decodeBc4Block(b + 8u, gb);
            totalMse += 0.5 * (scalarChannelMse(ra, rb) + scalarChannelMse(ga, gb));
        } else {
            std::array<Rgb8, 16> ta{}, tb{};
            if (format == TextureFormat::BC7 && decodeBc7Mode6(a, ta) && decodeBc7Mode6(b, tb)) {
                totalMse += rgbPerceptualMse(ta, tb);
            } else {
                // Differing blocks this decoder cannot reconstruct exactly (non-mode-6 BC7, ASTC):
                // reported instead of being scored with a meaningless byte-level proxy.
                ++m.unmeasuredBlocks;
                continue;
            }
        }
    }

    const size_t measured = k - m.unmeasuredBlocks;
    if (measured == 0u) {
        return m;
    }
    m.mse = totalMse / static_cast<double>(measured);
    m.rmse = std::sqrt(m.mse);
    if (m.mse <= 1e-12) {
        m.psnrDb = 99.0;
    } else {
        m.psnrDb = 10.0 * std::log10((255.0 * 255.0) / m.mse);
    }
    return m;
}

Status encodeTextureBlock(
    std::span<const uint8_t> input,
    const CompressOptions& options,
    std::vector<uint8_t>& outPayload,
    uint8_t& outFormatId) {
    CYFOLD_TRACE_SCOPE("CyFold.Texture.Encode");
    if (input.size() > maxBlockSizeForLayout(options.frameLayout)) {
        return Status::error(ErrorCode::InvalidArgument, "Texture block exceeds the layout's block size");
    }

    const TextureFormat fmt = options.textureFormat;
    outFormatId = static_cast<uint8_t>(fmt);
    const uint32_t blockBytes = textureBlockBytes(fmt);
    const uint32_t texBlockCount = static_cast<uint32_t>(input.size() / blockBytes);

    std::vector<uint8_t> conditioned;
    std::span<const uint8_t> sourceSpan = input;
    uint32_t flags = 0u;
    if (options.rdoLambda > 0.0f) {
        preconditionTextureRdo(fmt, input, options.rdoLambda, conditioned);
        sourceSpan = conditioned;
        flags = 1u;
    }

    std::vector<uint8_t> splitBuf(sourceSpan.size());
    textureSplitStreams(fmt, sourceSpan, splitBuf);

    std::vector<uint8_t> innerPayload;
    uint32_t innerMode = (options.level <= 2u) ? gpu::kBlockModeFast : gpu::kBlockModeBalanced;

    if (innerMode == gpu::kBlockModeFast) {
        Status st = detail::encodeFastForLayout(options.frameLayout, splitBuf, options.level, innerPayload);
        if (!st.isOk()) return st;
    } else {
        Status st = detail::encodeBalancedForLayout(options.frameLayout, splitBuf, options.level, innerPayload);
        if (!st.isOk()) return st;
    }

    if (innerPayload.size() >= splitBuf.size()) {
        innerPayload = std::move(splitBuf);
        innerMode = gpu::kBlockModeStoredRaw;
    }

    outPayload.resize(sizeof(gpu::TextureBlockHeader) + innerPayload.size());
    uint8_t* dst = outPayload.data();
    writeLe32(dst + 0u, static_cast<uint32_t>(fmt));
    writeLe32(dst + 4u, texBlockCount);
    writeLe32(dst + 8u, innerMode);
    writeLe32(dst + 12u, flags);
    if (!innerPayload.empty()) {
        std::memcpy(dst + sizeof(gpu::TextureBlockHeader), innerPayload.data(), innerPayload.size());
    }

    return Status::ok();
}

Status decodeTextureBlock(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output,
    FrameLayout layout) {
    CYFOLD_TRACE_SCOPE("CyFold.Texture.Decode");
    if (!isValidFrameLayout(layout)) {
        return Status::error(ErrorCode::UnsupportedVersion, "Unsupported .cyfold frame layout");
    }
    if (payload.size() < sizeof(gpu::TextureBlockHeader)) {
        return Status::error(ErrorCode::TruncatedInput, "Texture block shorter than header");
    }

    const uint8_t* const base = payload.data();
    const uint32_t fmtRaw = readLe32(base + 0u);
    const uint32_t texBlockCount = readLe32(base + 4u);
    const uint32_t innerMode = readLe32(base + 8u);
    (void)readLe32(base + 12u); // flags

    if (fmtRaw > gpu::kTexFmtASTC) {
        return Status::error(ErrorCode::CorruptedHeader, "Texture block invalid TextureFormat");
    }
    const auto fmt = static_cast<TextureFormat>(fmtRaw);
    const uint32_t blockBytes = textureBlockBytes(fmt);
    if (static_cast<uint64_t>(texBlockCount) * blockBytes > output.size()) {
        return Status::error(ErrorCode::CorruptedHeader, "Texture texBlockCount exceeds output size");
    }

    const std::span<const uint8_t> innerPayload = payload.subspan(sizeof(gpu::TextureBlockHeader));

    if (innerMode == gpu::kBlockModeStoredRaw) {
        if (innerPayload.size() != output.size()) {
            return Status::error(ErrorCode::CorruptedStream, "Texture inner StoredRaw size mismatch");
        }
        // Reassemble straight from the payload: no intermediate copy.
        textureReassembleStreams(fmt, innerPayload, output);
        return Status::ok();
    }

    uint8_t* const scratch =
        detail::threadScratch(detail::ScratchSlot::Texture, output.size() + detail::lz::kWildSlack);
    if (scratch == nullptr) {
        return Status::error(ErrorCode::InternalError, "Texture decode scratch allocation failed");
    }
    const std::span<uint8_t> splitBuf(scratch, output.size());
    if (innerMode == gpu::kBlockModeFast) {
        Status st = detail::decodeFastForLayout(layout, innerPayload, splitBuf);
        if (!st.isOk()) return st;
    } else if (innerMode == gpu::kBlockModeBalanced) {
        Status st = detail::decodeBalancedForLayout(layout, innerPayload, splitBuf);
        if (!st.isOk()) return st;
    } else {
        return Status::error(ErrorCode::UnsupportedProfile, "Texture invalid innerMode");
    }

    textureReassembleStreams(fmt, splitBuf, output);
    return Status::ok();
}

} // namespace cyfold
