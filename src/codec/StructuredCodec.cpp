#include "core/Trace.h"

#include "cyfold/codec/StructuredCodec.h"

#include "../core/FixedMath.h"
#include "../core/Scratch.h"
#include "LayoutCodecs.h"
#include "LzCopy.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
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

inline void writeLe16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void writeLe32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void writeLe64(uint8_t* p, uint64_t v) noexcept {
    writeLe32(p, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    writeLe32(p + 4u, static_cast<uint32_t>((v >> 32u) & 0xFFFFFFFFULL));
}

inline uint16_t zigZagEncode16(uint16_t d) noexcept {
    return static_cast<uint16_t>((d << 1u) ^ static_cast<uint16_t>(0u - (d >> 15u)));
}

inline uint16_t zigZagDecode16(uint16_t z) noexcept {
    return static_cast<uint16_t>((z >> 1u) ^ static_cast<uint16_t>(0u - (z & 1u)));
}

inline uint32_t zigZagEncode32(uint32_t d) noexcept {
    return (d << 1u) ^ (0u - (d >> 31u));
}

inline uint32_t zigZagDecode32(uint32_t z) noexcept {
    return (z >> 1u) ^ (0u - (z & 1u));
}

inline uint64_t zigZagEncode64(uint64_t d) noexcept {
    return (d << 1u) ^ (0ULL - (d >> 63u));
}

inline uint64_t zigZagDecode64(uint64_t z) noexcept {
    return (z >> 1u) ^ (0ULL - (z & 1ULL));
}

inline uint32_t bitWidth32(uint32_t v) noexcept {
    return v == 0u ? 0u : static_cast<uint32_t>(32 - std::countl_zero(v));
}

Status encodeWithInner(
    std::span<const uint8_t> filtered,
    uint8_t filterMask,
    uint32_t stride,
    uint8_t level,
    uint32_t preferredInnerMode,
    FrameLayout layout,
    std::vector<uint8_t>& outPayload) {
    std::vector<uint8_t> innerPayload;
    uint32_t chosenMode = preferredInnerMode;

    if (preferredInnerMode == gpu::kBlockModeFast) {
        Status st = detail::encodeFastForLayout(layout, filtered, level, innerPayload);
        if (!st.isOk()) return st;
    } else if (preferredInnerMode == gpu::kBlockModeBalanced) {
        Status st = detail::encodeBalancedForLayout(layout, filtered, level, innerPayload);
        if (!st.isOk()) return st;
    } else {
        innerPayload.assign(filtered.begin(), filtered.end());
        chosenMode = gpu::kBlockModeStoredRaw;
    }

    if (chosenMode != gpu::kBlockModeStoredRaw && innerPayload.size() >= filtered.size()) {
        innerPayload.assign(filtered.begin(), filtered.end());
        chosenMode = gpu::kBlockModeStoredRaw;
    }

    outPayload.resize(sizeof(gpu::StructuredBlockHeader) + innerPayload.size());
    uint8_t* dst = outPayload.data();
    writeLe32(dst + 0u, static_cast<uint32_t>(filterMask));
    writeLe32(dst + 4u, stride);
    writeLe32(dst + 8u, chosenMode);
    writeLe32(dst + 12u, static_cast<uint32_t>(filtered.size()));
    if (!innerPayload.empty()) {
        std::memcpy(dst + sizeof(gpu::StructuredBlockHeader), innerPayload.data(), innerPayload.size());
    }
    return Status::ok();
}

// Applies the forward filters and returns the mask that was actually applied. BitPackRle is dropped
// when it would expand the data: the filtered stream then never exceeds the block size (inner
// encoders accept at most kMaxBlockSize bytes) and GPU decoders can always reconstruct in place.
uint8_t applyForwardFilters(
    std::span<const uint8_t> input,
    uint8_t filterMask,
    uint32_t stride,
    std::vector<uint8_t>& outFiltered) {
    std::vector<uint8_t> cur(input.begin(), input.end());
    std::vector<uint8_t> tmp(input.size());
    uint8_t applied = 0u;

    if ((filterMask & gpu::kStructuredFilterDeltaZigZag) != 0u) {
        deltaZigZagEncode(cur, tmp, stride);
        cur.swap(tmp);
        applied = static_cast<uint8_t>(applied | gpu::kStructuredFilterDeltaZigZag);
    }
    if ((filterMask & gpu::kStructuredFilterBitPackRle) != 0u && (stride == 2u || stride == 4u)) {
        std::vector<uint8_t> packed;
        bitPackRleEncode(cur, stride, packed);
        if (packed.size() <= cur.size()) {
            cur.swap(packed);
            applied = static_cast<uint8_t>(applied | gpu::kStructuredFilterBitPackRle);
        }
    }
    if ((filterMask & gpu::kStructuredFilterByteShuffle) != 0u) {
        tmp.resize(cur.size());
        byteShuffle(cur, tmp, stride);
        cur.swap(tmp);
        applied = static_cast<uint8_t>(applied | gpu::kStructuredFilterByteShuffle);
    }
    outFiltered = std::move(cur);
    return applied;
}

// Fast O(N) compressibility score (estimated compressed byte cost using 1st-order entropy + adjacent run bonus).
// Allows Structured Auto to rank all pre-filter candidates in microseconds before invoking the inner codec.
double estimateCompressedBytesFast(std::span<const uint8_t> data) noexcept {
    const size_t n = data.size();
    if (n <= 16u) {
        return static_cast<double>(n);
    }

    // Sample up to 16 KB across the block for O(1) bounded cost.
    const size_t step = (n > 16384u) ? (n / 16384u) : 1u;
    std::array<uint32_t, 256> hist{};
    uint32_t samples = 0u;
    uint32_t runs = 0u;
    uint8_t prev = data[0];

    for (size_t i = 0u; i < n; i += step) {
        const uint8_t b = data[i];
        ++hist[b];
        if (i > 0u && b == prev) {
            ++runs;
        }
        prev = b;
        ++samples;
    }

    // Integer-only estimate (deterministic across compilers / libm / FMA contraction):
    // entropyBitsQ8 = sum c * (log2(samples) - log2(c)) / samples.
    const uint32_t logSamples = detail::log2Q8(samples);
    uint64_t weighted = 0u;
    for (uint32_t c : hist) {
        if (c > 0u) {
            weighted += static_cast<uint64_t>(c) * (logSamples - detail::log2Q8(c));
        }
    }
    const uint64_t entropyBitsQ8 = weighted / samples;
    // Adjacent-repeat runs compress much better under LZ77 than pure 0th-order entropy predicts:
    // effectiveBits = entropyBits * (1 - 0.55 * runs/samples)  (0.55 ~= 141/256).
    const uint64_t runDiscountQ8 = (static_cast<uint64_t>(runs) * 141u) / samples;
    const uint64_t effectiveBitsQ16 = entropyBitsQ8 * (256u - std::min<uint64_t>(runDiscountQ8, 256u));
    return static_cast<double>((static_cast<uint64_t>(n) * effectiveBitsQ16) >> 19u); // / (8 * 65536)
}

} // namespace

void byteShuffle(std::span<const uint8_t> src, std::span<uint8_t> dst, uint32_t stride) noexcept {
    CYFOLD_TRACE_SCOPE("CyFold.ByteShuffle");
    if (src.empty() || dst.size() < src.size() || !isValidStructuredStride(stride)) {
        return;
    }
    switch (activeSimdBackend()) {
#if defined(CYFOLD_HAS_AVX512_TU)
        case SimdBackend::Avx512:
            byteShuffleAvx512(src.data(), dst.data(), src.size(), stride);
            return;
#endif
#if defined(CYFOLD_HAS_AVX2_TU)
        case SimdBackend::Avx2:
            byteShuffleAvx2(src.data(), dst.data(), src.size(), stride);
            return;
#endif
#if defined(CYFOLD_HAS_NEON_TU)
        case SimdBackend::Neon:
            byteShuffleNeon(src.data(), dst.data(), src.size(), stride);
            return;
#endif
        default:
            byteShuffleScalar(src.data(), dst.data(), src.size(), stride);
            return;
    }
}

void byteUnshuffle(std::span<const uint8_t> src, std::span<uint8_t> dst, uint32_t stride) noexcept {
    CYFOLD_TRACE_SCOPE("CyFold.ByteUnshuffle");
    if (src.empty() || dst.size() < src.size() || !isValidStructuredStride(stride)) {
        return;
    }
    switch (activeSimdBackend()) {
#if defined(CYFOLD_HAS_AVX512_TU)
        case SimdBackend::Avx512:
            byteUnshuffleAvx512(src.data(), dst.data(), src.size(), stride);
            return;
#endif
#if defined(CYFOLD_HAS_AVX2_TU)
        case SimdBackend::Avx2:
            byteUnshuffleAvx2(src.data(), dst.data(), src.size(), stride);
            return;
#endif
#if defined(CYFOLD_HAS_NEON_TU)
        case SimdBackend::Neon:
            byteUnshuffleNeon(src.data(), dst.data(), src.size(), stride);
            return;
#endif
        default:
            byteUnshuffleScalar(src.data(), dst.data(), src.size(), stride);
            return;
    }
}

void deltaZigZagEncode(std::span<const uint8_t> src, std::span<uint8_t> dst, uint32_t stride) noexcept {
    CYFOLD_TRACE_SCOPE("CyFold.DeltaZigZag.Encode");
    const size_t n = src.size();
    if (n == 0u || dst.size() < n) {
        return;
    }
    const size_t count = n / stride;
    const size_t alignedBytes = count * stride;

    if (stride == 2u) {
        uint16_t prev = 0u;
        for (size_t i = 0u; i < count; ++i) {
            const uint16_t cur = readLe16(src.data() + i * 2u);
            const uint16_t diff = static_cast<uint16_t>(cur - prev);
            writeLe16(dst.data() + i * 2u, zigZagEncode16(diff));
            prev = cur;
        }
    } else if (stride == 4u) {
        uint32_t prev = 0u;
        for (size_t i = 0u; i < count; ++i) {
            const uint32_t cur = readLe32(src.data() + i * 4u);
            const uint32_t diff = cur - prev;
            writeLe32(dst.data() + i * 4u, zigZagEncode32(diff));
            prev = cur;
        }
    } else if (stride == 8u) {
        uint64_t prev = 0ULL;
        for (size_t i = 0u; i < count; ++i) {
            const uint64_t cur = readLe64(src.data() + i * 8u);
            const uint64_t diff = cur - prev;
            writeLe64(dst.data() + i * 8u, zigZagEncode64(diff));
            prev = cur;
        }
    } else if (stride == 16u) {
        uint32_t prev[4] = {0u, 0u, 0u, 0u};
        for (size_t i = 0u; i < count; ++i) {
            for (size_t lane = 0u; lane < 4u; ++lane) {
                const size_t off = i * 16u + lane * 4u;
                const uint32_t cur = readLe32(src.data() + off);
                const uint32_t diff = cur - prev[lane];
                writeLe32(dst.data() + off, zigZagEncode32(diff));
                prev[lane] = cur;
            }
        }
    } else {
        std::memcpy(dst.data(), src.data(), n);
        return;
    }

    if (alignedBytes < n) {
        std::memcpy(dst.data() + alignedBytes, src.data() + alignedBytes, n - alignedBytes);
    }
}

void deltaZigZagDecode(std::span<const uint8_t> src, std::span<uint8_t> dst, uint32_t stride) noexcept {
    CYFOLD_TRACE_SCOPE("CyFold.DeltaZigZag.Decode");
    const size_t n = src.size();
    if (n == 0u || dst.size() < n) {
        return;
    }
    const size_t count = n / stride;
    const size_t alignedBytes = count * stride;

    if (stride == 2u) {
        uint16_t acc = 0u;
        for (size_t i = 0u; i < count; ++i) {
            const uint16_t diff = zigZagDecode16(readLe16(src.data() + i * 2u));
            acc = static_cast<uint16_t>(acc + diff);
            writeLe16(dst.data() + i * 2u, acc);
        }
    } else if (stride == 4u) {
        uint32_t acc = 0u;
        for (size_t i = 0u; i < count; ++i) {
            const uint32_t diff = zigZagDecode32(readLe32(src.data() + i * 4u));
            acc += diff;
            writeLe32(dst.data() + i * 4u, acc);
        }
    } else if (stride == 8u) {
        uint64_t acc = 0ULL;
        for (size_t i = 0u; i < count; ++i) {
            const uint64_t diff = zigZagDecode64(readLe64(src.data() + i * 8u));
            acc += diff;
            writeLe64(dst.data() + i * 8u, acc);
        }
    } else if (stride == 16u) {
        uint32_t acc[4] = {0u, 0u, 0u, 0u};
        for (size_t i = 0u; i < count; ++i) {
            for (size_t lane = 0u; lane < 4u; ++lane) {
                const size_t off = i * 16u + lane * 4u;
                const uint32_t diff = zigZagDecode32(readLe32(src.data() + off));
                acc[lane] += diff;
                writeLe32(dst.data() + off, acc[lane]);
            }
        }
    } else {
        std::memcpy(dst.data(), src.data(), n);
        return;
    }

    if (alignedBytes < n) {
        std::memcpy(dst.data() + alignedBytes, src.data() + alignedBytes, n - alignedBytes);
    }
}

void bitPackRleEncode(std::span<const uint8_t> src, uint32_t stride, std::vector<uint8_t>& out) {
    CYFOLD_TRACE_SCOPE("CyFold.BitPackRle.Encode");
    out.clear();
    if (stride != 2u && stride != 4u) {
        out.assign(src.begin(), src.end());
        return;
    }

    const size_t n = src.size();
    const size_t elemCount = n / stride;
    const size_t tailBytes = n % stride;

    out.reserve(n / 2u + 32u);

    size_t idx = 0u;
    while (idx < elemCount) {
        const size_t groupLen = std::min<size_t>(32u, elemCount - idx);
        uint32_t vals[32];
        uint32_t orAll = 0u;
        bool allEqual = true;

        for (size_t g = 0u; g < groupLen; ++g) {
            const uint32_t v = (stride == 2u)
                                   ? static_cast<uint32_t>(readLe16(src.data() + (idx + g) * 2u))
                                   : readLe32(src.data() + (idx + g) * 4u);
            vals[g] = v;
            orAll |= v;
            if (g > 0u && v != vals[0]) {
                allEqual = false;
            }
        }

        if (allEqual && groupLen >= 2u) {
            out.push_back(0x80u); // RLE constant group
            if (stride == 2u) {
                out.push_back(static_cast<uint8_t>(vals[0] & 0xFFu));
                out.push_back(static_cast<uint8_t>((vals[0] >> 8u) & 0xFFu));
            } else {
                out.push_back(static_cast<uint8_t>(vals[0] & 0xFFu));
                out.push_back(static_cast<uint8_t>((vals[0] >> 8u) & 0xFFu));
                out.push_back(static_cast<uint8_t>((vals[0] >> 16u) & 0xFFu));
                out.push_back(static_cast<uint8_t>((vals[0] >> 24u) & 0xFFu));
            }
        } else {
            const uint32_t bw = bitWidth32(orAll);
            out.push_back(static_cast<uint8_t>(bw));
            if (bw > 0u) {
                uint64_t bitBuf = 0ULL;
                uint32_t bitCount = 0u;
                for (size_t g = 0u; g < groupLen; ++g) {
                    bitBuf |= (static_cast<uint64_t>(vals[g]) << bitCount);
                    bitCount += bw;
                    while (bitCount >= 8u) {
                        out.push_back(static_cast<uint8_t>(bitBuf & 0xFFULL));
                        bitBuf >>= 8u;
                        bitCount -= 8u;
                    }
                }
                if (bitCount > 0u) {
                    out.push_back(static_cast<uint8_t>(bitBuf & 0xFFULL));
                }
            }
        }

        idx += groupLen;
    }

    if (tailBytes > 0u) {
        out.insert(out.end(), src.data() + elemCount * stride, src.data() + n);
    }
}

Status bitPackRleDecode(
    std::span<const uint8_t> src,
    uint32_t stride,
    std::span<uint8_t> dst) {
    CYFOLD_TRACE_SCOPE("CyFold.BitPackRle.Decode");
    if (stride != 2u && stride != 4u) {
        if (src.size() != dst.size()) {
            return Status::error(ErrorCode::OutputSizeMismatch, "BitPackRle raw fallback size mismatch");
        }
        if (!src.empty()) {
            bulkCopyBytes(dst.data(), src.data(), src.size());
        }
        return Status::ok();
    }

    const size_t n = dst.size();
    const size_t elemCount = n / stride;
    const size_t tailBytes = n % stride;
    const uint32_t maxBw = stride * 8u;

    size_t inPos = 0u;
    size_t idx = 0u;

    while (idx < elemCount) {
        if (inPos >= src.size()) {
            return Status::error(ErrorCode::TruncatedInput, "BitPackRle truncated group header");
        }
        const uint8_t ctrl = src[inPos++];
        const size_t groupLen = std::min<size_t>(32u, elemCount - idx);

        if (ctrl == 0x80u) {
            if (inPos + stride > src.size()) {
                return Status::error(ErrorCode::TruncatedInput, "BitPackRle truncated RLE value");
            }
            const uint32_t val =
                (stride == 2u) ? static_cast<uint32_t>(readLe16(src.data() + inPos))
                               : readLe32(src.data() + inPos);
            inPos += stride;

            for (size_t g = 0u; g < groupLen; ++g) {
                if (stride == 2u) {
                    writeLe16(dst.data() + (idx + g) * 2u, static_cast<uint16_t>(val));
                } else {
                    writeLe32(dst.data() + (idx + g) * 4u, val);
                }
            }
        } else {
            const uint32_t bw = ctrl;
            if (bw > maxBw) {
                return Status::error(ErrorCode::CorruptedStream, "BitPackRle invalid bit width");
            }
            const size_t packedBytes = (groupLen * bw + 7u) / 8u;
            if (inPos + packedBytes > src.size()) {
                return Status::error(ErrorCode::TruncatedInput, "BitPackRle truncated packed group");
            }

            const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
            uint64_t bitBuf = 0ULL;
            uint32_t bitCount = 0u;
            size_t readEnd = inPos + packedBytes;

            for (size_t g = 0u; g < groupLen; ++g) {
                while (bitCount < bw && inPos < readEnd) {
                    bitBuf |= (static_cast<uint64_t>(src[inPos++]) << bitCount);
                    bitCount += 8u;
                }
                const uint32_t val = static_cast<uint32_t>(bitBuf & mask);
                bitBuf >>= bw;
                bitCount -= bw;
                if (stride == 2u) {
                    writeLe16(dst.data() + (idx + g) * 2u, static_cast<uint16_t>(val));
                } else {
                    writeLe32(dst.data() + (idx + g) * 4u, val);
                }
            }
            inPos = readEnd;
        }

        idx += groupLen;
    }

    if (inPos + tailBytes != src.size()) {
        return Status::error(ErrorCode::OutputSizeMismatch, "BitPackRle trailing byte count mismatch");
    }
    if (tailBytes > 0u) {
        std::memcpy(dst.data() + elemCount * stride, src.data() + inPos, tailBytes);
    }

    return Status::ok();
}

uint8_t estimateBestStructuredStride(std::span<const uint8_t> input) {
    // Same candidate filters as the Auto filter search below; ties keep the earlier stride (4 first:
    // the most common element width for float32 / uint32 game data).
    const uint8_t strides[] = {4u, 2u, 8u};
    uint8_t bestStride = 4u;
    double bestEstimate = 0.0;
    bool hasBest = false;
    std::vector<uint8_t> filtered;
    for (uint8_t stride : strides) {
        uint8_t masks[5] = {
            static_cast<uint8_t>(gpu::kStructuredFilterByteShuffle),
            static_cast<uint8_t>(gpu::kStructuredFilterDeltaZigZag | gpu::kStructuredFilterByteShuffle),
            0u, 0u, 0u};
        size_t maskCount = 2u; // mask 0 (no filter) does not depend on the stride
        if (stride == 2u || stride == 4u) {
            masks[maskCount++] = static_cast<uint8_t>(gpu::kStructuredFilterDeltaZigZag | gpu::kStructuredFilterBitPackRle);
            masks[maskCount++] = static_cast<uint8_t>(gpu::kStructuredFilterBitPackRle);
        }
        for (size_t m = 0u; m < maskCount; ++m) {
            (void)applyForwardFilters(input, masks[m], stride, filtered);
            const double est = estimateCompressedBytesFast(filtered);
            if (!hasBest || est < bestEstimate) {
                bestEstimate = est;
                bestStride = stride;
                hasBest = true;
            }
        }
    }
    return bestStride;
}

Status encodeStructuredBlock(
    std::span<const uint8_t> input,
    const CompressOptions& options,
    std::vector<uint8_t>& outPayload,
    uint8_t& outFilterMask,
    uint8_t& outStride) {
    CYFOLD_TRACE_SCOPE("CyFold.Structured.Encode");
    if (input.size() > maxBlockSizeForLayout(options.frameLayout)) {
        return Status::error(ErrorCode::InvalidArgument, "Structured block exceeds the layout's block size");
    }
    const uint32_t stride = isValidStructuredStride(options.structuredStride)
                                ? static_cast<uint32_t>(options.structuredStride)
                                : 4u;
    outStride = static_cast<uint8_t>(stride);

    const uint32_t preferredInner =
        (options.level <= 2u) ? gpu::kBlockModeFast : gpu::kBlockModeBalanced;

    const bool isAuto = (options.structuredFilterMask & static_cast<uint8_t>(StructuredFilter::Auto)) != 0u;

    if (!isAuto) {
        const uint8_t mask = static_cast<uint8_t>(options.structuredFilterMask & 0x07u);
        std::vector<uint8_t> filtered;
        const uint8_t applied = applyForwardFilters(input, mask, stride, filtered);
        outFilterMask = applied;
        return encodeWithInner(filtered, applied, stride, options.level, preferredInner, options.frameLayout,
                               outPayload);
    }

    // Auto mode: rank deterministic pre-filter candidates with fast O(N) entropy/run estimator,
    // then run full inner compression only on the top winner (or top 2 for offline levels >= 7 or close ties).
    std::vector<uint8_t> candidateMasks = {
        static_cast<uint8_t>(gpu::kStructuredFilterByteShuffle),
        static_cast<uint8_t>(gpu::kStructuredFilterDeltaZigZag | gpu::kStructuredFilterByteShuffle),
        0u,
    };
    if (stride == 2u || stride == 4u) {
        candidateMasks.push_back(
            static_cast<uint8_t>(gpu::kStructuredFilterDeltaZigZag | gpu::kStructuredFilterBitPackRle));
        candidateMasks.push_back(static_cast<uint8_t>(gpu::kStructuredFilterBitPackRle));
    }

    struct ScoredCandidate {
        uint8_t mask = 0u;
        double estBytes = 0.0;
        std::vector<uint8_t> filtered;
    };

    std::vector<ScoredCandidate> scored;
    scored.reserve(candidateMasks.size());
    for (uint8_t mask : candidateMasks) {
        ScoredCandidate sc{};
        sc.mask = applyForwardFilters(input, mask, stride, sc.filtered);
        sc.estBytes = estimateCompressedBytesFast(sc.filtered);
        scored.push_back(std::move(sc));
    }

    std::stable_sort(scored.begin(), scored.end(), [](const ScoredCandidate& a, const ScoredCandidate& b) {
        return a.estBytes < b.estBytes;
    });

    size_t trialsToRun = 1u;
    if (scored.size() >= 2u &&
        (options.level >= 7u || scored[1].estBytes <= scored[0].estBytes * 1.06)) {
        trialsToRun = 2u;
    }

    std::vector<uint8_t> bestPayload;
    uint8_t bestMask = 0u;
    bool hasBest = false;

    for (size_t t = 0u; t < trialsToRun; ++t) {
        std::vector<uint8_t> trial;
        Status st = encodeWithInner(
            scored[t].filtered, scored[t].mask, stride, options.level, preferredInner, options.frameLayout, trial);
        if (!st.isOk()) {
            return st;
        }
        if (!hasBest || trial.size() < bestPayload.size()) {
            bestPayload = std::move(trial);
            bestMask = scored[t].mask;
            hasBest = true;
        }
    }

    outPayload = std::move(bestPayload);
    outFilterMask = bestMask;
    return Status::ok();
}

Status decodeStructuredBlock(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output,
    FrameLayout layout) {
    CYFOLD_TRACE_SCOPE("CyFold.Structured.Decode");
    if (payload.size() < sizeof(gpu::StructuredBlockHeader)) {
        return Status::error(ErrorCode::TruncatedInput, "Structured block shorter than header");
    }

    const uint8_t* const base = payload.data();
    const uint32_t filterMask = readLe32(base + 0u);
    const uint32_t stride = readLe32(base + 4u);
    const uint32_t innerMode = readLe32(base + 8u);
    const uint32_t filteredSize = readLe32(base + 12u);

    if ((filterMask & ~0x07u) != 0u || !isValidStructuredStride(stride)) {
        return Status::error(ErrorCode::CorruptedHeader, "Structured block invalid filterMask or stride");
    }
    if (!isValidFrameLayout(layout) || filteredSize > maxBlockSizeForLayout(layout) + 4096u) {
        return Status::error(ErrorCode::CorruptedHeader, "Structured block filteredSize exceeds limit");
    }
    const std::span<const uint8_t> innerPayload = payload.subspan(sizeof(gpu::StructuredBlockHeader));

    const bool doUnshuffle = (filterMask & gpu::kStructuredFilterByteShuffle) != 0u;
    const bool doUnpack = (filterMask & gpu::kStructuredFilterBitPackRle) != 0u && (stride == 2u || stride == 4u);
    const bool doUndelta = (filterMask & gpu::kStructuredFilterDeltaZigZag) != 0u;
    const uint32_t stageCount = (doUnshuffle ? 1u : 0u) + (doUnpack ? 1u : 0u) + (doUndelta ? 1u : 0u);
    if (!doUnpack && filteredSize != output.size()) {
        return Status::error(ErrorCode::OutputSizeMismatch, "Structured filteredSize != output size");
    }

    // Ping-pong through two per-thread scratch buffers; the last stage writes straight into `output`
    // and an unfiltered block decodes its inner payload directly into `output` (no copy at all).
    const size_t scratchBytes = std::max<size_t>(filteredSize, output.size()) + detail::lz::kWildSlack;
    uint8_t* const bufA = stageCount > 0u ? detail::threadScratch(detail::ScratchSlot::StructuredA, scratchBytes) : nullptr;
    uint8_t* const bufB = stageCount > 1u ? detail::threadScratch(detail::ScratchSlot::StructuredB, scratchBytes) : nullptr;
    if ((stageCount > 0u && bufA == nullptr) || (stageCount > 1u && bufB == nullptr)) {
        return Status::error(ErrorCode::InternalError, "Structured decode scratch allocation failed");
    }

    const std::span<uint8_t> innerOut = stageCount == 0u ? output.first(filteredSize) : std::span<uint8_t>(bufA, filteredSize);
    if (innerMode == gpu::kBlockModeStoredRaw) {
        if (innerPayload.size() != filteredSize) {
            return Status::error(ErrorCode::CorruptedStream, "Structured inner StoredRaw size mismatch");
        }
        if (filteredSize > 0u) {
            std::memcpy(innerOut.data(), innerPayload.data(), filteredSize);
        }
    } else if (innerMode == gpu::kBlockModeFast) {
        Status st = detail::decodeFastForLayout(layout, innerPayload, innerOut);
        if (!st.isOk()) return st;
    } else if (innerMode == gpu::kBlockModeBalanced) {
        Status st = detail::decodeBalancedForLayout(layout, innerPayload, innerOut);
        if (!st.isOk()) return st;
    } else {
        return Status::error(ErrorCode::UnsupportedProfile, "Structured invalid innerMode");
    }
    if (stageCount == 0u) {
        return Status::ok();
    }

    // Apply inverse filters in reverse order: Unshuffle -> UnBitPackRle -> UnDeltaZigZag.
    std::span<uint8_t> cur = innerOut;
    uint32_t stage = 0u;
    auto nextDst = [&](size_t bytes) -> std::span<uint8_t> {
        ++stage;
        if (stage == stageCount) {
            return output.first(bytes);
        }
        uint8_t* const other = (cur.data() == bufA) ? bufB : bufA;
        return std::span<uint8_t>(other, bytes);
    };

    if (doUnshuffle) {
        const std::span<uint8_t> dst = nextDst(cur.size());
        if (dst.size() != cur.size()) {
            return Status::error(ErrorCode::OutputSizeMismatch, "Structured decoded size mismatch");
        }
        byteUnshuffle(cur, dst, stride);
        cur = dst;
    }
    if (doUnpack) {
        const std::span<uint8_t> dst = nextDst(output.size());
        Status st = bitPackRleDecode(cur, stride, dst);
        if (!st.isOk()) return st;
        cur = dst;
    }
    if (cur.size() != output.size()) {
        return Status::error(ErrorCode::OutputSizeMismatch, "Structured decoded size mismatch");
    }
    if (doUndelta) {
        const std::span<uint8_t> dst = nextDst(output.size());
        deltaZigZagDecode(cur, dst, stride);
    }

    return Status::ok();
}

} // namespace cyfold
