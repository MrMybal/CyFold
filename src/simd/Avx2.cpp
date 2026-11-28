#include "cyfold/core/Cpu.h"
#include "cyfold/codec/FastCodec.h"
#include "cyfold/codec/Rans32.h"
#include "cyfold/codec/StructuredCodec.h"
#include "cyfold/shared/GpuFrameDesc.h"

#include <cstring>
#include <immintrin.h>

namespace cyfold {

namespace {

inline uint16_t readLe16Avx2(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

inline uint32_t readLe32Avx2(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline size_t alignUp4Avx2(size_t n) noexcept {
    return (n + 3u) & ~size_t{3u};
}

} // namespace

void bulkCopyBytesAvx2(void* dst, const void* src, size_t bytes) noexcept {
    if (bytes == 0u || dst == src) {
        return;
    }
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);

    size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 32u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 32u), v1);
    }
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i), v);
    }
    if (i < bytes) {
        std::memcpy(d + i, s + i, bytes - i);
    }
}

void matchCopyBytesAvx2(uint8_t* dst, size_t offset, size_t length) noexcept {
    if (length == 0u) {
        return;
    }
    const uint8_t* src = dst - offset;
    if (offset == 1u) {
        const __m256i fill = _mm256_set1_epi8(static_cast<char>(src[0]));
        size_t i = 0u;
        for (; i + 32u <= length; i += 32u) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), fill);
        }
        if (i < length) {
            std::memset(dst + i, src[0], length - i);
        }
        return;
    }
    if (offset >= 32u) {
        size_t i = 0u;
        for (; i + 32u <= length; i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
        }
        for (; i < length; ++i) {
            dst[i] = src[i];
        }
        return;
    }
    if (offset >= 16u) {
        size_t i = 0u;
        for (; i + 16u <= length; i += 16u) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v);
        }
        for (; i < length; ++i) {
            dst[i] = src[i];
        }
        return;
    }
    for (size_t i = 0u; i < length; ++i) {
        dst[i] = src[i];
    }
}

Status decodeFastBlockAvx2(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output) {
    if (payload.size() < sizeof(gpu::FastBlockHeader)) {
        return Status::error(ErrorCode::TruncatedInput, "Fast block shorter than header");
    }

    const uint8_t* const base = payload.data();
    const uint32_t tokenCount = readLe32Avx2(base + 0u);
    const uint32_t literalCount = readLe32Avx2(base + 4u);
    const uint32_t matchCount = readLe32Avx2(base + 8u);
    const uint32_t extraLenBytes = readLe32Avx2(base + 12u);

    const uint64_t offsetBytes = alignUp4Avx2(static_cast<uint64_t>(matchCount) * 2ULL);
    const uint64_t totalNeeded = static_cast<uint64_t>(sizeof(gpu::FastBlockHeader)) +
                                 offsetBytes +
                                 static_cast<uint64_t>(tokenCount) +
                                 static_cast<uint64_t>(extraLenBytes) +
                                 static_cast<uint64_t>(literalCount);
    if (totalNeeded > payload.size()) {
        return Status::error(ErrorCode::TruncatedInput, "Fast block sub-streams exceed payload size");
    }

    const uint8_t* const offsetsPtr = base + sizeof(gpu::FastBlockHeader);
    const uint8_t* const tokensPtr = offsetsPtr + offsetBytes;
    const uint8_t* const extraPtr = tokensPtr + tokenCount;
    const uint8_t* const litPtr = extraPtr + extraLenBytes;

    uint8_t* const out = output.data();
    const size_t outCap = output.size();

    size_t outPos = 0u;
    size_t litCursor = 0u;
    size_t matchCursor = 0u;
    size_t extraCursor = 0u;

    auto readExtra = [&](uint32_t& acc) -> bool {
        for (;;) {
            if (extraCursor >= extraLenBytes) {
                return false;
            }
            const uint8_t b = extraPtr[extraCursor++];
            acc += b;
            if (acc > outCap) {
                return false;
            }
            if (b < 255u) {
                return true;
            }
        }
    };

    for (uint32_t t = 0u; t < tokenCount; ++t) {
        const uint8_t token = tokensPtr[t];
        uint32_t litLen = static_cast<uint32_t>(token >> 4u);
        const uint32_t matchCode = static_cast<uint32_t>(token & 0x0Fu);

        if (litLen == 15u) {
            if (!readExtra(litLen)) {
                return Status::error(ErrorCode::CorruptedStream, "Fast block truncated/overflow literal extraLen");
            }
        }
        if (litLen > literalCount - litCursor || litLen > outCap - outPos) {
            return Status::error(ErrorCode::CorruptedStream, "Fast block literal run out of bounds");
        }
        if (litLen > 0u) {
            bulkCopyBytesAvx2(out + outPos, litPtr + litCursor, litLen);
            litCursor += litLen;
            outPos += litLen;
        }

        if (matchCode == 0u) {
            continue;
        }

        uint32_t matchLen = matchCode + 3u;
        if (matchCode == 15u) {
            if (!readExtra(matchLen)) {
                return Status::error(ErrorCode::CorruptedStream, "Fast block truncated/overflow match extraLen");
            }
        }
        if (matchCursor >= matchCount) {
            return Status::error(ErrorCode::CorruptedStream, "Fast block match count underflow");
        }
        const uint32_t offset = readLe16Avx2(offsetsPtr + matchCursor * 2u);
        ++matchCursor;

        if (offset == 0u || offset > outPos) {
            return Status::error(ErrorCode::InvalidLzOffset, "Fast block invalid LZ match offset");
        }
        if (matchLen > outCap - outPos) {
            return Status::error(ErrorCode::CorruptedStream, "Fast block match exceeds output bounds");
        }
        matchCopyBytesAvx2(out + outPos, offset, matchLen);
        outPos += matchLen;
    }

    if (outPos != outCap || litCursor != literalCount || matchCursor != matchCount ||
        extraCursor != extraLenBytes) {
        return Status::error(ErrorCode::OutputSizeMismatch, "Fast block decoded size/stream count mismatch");
    }

    return Status::ok();
}

Status decodeRans32Avx2(
    std::span<const uint8_t> encoded,
    std::span<uint8_t> output) {
    Rans32ParsedHeader parsed{};
    Status st = parseRans32HeaderAndTable(encoded, output.size(), parsed);
    if (!st.isOk()) {
        return st;
    }

    const size_t n = output.size();
    if (n == 0u) {
        return Status::ok();
    }
    if ((parsed.flags & gpu::kRansFlagRaw) != 0u) {
        bulkCopyBytesAvx2(output.data(), parsed.wordsBase, n);
        return Status::ok();
    }
    if ((parsed.flags & gpu::kRansFlagSingleSymbol) != 0u) {
        std::memset(output.data(), parsed.singleSymbol, n);
        return Status::ok();
    }

    alignas(32) uint32_t states[32];
    uint32_t cursors[32];
    uint32_t ends[32];
    for (uint32_t l = 0u; l < 32u; ++l) {
        states[l] = parsed.initialStates[l];
        cursors[l] = parsed.laneWordOffsets[l];
        ends[l] = parsed.laneWordOffsets[l] + parsed.laneWordCounts[l];
    }

    uint8_t* const out = output.data();
    const uint8_t* const wordsBase = parsed.wordsBase;
    const int* const slotInfo = reinterpret_cast<const int*>(parsed.slotInfo);

    const __m256i vMask12 = _mm256_set1_epi32(static_cast<int>(gpu::kRansProbScale - 1u));
    const __m256i vMask8 = _mm256_set1_epi32(0xFF);
    const __m256i vLowerBound = _mm256_set1_epi32(static_cast<int>(gpu::kRansStateLowerBound));

    const size_t fullRounds = n / 32u;
    const size_t rem = n & 31u;

    for (size_t r = 0u; r < fullRounds; ++r) {
        uint8_t* const dst = out + r * 32u;
        for (uint32_t g = 0u; g < 32u; g += 8u) {
            __m256i vState = _mm256_load_si256(reinterpret_cast<const __m256i*>(states + g));
            const __m256i vSlot = _mm256_and_si256(vState, vMask12);
            const __m256i vInfo = _mm256_i32gather_epi32(slotInfo, vSlot, 4);

            const __m256i vSym = _mm256_and_si256(vInfo, vMask8);
            const __m256i vFreq = _mm256_and_si256(_mm256_srli_epi32(vInfo, 8), vMask12);
            const __m256i vCdf = _mm256_srli_epi32(vInfo, 20);

            const __m256i vHigh = _mm256_srli_epi32(vState, 12);
            const __m256i vProd = _mm256_mullo_epi32(vFreq, vHigh);
            const __m256i vRem = _mm256_sub_epi32(vSlot, vCdf);
            vState = _mm256_add_epi32(vProd, vRem);

            // Pack 8 uint32 symbols -> 8 bytes
            alignas(32) uint32_t symTmp[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(symTmp), vSym);
            for (uint32_t k = 0u; k < 8u; ++k) {
                dst[g + k] = static_cast<uint8_t>(symTmp[k]);
            }

            _mm256_store_si256(reinterpret_cast<__m256i*>(states + g), vState);

            // Fast mask check: only renormalize lanes where state < 65536 (using unsigned compare via XOR sign bit)
            const __m256i vSignFlip = _mm256_set1_epi32(static_cast<int>(0x80000000u));
            const __m256i vCmp = _mm256_cmpgt_epi32(
                _mm256_xor_si256(vLowerBound, vSignFlip),
                _mm256_xor_si256(vState, vSignFlip));
            uint32_t renormMask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(vCmp)));
            while (renormMask != 0u) {
                unsigned long bitIdx = 0u;
#if defined(_MSC_VER)
                _BitScanForward(&bitIdx, renormMask);
#else
                bitIdx = static_cast<unsigned long>(__builtin_ctz(renormMask));
#endif
                renormMask &= renormMask - 1u;
                const uint32_t l = g + static_cast<uint32_t>(bitIdx);
                if (cursors[l] >= ends[l]) {
                    return Status::error(ErrorCode::CorruptedStream, "Rans32 AVX2 lane word underflow");
                }
                const uint32_t w = readLe16Avx2(wordsBase + static_cast<size_t>(cursors[l]) * 2u);
                ++cursors[l];
                states[l] = (states[l] << 16u) | w;
            }
        }
    }

    if (rem > 0u) {
        uint8_t* const dst = out + fullRounds * 32u;
        for (size_t l = 0u; l < rem; ++l) {
            uint32_t s = states[l];
            const uint32_t slot = s & (gpu::kRansProbScale - 1u);
            const uint32_t info = parsed.slotInfo[slot];
            const uint32_t sym = info & 0xFFu;
            const uint32_t freq = (info >> 8u) & 0xFFFu;
            const uint32_t cdf = info >> 20u;

            dst[l] = static_cast<uint8_t>(sym);
            s = freq * (s >> gpu::kRansProbBits) + (slot - cdf);
            if (s < gpu::kRansStateLowerBound) {
                if (cursors[l] >= ends[l]) {
                    return Status::error(ErrorCode::CorruptedStream, "Rans32 AVX2 tail word underflow");
                }
                const uint32_t w = readLe16Avx2(wordsBase + static_cast<size_t>(cursors[l]) * 2u);
                ++cursors[l];
                s = (s << 16u) | w;
            }
            states[l] = s;
        }
    }

    for (uint32_t l = 0u; l < 32u; ++l) {
        if (cursors[l] != ends[l] || states[l] != gpu::kRansStateLowerBound) {
            return Status::error(ErrorCode::CorruptedStream, "Rans32 AVX2 final lane state/cursor mismatch");
        }
    }

    return Status::ok();
}

void byteShuffleAvx2(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept {
    const size_t count = size / stride;
    const size_t aligned = count * stride;

    if (stride == 4u) {
        const __m256i shuf = _mm256_setr_epi8(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        uint8_t* p0 = dst;
        uint8_t* p1 = dst + count;
        uint8_t* p2 = dst + count * 2u;
        uint8_t* p3 = dst + count * 3u;
        size_t i = 0u;
        for (; i + 8u <= count; i += 8u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 4u));
            const __m256i t = _mm256_shuffle_epi8(v, shuf);
            const __m256i perm = _mm256_permutevar8x32_epi32(t, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            alignas(32) uint64_t planes[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(planes), perm);
            std::memcpy(p0 + i, &planes[0], 8u);
            std::memcpy(p1 + i, &planes[1], 8u);
            std::memcpy(p2 + i, &planes[2], 8u);
            std::memcpy(p3 + i, &planes[3], 8u);
        }
        for (; i < count; ++i) {
            p0[i] = src[i * 4u + 0u];
            p1[i] = src[i * 4u + 1u];
            p2[i] = src[i * 4u + 2u];
            p3[i] = src[i * 4u + 3u];
        }
        if (aligned < size) {
            std::memcpy(dst + aligned, src + aligned, size - aligned);
        }
        return;
    }

    if (stride == 2u) {
        const __m256i shuf = _mm256_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
        uint8_t* p0 = dst;
        uint8_t* p1 = dst + count;
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 2u));
            const __m256i t = _mm256_shuffle_epi8(v, shuf);
            const __m256i perm = _mm256_permute4x64_epi64(t, 0xD8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + i), _mm256_castsi256_si128(perm));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + i), _mm256_extracti128_si256(perm, 1));
        }
        for (; i < count; ++i) {
            p0[i] = src[i * 2u + 0u];
            p1[i] = src[i * 2u + 1u];
        }
        if (aligned < size) {
            std::memcpy(dst + aligned, src + aligned, size - aligned);
        }
        return;
    }

    byteShuffleScalar(src, dst, size, stride);
}

void byteUnshuffleAvx2(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept {
    const size_t count = size / stride;
    const size_t aligned = count * stride;

    if (stride == 4u) {
        const uint8_t* p0 = src;
        const uint8_t* p1 = src + count;
        const uint8_t* p2 = src + count * 2u;
        const uint8_t* p3 = src + count * 3u;
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
            const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
            const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));

            const __m128i lo01 = _mm_unpacklo_epi8(v0, v1);
            const __m128i hi01 = _mm_unpackhi_epi8(v0, v1);
            const __m128i lo23 = _mm_unpacklo_epi8(v2, v3);
            const __m128i hi23 = _mm_unpackhi_epi8(v2, v3);

            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 4u + 0u), _mm_unpacklo_epi16(lo01, lo23));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 4u + 16u), _mm_unpackhi_epi16(lo01, lo23));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 4u + 32u), _mm_unpacklo_epi16(hi01, hi23));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 4u + 48u), _mm_unpackhi_epi16(hi01, hi23));
        }
        for (; i < count; ++i) {
            dst[i * 4u + 0u] = p0[i];
            dst[i * 4u + 1u] = p1[i];
            dst[i * 4u + 2u] = p2[i];
            dst[i * 4u + 3u] = p3[i];
        }
        if (aligned < size) {
            std::memcpy(dst + aligned, src + aligned, size - aligned);
        }
        return;
    }

    if (stride == 2u) {
        const uint8_t* p0 = src;
        const uint8_t* p1 = src + count;
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 2u + 0u), _mm_unpacklo_epi8(v0, v1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 2u + 16u), _mm_unpackhi_epi8(v0, v1));
        }
        for (; i < count; ++i) {
            dst[i * 2u + 0u] = p0[i];
            dst[i * 2u + 1u] = p1[i];
        }
        if (aligned < size) {
            std::memcpy(dst + aligned, src + aligned, size - aligned);
        }
        return;
    }

    byteUnshuffleScalar(src, dst, size, stride);
}

} // namespace cyfold
