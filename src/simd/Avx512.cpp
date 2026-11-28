#include "cyfold/core/Cpu.h"
#include "cyfold/codec/FastCodec.h"
#include "cyfold/codec/Rans32.h"
#include "cyfold/codec/StructuredCodec.h"
#include "cyfold/shared/GpuFrameDesc.h"

#include <cstring>
#include <immintrin.h>

namespace cyfold {

namespace {

inline uint16_t readLe16Avx512(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

inline uint32_t readLe32Avx512(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline size_t alignUp4Avx512(size_t n) noexcept {
    return (n + 3u) & ~size_t{3u};
}

} // namespace

void bulkCopyBytesAvx512(void* dst, const void* src, size_t bytes) noexcept {
    if (bytes == 0u || dst == src) {
        return;
    }
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);

    size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(s + i));
        _mm512_storeu_si512(reinterpret_cast<void*>(d + i), v);
    }
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i), v);
    }
    if (i < bytes) {
        std::memcpy(d + i, s + i, bytes - i);
    }
}

void matchCopyBytesAvx512(uint8_t* dst, size_t offset, size_t length) noexcept {
    if (length == 0u) {
        return;
    }
    const uint8_t* src = dst - offset;
    if (offset == 1u) {
        const __m512i fill = _mm512_set1_epi8(static_cast<char>(src[0]));
        size_t i = 0u;
        for (; i + 64u <= length; i += 64u) {
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + i), fill);
        }
        if (i < length) {
            std::memset(dst + i, src[0], length - i);
        }
        return;
    }
    if (offset >= 64u) {
        size_t i = 0u;
        for (; i + 64u <= length; i += 64u) {
            const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + i), v);
        }
        for (; i < length; ++i) {
            dst[i] = src[i];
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
    for (size_t i = 0u; i < length; ++i) {
        dst[i] = src[i];
    }
}

Status decodeFastBlockAvx512(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output) {
    if (payload.size() < sizeof(gpu::FastBlockHeader)) {
        return Status::error(ErrorCode::TruncatedInput, "Fast block shorter than header");
    }

    const uint8_t* const base = payload.data();
    const uint32_t tokenCount = readLe32Avx512(base + 0u);
    const uint32_t literalCount = readLe32Avx512(base + 4u);
    const uint32_t matchCount = readLe32Avx512(base + 8u);
    const uint32_t extraLenBytes = readLe32Avx512(base + 12u);

    const uint64_t offsetBytes = alignUp4Avx512(static_cast<uint64_t>(matchCount) * 2ULL);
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
            bulkCopyBytesAvx512(out + outPos, litPtr + litCursor, litLen);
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
        const uint32_t offset = readLe16Avx512(offsetsPtr + matchCursor * 2u);
        ++matchCursor;

        if (offset == 0u || offset > outPos) {
            return Status::error(ErrorCode::InvalidLzOffset, "Fast block invalid LZ match offset");
        }
        if (matchLen > outCap - outPos) {
            return Status::error(ErrorCode::CorruptedStream, "Fast block match exceeds output bounds");
        }
        matchCopyBytesAvx512(out + outPos, offset, matchLen);
        outPos += matchLen;
    }

    if (outPos != outCap || litCursor != literalCount || matchCursor != matchCount ||
        extraCursor != extraLenBytes) {
        return Status::error(ErrorCode::OutputSizeMismatch, "Fast block decoded size/stream count mismatch");
    }

    return Status::ok();
}

Status decodeRans32Avx512(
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
        bulkCopyBytesAvx512(output.data(), parsed.wordsBase, n);
        return Status::ok();
    }
    if ((parsed.flags & gpu::kRansFlagSingleSymbol) != 0u) {
        std::memset(output.data(), parsed.singleSymbol, n);
        return Status::ok();
    }

    alignas(64) uint32_t states[32];
    uint32_t cursors[32];
    uint32_t ends[32];
    for (uint32_t l = 0u; l < 32u; ++l) {
        states[l] = parsed.initialStates[l];
        cursors[l] = parsed.laneWordOffsets[l];
        ends[l] = parsed.laneWordOffsets[l] + parsed.laneWordCounts[l];
    }

    uint8_t* const out = output.data();
    const uint8_t* const wordsBase = parsed.wordsBase;
    const void* const slotInfo = parsed.slotInfo;

    const __m512i vMask12 = _mm512_set1_epi32(static_cast<int>(gpu::kRansProbScale - 1u));
    const __m512i vMask8 = _mm512_set1_epi32(0xFF);
    const __m512i vLowerBound = _mm512_set1_epi32(static_cast<int>(gpu::kRansStateLowerBound));

    const size_t fullRounds = n / 32u;
    const size_t rem = n & 31u;

    for (size_t r = 0u; r < fullRounds; ++r) {
        uint8_t* const dst = out + r * 32u;
        for (uint32_t g = 0u; g < 32u; g += 16u) {
            __m512i vState = _mm512_load_si512(reinterpret_cast<const void*>(states + g));
            const __m512i vSlot = _mm512_and_si512(vState, vMask12);
            const __m512i vInfo = _mm512_i32gather_epi32(vSlot, slotInfo, 4);

            const __m512i vSym = _mm512_and_si512(vInfo, vMask8);
            const __m512i vFreq = _mm512_and_si512(_mm512_srli_epi32(vInfo, 8), vMask12);
            const __m512i vCdf = _mm512_srli_epi32(vInfo, 20);

            const __m512i vHigh = _mm512_srli_epi32(vState, 12);
            const __m512i vProd = _mm512_mullo_epi32(vFreq, vHigh);
            const __m512i vRem = _mm512_sub_epi32(vSlot, vCdf);
            vState = _mm512_add_epi32(vProd, vRem);

            // Narrow 16 x uint32 -> 16 x uint8 in one AVX-512 instruction!
            const __m128i vSymBytes = _mm512_cvtepi32_epi8(vSym);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + g), vSymBytes);

            _mm512_store_si512(reinterpret_cast<void*>(states + g), vState);

            // Native unsigned compare mask in AVX-512
            uint32_t renormMask = static_cast<uint32_t>(_mm512_cmplt_epu32_mask(vState, vLowerBound));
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
                    return Status::error(ErrorCode::CorruptedStream, "Rans32 AVX-512 lane word underflow");
                }
                const uint32_t w = readLe16Avx512(wordsBase + static_cast<size_t>(cursors[l]) * 2u);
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
                    return Status::error(ErrorCode::CorruptedStream, "Rans32 AVX-512 tail word underflow");
                }
                const uint32_t w = readLe16Avx512(wordsBase + static_cast<size_t>(cursors[l]) * 2u);
                ++cursors[l];
                s = (s << 16u) | w;
            }
            states[l] = s;
        }
    }

    for (uint32_t l = 0u; l < 32u; ++l) {
        if (cursors[l] != ends[l] || states[l] != gpu::kRansStateLowerBound) {
            return Status::error(ErrorCode::CorruptedStream, "Rans32 AVX-512 final lane state/cursor mismatch");
        }
    }

    return Status::ok();
}

void byteShuffleAvx512(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept {
    const size_t count = size / stride;
    const size_t aligned = count * stride;

    if (stride == 4u) {
        const __m512i shuf = _mm512_setr_epi32(
            0x0C080400, 0x0D090501, 0x0E0A0602, 0x0F0B0703,
            0x0C080400, 0x0D090501, 0x0E0A0602, 0x0F0B0703,
            0x0C080400, 0x0D090501, 0x0E0A0602, 0x0F0B0703,
            0x0C080400, 0x0D090501, 0x0E0A0602, 0x0F0B0703);
        const __m512i permIdx = _mm512_setr_epi32(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        uint8_t* p0 = dst;
        uint8_t* p1 = dst + count;
        uint8_t* p2 = dst + count * 2u;
        uint8_t* p3 = dst + count * 3u;
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i * 4u));
            const __m512i t = _mm512_shuffle_epi8(v, shuf);
            const __m512i p = _mm512_permutexvar_epi32(permIdx, t);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + i), _mm512_extracti32x4_epi32(p, 0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + i), _mm512_extracti32x4_epi32(p, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + i), _mm512_extracti32x4_epi32(p, 2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + i), _mm512_extracti32x4_epi32(p, 3));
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

    byteShuffleAvx2(src, dst, size, stride);
}

void byteUnshuffleAvx512(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept {
    byteUnshuffleAvx2(src, dst, size, stride);
}

} // namespace cyfold
