#include "cyfold/core/SimdConfig.h"

#if defined(CYFOLD_HAS_AVX2_TU)

#include "cyfold/core/Cpu.h"
#include "cyfold/codec/FastCodec.h"
#include "cyfold/codec/Rans32.h"
#include "cyfold/codec/StructuredCodec.h"
#include "cyfold/shared/GpuFrameDesc.h"
#include "SimdTarget.h"

#include <cstring>
#include <immintrin.h>

namespace cyfold {

namespace {

inline uint16_t readLe16Avx2(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

} // namespace

CYFOLD_TARGET_AVX2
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

CYFOLD_TARGET_AVX2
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
    // LZ reconstruction is ISA-independent: share the single optimised implementation.
    return decodeFastBlockScalar(payload, output);
}

CYFOLD_TARGET_AVX2
Status decodeRans32Avx2(
    std::span<const uint8_t> encoded,
    std::span<uint8_t> output) {
    Rans32ParsedHeader parsed;
    Status st = parseRans32HeaderAndTable(encoded, output.size(), parsed);
    if (!st.isOk()) {
        return st;
    }

    const size_t n = output.size();
    if (n == 0u) {
        return Status::ok();
    }
    if ((parsed.flags & gpu::kRansFlagRaw) != 0u) {
        std::memcpy(output.data(), parsed.wordsBase, n);
        return Status::ok();
    }
    if ((parsed.flags & gpu::kRansFlagSingleSymbol) != 0u) {
        std::memset(output.data(), parsed.singleSymbol, n);
        return Status::ok();
    }

    uint8_t* const out = output.data();
    const uint8_t* const wordsBase = parsed.wordsBase;
    const int* const slotInfo = reinterpret_cast<const int*>(parsed.slotInfo);
    const int* const wordsAsInt = reinterpret_cast<const int*>(wordsBase);

    // A 32-bit gather at word index c reads bytes [2c, 2c + 4): only lanes with cursor <= maxSafeCursor
    // use it, the (rare) others take an exact 16-bit scalar read.
    const size_t bytesAvail = static_cast<size_t>(encoded.data() + encoded.size() - wordsBase);
    const bool anySafe = bytesAvail >= 4u;
    const uint32_t maxSafeCursor = anySafe ? static_cast<uint32_t>((bytesAvail - 4u) / 2u) : 0u;

    // State / cursor / end vectors stay in registers for the whole stream (4 groups of 8 lanes).
    __m256i vS[4];
    __m256i vC[4];
    __m256i vE[4];
    for (uint32_t g = 0u; g < 4u; ++g) {
        vS[g] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(parsed.initialStates + g * 8u));
        vC[g] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(parsed.laneWordOffsets + g * 8u));
        vE[g] = _mm256_add_epi32(
            vC[g], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(parsed.laneWordCounts + g * 8u)));
    }

    const __m256i vMask12 = _mm256_set1_epi32(static_cast<int>(gpu::kRansProbScale - 1u));
    const __m256i vMask8 = _mm256_set1_epi32(0xFF);
    const __m256i vMask16 = _mm256_set1_epi32(0xFFFF);
    const __m256i vLm1 = _mm256_set1_epi32(static_cast<int>(gpu::kRansStateLowerBound - 1u));
    const __m256i vMaxSafe = _mm256_set1_epi32(static_cast<int>(maxSafeCursor));
    const __m256i vPackPerm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    const size_t fullRounds = n / 32u;
    for (size_t r = 0u; r < fullRounds; ++r) {
        __m256i vSym[4];
        for (uint32_t g = 0u; g < 4u; ++g) {
            const __m256i vSlot = _mm256_and_si256(vS[g], vMask12);
            const __m256i vInfo = _mm256_i32gather_epi32(slotInfo, vSlot, 4);
            vSym[g] = _mm256_and_si256(vInfo, vMask8);
            const __m256i vFreq = _mm256_and_si256(_mm256_srli_epi32(vInfo, 8), vMask12);
            const __m256i vCdf = _mm256_srli_epi32(vInfo, 20);
            __m256i s = _mm256_add_epi32(_mm256_mullo_epi32(vFreq, _mm256_srli_epi32(vS[g], 12)),
                                         _mm256_sub_epi32(vSlot, vCdf));

            // s < L  <=>  max_u32(s, L - 1) == L - 1
            const __m256i vRenorm = _mm256_cmpeq_epi32(_mm256_max_epu32(s, vLm1), vLm1);
            const uint32_t renormBits =
                static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(vRenorm)));
            if (renormBits != 0u) {
                // underflow: cursor >= end  <=>  max_u32(cursor, end) == cursor
                const __m256i vUnder = _mm256_and_si256(
                    vRenorm, _mm256_cmpeq_epi32(_mm256_max_epu32(vC[g], vE[g]), vC[g]));
                if (_mm256_movemask_ps(_mm256_castsi256_ps(vUnder)) != 0) {
                    return Status::error(ErrorCode::CorruptedStream, "Rans32 AVX2 lane word underflow");
                }
                // safe: cursor <= maxSafe  <=>  max_u32(cursor, maxSafe) == maxSafe
                const __m256i vSafe = anySafe
                    ? _mm256_and_si256(vRenorm, _mm256_cmpeq_epi32(_mm256_max_epu32(vC[g], vMaxSafe), vMaxSafe))
                    : _mm256_setzero_si256();
                const __m256i vW = _mm256_and_si256(
                    _mm256_mask_i32gather_epi32(_mm256_setzero_si256(), wordsAsInt, vC[g], vSafe, 2), vMask16);
                s = _mm256_blendv_epi8(s, _mm256_or_si256(_mm256_slli_epi32(s, 16), vW), vSafe);
                vC[g] = _mm256_sub_epi32(vC[g], vSafe); // vSafe lanes are -1 -> cursor + 1
                const uint32_t safeBits =
                    static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(vSafe)));
                const uint32_t slow = renormBits & ~safeBits;
                if (slow != 0u) {
                    alignas(32) uint32_t sv[8];
                    alignas(32) uint32_t cv[8];
                    _mm256_store_si256(reinterpret_cast<__m256i*>(sv), s);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(cv), vC[g]);
                    for (uint32_t l = 0u; l < 8u; ++l) {
                        if (((slow >> l) & 1u) != 0u) {
                            sv[l] = (sv[l] << 16u) | readLe16Avx2(wordsBase + static_cast<size_t>(cv[l]) * 2u);
                            ++cv[l];
                        }
                    }
                    s = _mm256_load_si256(reinterpret_cast<const __m256i*>(sv));
                    vC[g] = _mm256_load_si256(reinterpret_cast<const __m256i*>(cv));
                }
            }
            vS[g] = s;
        }
        // Pack 4 x 8 uint32 symbols (<= 255) into 32 ordered bytes.
        const __m256i p01 = _mm256_packus_epi32(vSym[0], vSym[1]);
        const __m256i p23 = _mm256_packus_epi32(vSym[2], vSym[3]);
        const __m256i bytes = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p01, p23), vPackPerm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + r * 32u), bytes);
    }

    // Tail (< 32 symbols) and final-state verification on spilled lane state.
    alignas(32) uint32_t states[32];
    alignas(32) uint32_t cursors[32];
    alignas(32) uint32_t ends[32];
    for (uint32_t g = 0u; g < 4u; ++g) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(states + g * 8u), vS[g]);
        _mm256_store_si256(reinterpret_cast<__m256i*>(cursors + g * 8u), vC[g]);
        _mm256_store_si256(reinterpret_cast<__m256i*>(ends + g * 8u), vE[g]);
    }

    const size_t rem = n & 31u;
    uint8_t* const tailDst = out + fullRounds * 32u;
    for (size_t l = 0u; l < rem; ++l) {
        uint32_t s = states[l];
        const uint32_t slot = s & (gpu::kRansProbScale - 1u);
        const uint32_t info = parsed.slotInfo[slot];
        tailDst[l] = static_cast<uint8_t>(info & 0xFFu);
        s = ((info >> 8u) & 0xFFFu) * (s >> gpu::kRansProbBits) + (slot - (info >> 20u));
        if (s < gpu::kRansStateLowerBound) {
            if (cursors[l] >= ends[l]) {
                return Status::error(ErrorCode::CorruptedStream, "Rans32 AVX2 tail word underflow");
            }
            s = (s << 16u) | readLe16Avx2(wordsBase + static_cast<size_t>(cursors[l]) * 2u);
            ++cursors[l];
        }
        states[l] = s;
    }

    for (uint32_t l = 0u; l < 32u; ++l) {
        if (cursors[l] != ends[l] || states[l] != gpu::kRansStateLowerBound) {
            return Status::error(ErrorCode::CorruptedStream, "Rans32 AVX2 final lane state/cursor mismatch");
        }
    }

    return Status::ok();
}

CYFOLD_TARGET_AVX2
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

CYFOLD_TARGET_AVX2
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

#endif // CYFOLD_HAS_AVX2_TU
