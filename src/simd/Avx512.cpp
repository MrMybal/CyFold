#include "cyfold/core/SimdConfig.h"

#if defined(CYFOLD_HAS_AVX512_TU)

#include "cyfold/core/Cpu.h"
#include "cyfold/codec/FastCodec.h"
#include "cyfold/codec/Rans32.h"
#include "cyfold/codec/StructuredCodec.h"
#include "cyfold/shared/GpuFrameDesc.h"
#include "SimdTarget.h"

#include <cstring>
#include <immintrin.h>

#if defined(__GNUC__) && !defined(__clang__)
// Without optimisation GCC implements the AVX-512 gather intrinsics as macros that convert the
// __mmask16 argument to `short`, which -Wsign-conversion reports inside the macro expansion.
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif

namespace cyfold {

namespace {

inline uint16_t readLe16Avx512(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

// Renormalises the lanes of one 16-lane group that dropped below L. Returns false on lane word
// underflow (corrupt stream).
CYFOLD_TARGET_AVX512
inline bool ransRenorm16Avx512(
    __m512i& vS,
    __m512i& vC,
    const __m512i vE,
    __mmask16 renorm,
    const uint8_t* wordsBase,
    uint32_t maxSafeCursor,
    bool anySafe) noexcept {
    if (_mm512_mask_cmpge_epu32_mask(renorm, vC, vE) != 0u) {
        return false;
    }
    const __mmask16 safe = anySafe
        ? static_cast<__mmask16>(_mm512_mask_cmple_epu32_mask(
              renorm, vC, _mm512_set1_epi32(static_cast<int>(maxSafeCursor))))
        : static_cast<__mmask16>(0u);
    if (safe != 0u) {
        const __m512i vW = _mm512_and_si512(
            _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), safe, vC, wordsBase, 2),
            _mm512_set1_epi32(0xFFFF));
        vS = _mm512_mask_or_epi32(vS, safe, _mm512_slli_epi32(vS, 16), vW);
        vC = _mm512_mask_add_epi32(vC, safe, vC, _mm512_set1_epi32(1));
    }
    const uint32_t slow = static_cast<uint32_t>(renorm) & ~static_cast<uint32_t>(safe);
    if (slow != 0u) {
        alignas(64) uint32_t s[16];
        alignas(64) uint32_t c[16];
        _mm512_store_si512(s, vS);
        _mm512_store_si512(c, vC);
        for (uint32_t l = 0u; l < 16u; ++l) {
            if (((slow >> l) & 1u) != 0u) {
                s[l] = (s[l] << 16u) | readLe16Avx512(wordsBase + static_cast<size_t>(c[l]) * 2u);
                ++c[l];
            }
        }
        vS = _mm512_load_si512(s);
        vC = _mm512_load_si512(c);
    }
    return true;
}

// One decode step (symbol + state update) for 16 lanes; returns the renormalisation mask.
CYFOLD_TARGET_AVX512
inline __mmask16 ransDecode16Avx512(__m512i& vS, uint8_t* dst, const uint32_t* slotInfo) noexcept {
    const __m512i vMask12 = _mm512_set1_epi32(static_cast<int>(gpu::kRansProbScale - 1u));
    const __m512i vSlot = _mm512_and_si512(vS, vMask12);
    const __m512i vInfo = _mm512_i32gather_epi32(vSlot, slotInfo, 4);
    const __m512i vFreq = _mm512_and_si512(_mm512_srli_epi32(vInfo, 8), vMask12);
    const __m512i vCdf = _mm512_srli_epi32(vInfo, 20);
    vS = _mm512_add_epi32(_mm512_mullo_epi32(vFreq, _mm512_srli_epi32(vS, 12)),
                          _mm512_sub_epi32(vSlot, vCdf));
    // Low byte of each 32-bit info word is the symbol. Gather the 16 bytes into the low 128 bits and
    // store that xmm register. (Not vpmovdb-to-memory: MSVC 14.40 with /fsanitize=address emits a
    // vzeroupper between computing the zmm source and the vpmovdb store, which zeroes 12 of the 16
    // symbols. The xmm store below is immune to that and costs the same number of uops.)
    const __m512i vLaneBytes = _mm512_shuffle_epi8(
        vInfo, _mm512_set4_epi32(-1, -1, -1, 0x0C080400));         // 4 symbols in dword 0 of each lane
    const __m512i vPacked = _mm512_permutexvar_epi32(
        _mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), vLaneBytes);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm512_castsi512_si128(vPacked));
    return _mm512_cmplt_epu32_mask(vS, _mm512_set1_epi32(static_cast<int>(gpu::kRansStateLowerBound)));
}

} // namespace

CYFOLD_TARGET_AVX512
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

CYFOLD_TARGET_AVX512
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
    // LZ reconstruction is ISA-independent: share the single optimised implementation.
    return decodeFastBlockScalar(payload, output);
}

CYFOLD_TARGET_AVX512
Status decodeRans32Avx512(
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
    const uint32_t* const slotInfo = parsed.slotInfo;

    // A 32-bit gather at word index c reads bytes [2c, 2c + 4): only lanes whose cursor is
    // <= maxSafeCursor may use it; the (rare) others are refilled with an exact 16-bit scalar read.
    const size_t bytesAvail = static_cast<size_t>(encoded.data() + encoded.size() - wordsBase);
    const uint32_t maxSafeCursor =
        bytesAvail >= 4u ? static_cast<uint32_t>((bytesAvail - 4u) / 2u) : 0u;
    const bool anySafe = bytesAvail >= 4u;

    // State, cursor and end vectors live in registers for the whole stream (lanes 0-15 / 16-31).
    __m512i vS0 = _mm512_loadu_si512(parsed.initialStates);
    __m512i vS1 = _mm512_loadu_si512(parsed.initialStates + 16);
    __m512i vC0 = _mm512_loadu_si512(parsed.laneWordOffsets);
    __m512i vC1 = _mm512_loadu_si512(parsed.laneWordOffsets + 16);
    const __m512i vE0 = _mm512_add_epi32(vC0, _mm512_loadu_si512(parsed.laneWordCounts));
    const __m512i vE1 = _mm512_add_epi32(vC1, _mm512_loadu_si512(parsed.laneWordCounts + 16));


    const size_t fullRounds = n / 32u;
    for (size_t r = 0u; r < fullRounds; ++r) {
        uint8_t* const dst = out + r * 32u;
        // Both 16-lane groups are independent: issue both gathers before either renormalisation.
        const __mmask16 r0 = ransDecode16Avx512(vS0, dst, slotInfo);
        const __mmask16 r1 = ransDecode16Avx512(vS1, dst + 16u, slotInfo);
        bool ok = true;
        if (r0 != 0u) {
            ok = ransRenorm16Avx512(vS0, vC0, vE0, r0, wordsBase, maxSafeCursor, anySafe);
        }
        if (r1 != 0u) {
            ok = ransRenorm16Avx512(vS1, vC1, vE1, r1, wordsBase, maxSafeCursor, anySafe) && ok;
        }
        if (!ok) {
            return Status::error(ErrorCode::CorruptedStream, "Rans32 AVX-512 lane word underflow");
        }
    }

    // Tail (< 32 symbols) and final-state verification: scalar on spilled lane state.
    alignas(64) uint32_t states[32];
    alignas(64) uint32_t cursors[32];
    alignas(64) uint32_t ends[32];
    _mm512_store_si512(states, vS0);
    _mm512_store_si512(states + 16, vS1);
    _mm512_store_si512(cursors, vC0);
    _mm512_store_si512(cursors + 16, vC1);
    _mm512_store_si512(ends, vE0);
    _mm512_store_si512(ends + 16, vE1);

    const size_t rem = n & 31u;
    uint8_t* const tailDst = out + fullRounds * 32u;
    for (size_t l = 0u; l < rem; ++l) {
        uint32_t s = states[l];
        const uint32_t slot = s & (gpu::kRansProbScale - 1u);
        const uint32_t info = slotInfo[slot];
        tailDst[l] = static_cast<uint8_t>(info & 0xFFu);
        s = ((info >> 8u) & 0xFFFu) * (s >> gpu::kRansProbBits) + (slot - (info >> 20u));
        if (s < gpu::kRansStateLowerBound) {
            if (cursors[l] >= ends[l]) {
                return Status::error(ErrorCode::CorruptedStream, "Rans32 AVX-512 tail word underflow");
            }
            s = (s << 16u) | readLe16Avx512(wordsBase + static_cast<size_t>(cursors[l]) * 2u);
            ++cursors[l];
        }
        states[l] = s;
    }

    for (uint32_t l = 0u; l < 32u; ++l) {
        if (cursors[l] != ends[l] || states[l] != gpu::kRansStateLowerBound) {
            return Status::error(ErrorCode::CorruptedStream, "Rans32 AVX-512 final lane state/cursor mismatch");
        }
    }

    return Status::ok();
}

CYFOLD_TARGET_AVX512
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

CYFOLD_TARGET_AVX512
void byteUnshuffleAvx512(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept {
    byteUnshuffleAvx2(src, dst, size, stride);
}

} // namespace cyfold

#endif // CYFOLD_HAS_AVX512_TU
