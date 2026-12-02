#include "core/Trace.h"

#include "cyfold/codec/Rans32.h"

#include <algorithm>
#include <array>
#include <cstring>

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

void writeHeader(uint8_t* dst, const gpu::Rans32Header& h) noexcept {
    writeLe32(dst + 0u, h.symbolCount);
    writeLe32(dst + 4u, h.streamBytes);
    writeLe32(dst + 8u, h.activeSymbolCount);
    writeLe32(dst + 12u, h.flags);
}

// Deterministically normalizes symbol counts to sum == 4096, with every non-zero count >= 1 and <= 4095.
void normalizeFrequencies(
    const std::array<uint32_t, 256>& counts,
    uint32_t totalCount,
    std::array<uint16_t, 256>& outFreq) noexcept {
    outFreq.fill(0u);

    uint32_t sum = 0u;
    uint32_t activeCount = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) {
        if (counts[s] == 0u) {
            continue;
        }
        ++activeCount;
        uint64_t scaled = (static_cast<uint64_t>(counts[s]) * gpu::kRansProbScale + (totalCount / 2u)) /
                          static_cast<uint64_t>(totalCount);
        if (scaled == 0ULL) {
            scaled = 1ULL;
        }
        if (scaled > gpu::kRansProbScale - 1u) {
            scaled = gpu::kRansProbScale - 1u;
        }
        outFreq[s] = static_cast<uint16_t>(scaled);
        sum += static_cast<uint32_t>(scaled);
    }

    // Clamp if sum != 4096 using deterministic largest-bucket adjustments.
    while (sum > gpu::kRansProbScale) {
        uint32_t bestSym = 0u;
        uint32_t bestExcess = 0u;
        bool found = false;
        for (uint32_t s = 0u; s < 256u; ++s) {
            if (outFreq[s] > 1u) {
                const uint32_t f = outFreq[s];
                if (!found || f > bestExcess) {
                    bestExcess = f;
                    bestSym = s;
                    found = true;
                }
            }
        }
        if (!found) {
            break;
        }
        --outFreq[bestSym];
        --sum;
    }

    while (sum < gpu::kRansProbScale) {
        uint32_t bestSym = 0u;
        uint32_t bestCount = 0u;
        bool found = false;
        for (uint32_t s = 0u; s < 256u; ++s) {
            if (counts[s] > 0u && outFreq[s] < gpu::kRansProbScale - 1u) {
                if (!found || counts[s] > bestCount) {
                    bestCount = counts[s];
                    bestSym = s;
                    found = true;
                }
            }
        }
        if (!found) {
            break;
        }
        ++outFreq[bestSym];
        ++sum;
    }

    (void)activeCount;
}

} // namespace

Status parseRans32HeaderAndTable(
    std::span<const uint8_t> encoded,
    size_t expectedSymbolCount,
    Rans32ParsedHeader& outParsed) {
    if (encoded.size() < sizeof(gpu::Rans32Header)) {
        return Status::error(ErrorCode::TruncatedInput, "Rans32 stream shorter than header");
    }

    const uint8_t* const base = encoded.data();
    outParsed.symbolCount = readLe32(base + 0u);
    outParsed.streamBytes = readLe32(base + 4u);
    outParsed.activeSymbolCount = readLe32(base + 8u);
    outParsed.flags = readLe32(base + 12u);

    if (outParsed.symbolCount != expectedSymbolCount) {
        return Status::error(ErrorCode::OutputSizeMismatch, "Rans32 symbolCount mismatch");
    }

    if (outParsed.symbolCount == 0u) {
        return Status::ok();
    }

    if ((outParsed.flags & gpu::kRansFlagRaw) != 0u) {
        if (encoded.size() < sizeof(gpu::Rans32Header) + outParsed.symbolCount) {
            return Status::error(ErrorCode::TruncatedInput, "Rans32 raw payload truncated");
        }
        outParsed.wordsBase = base + sizeof(gpu::Rans32Header);
        return Status::ok();
    }

    if ((outParsed.flags & gpu::kRansFlagSingleSymbol) != 0u) {
        if (outParsed.activeSymbolCount != 1u || encoded.size() < sizeof(gpu::Rans32Header) + 4u) {
            return Status::error(ErrorCode::InvalidFrequencyTable, "Invalid Rans32 single-symbol table");
        }
        const uint32_t entry = readLe32(base + sizeof(gpu::Rans32Header));
        const uint32_t sym = entry & 0xFFu;
        const uint32_t freq = entry >> 8u;
        if (freq != gpu::kRansProbScale) {
            return Status::error(ErrorCode::InvalidFrequencyTable, "Single-symbol freq != 4096");
        }
        outParsed.singleSymbol = static_cast<uint8_t>(sym);
        return Status::ok();
    }

    if (outParsed.activeSymbolCount < 2u || outParsed.activeSymbolCount > 256u) {
        return Status::error(ErrorCode::InvalidFrequencyTable, "Rans32 activeSymbolCount out of [2, 256]");
    }

    const size_t tableOffset = sizeof(gpu::Rans32Header);
    const size_t tableBytes = static_cast<size_t>(outParsed.activeSymbolCount) * 4u;
    const size_t statesOffset = tableOffset + tableBytes;
    const size_t statesBytes = gpu::kRansLanes * 4u;
    const size_t countsOffset = statesOffset + statesBytes;
    const size_t countsBytes = gpu::kRansLanes * 2u;
    const size_t wordsOffset = countsOffset + countsBytes;

    if (wordsOffset > encoded.size() || outParsed.streamBytes > encoded.size() - wordsOffset) {
        return Status::error(ErrorCode::TruncatedInput, "Rans32 stream truncated");
    }
    if ((outParsed.streamBytes & 1u) != 0u) {
        return Status::error(ErrorCode::CorruptedStream, "Rans32 streamBytes must be even");
    }

    uint32_t cdf = 0u;
    int32_t prevSym = -1;
    for (uint32_t i = 0u; i < outParsed.activeSymbolCount; ++i) {
        const uint32_t entry = readLe32(base + tableOffset + static_cast<size_t>(i) * 4u);
        const uint32_t sym = entry & 0xFFu;
        const uint32_t freq = entry >> 8u;
        if (static_cast<int32_t>(sym) <= prevSym) {
            return Status::error(ErrorCode::InvalidFrequencyTable, "Rans32 symbol table not strictly sorted");
        }
        if (freq == 0u || freq >= gpu::kRansProbScale || cdf + freq > gpu::kRansProbScale) {
            return Status::error(ErrorCode::InvalidFrequencyTable, "Rans32 invalid symbol frequency");
        }
        const uint32_t packed = sym | (freq << 8u) | (cdf << 20u);
        for (uint32_t slot = cdf; slot < cdf + freq; ++slot) {
            outParsed.slotInfo[slot] = packed;
        }
        cdf += freq;
        prevSym = static_cast<int32_t>(sym);
    }

    if (cdf != gpu::kRansProbScale) {
        return Status::error(ErrorCode::InvalidFrequencyTable, "Rans32 frequency sum != 4096");
    }

    uint32_t totalWords = 0u;
    for (uint32_t lane = 0u; lane < gpu::kRansLanes; ++lane) {
        outParsed.initialStates[lane] = readLe32(base + statesOffset + static_cast<size_t>(lane) * 4u);
        if (outParsed.initialStates[lane] < gpu::kRansStateLowerBound) {
            return Status::error(ErrorCode::CorruptedStream, "Rans32 initial state below lower bound");
        }
        const uint32_t wcount = readLe16(base + countsOffset + static_cast<size_t>(lane) * 2u);
        outParsed.laneWordOffsets[lane] = totalWords;
        outParsed.laneWordCounts[lane] = wcount;
        totalWords += wcount;
    }

    if (static_cast<uint64_t>(totalWords) * 2ULL != static_cast<uint64_t>(outParsed.streamBytes)) {
        return Status::error(ErrorCode::CorruptedStream, "Rans32 lane word counts != streamBytes");
    }

    outParsed.wordsBase = base + wordsOffset;
    return Status::ok();
}

Status encodeRans32(
    std::span<const uint8_t> symbols,
    std::vector<uint8_t>& outStream) {
    CYFOLD_TRACE_SCOPE("CyFold.Rans32.Encode");
    const uint32_t n = static_cast<uint32_t>(symbols.size());
    if (n == 0u) {
        outStream.resize(sizeof(gpu::Rans32Header));
        writeHeader(outStream.data(), gpu::Rans32Header{0u, 0u, 0u, 0u});
        return Status::ok();
    }

    std::array<uint32_t, 256> counts{};
    for (uint8_t s : symbols) {
        ++counts[s];
    }

    uint32_t uniqueCount = 0u;
    uint8_t lastUniqueSym = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) {
        if (counts[s] > 0u) {
            ++uniqueCount;
            lastUniqueSym = static_cast<uint8_t>(s);
        }
    }

    // Special case: constant symbol stream (20 bytes total!)
    if (uniqueCount == 1u) {
        outStream.resize(sizeof(gpu::Rans32Header) + 4u);
        writeHeader(outStream.data(),
                    gpu::Rans32Header{n, 0u, 1u, gpu::kRansFlagSingleSymbol});
        writeLe32(outStream.data() + sizeof(gpu::Rans32Header),
                  static_cast<uint32_t>(lastUniqueSym) | (gpu::kRansProbScale << 8u));
        return Status::ok();
    }

    // Very small streams cannot beat the 32-lane state header overhead -> emit raw fallback.
    auto emitRaw = [&]() {
        outStream.resize(sizeof(gpu::Rans32Header) + n);
        writeHeader(outStream.data(), gpu::Rans32Header{n, n, 0u, gpu::kRansFlagRaw});
        std::memcpy(outStream.data() + sizeof(gpu::Rans32Header), symbols.data(), n);
    };

    if (n < 256u) {
        emitRaw();
        return Status::ok();
    }

    std::array<uint16_t, 256> freq{};
    normalizeFrequencies(counts, n, freq);

    std::array<uint16_t, 256> cdf{};
    uint32_t runningCdf = 0u;
    std::vector<uint32_t> activeEntries;
    activeEntries.reserve(uniqueCount);
    for (uint32_t s = 0u; s < 256u; ++s) {
        if (freq[s] > 0u) {
            cdf[s] = static_cast<uint16_t>(runningCdf);
            runningCdf += freq[s];
            activeEntries.push_back(s | (static_cast<uint32_t>(freq[s]) << 8u));
        }
    }

    std::array<uint32_t, gpu::kRansLanes> states{};
    states.fill(gpu::kRansStateLowerBound);
    std::array<std::vector<uint16_t>, gpu::kRansLanes> laneWords{};
    for (uint32_t l = 0u; l < gpu::kRansLanes; ++l) {
        laneWords[l].reserve(n / 64u + 8u);
    }

    // Encode each lane independently in reverse symbol order.
    for (uint32_t lane = 0u; lane < gpu::kRansLanes; ++lane) {
        if (lane >= n) {
            continue;
        }
        const uint32_t countInLane = ((n - 1u - lane) / gpu::kRansLanes) + 1u;
        uint32_t state = gpu::kRansStateLowerBound;
        auto& words = laneWords[lane];

        for (uint32_t k = countInLane; k > 0u; --k) {
            const uint32_t idx = (k - 1u) * gpu::kRansLanes + lane;
            const uint8_t sym = symbols[idx];
            const uint32_t f = freq[sym];
            const uint32_t c = cdf[sym];
            // xMax = ((L >> 12) << 16) * f = (16 << 16) * f = 1048576 * f (< 2^32 for f <= 4095)
            const uint32_t xMax = ((gpu::kRansStateLowerBound >> gpu::kRansProbBits) << 16u) * f;
            while (state >= xMax) {
                words.push_back(static_cast<uint16_t>(state & 0xFFFFu));
                state >>= 16u;
            }
            state = ((state / f) << gpu::kRansProbBits) + (state % f) + c;
        }

        states[lane] = state;
        std::reverse(words.begin(), words.end());
    }

    uint32_t totalWords = 0u;
    for (uint32_t lane = 0u; lane < gpu::kRansLanes; ++lane) {
        if (laneWords[lane].size() > 65535u) {
            emitRaw();
            return Status::ok();
        }
        totalWords += static_cast<uint32_t>(laneWords[lane].size());
    }

    const size_t tableBytes = activeEntries.size() * 4u;
    const size_t statesBytes = gpu::kRansLanes * 4u;
    const size_t countsBytes = gpu::kRansLanes * 2u;
    const size_t streamBytes = static_cast<size_t>(totalWords) * 2u;
    const size_t totalEncodedBytes =
        sizeof(gpu::Rans32Header) + tableBytes + statesBytes + countsBytes + streamBytes;

    // Zero-expansion fallback to raw sub-stream.
    if (totalEncodedBytes >= sizeof(gpu::Rans32Header) + n) {
        emitRaw();
        return Status::ok();
    }

    outStream.resize(totalEncodedBytes);
    uint8_t* dst = outStream.data();
    writeHeader(dst, gpu::Rans32Header{
                         n,
                         static_cast<uint32_t>(streamBytes),
                         static_cast<uint32_t>(activeEntries.size()),
                         0u});

    size_t cursor = sizeof(gpu::Rans32Header);
    for (uint32_t e : activeEntries) {
        writeLe32(dst + cursor, e);
        cursor += 4u;
    }
    for (uint32_t lane = 0u; lane < gpu::kRansLanes; ++lane) {
        writeLe32(dst + cursor, states[lane]);
        cursor += 4u;
    }
    for (uint32_t lane = 0u; lane < gpu::kRansLanes; ++lane) {
        writeLe16(dst + cursor, static_cast<uint16_t>(laneWords[lane].size()));
        cursor += 2u;
    }
    for (uint32_t lane = 0u; lane < gpu::kRansLanes; ++lane) {
        for (uint16_t w : laneWords[lane]) {
            writeLe16(dst + cursor, w);
            cursor += 2u;
        }
    }

    return Status::ok();
}

Status decodeRans32(
    std::span<const uint8_t> encoded,
    std::span<uint8_t> output) {
    CYFOLD_TRACE_SCOPE("CyFold.Rans32.Decode");
    switch (activeSimdBackend()) {
#if defined(CYFOLD_HAS_AVX512_TU)
        case SimdBackend::Avx512:
            // Bit-identical output either way; pick the faster gather width for this CPU.
            if (detectCpuFeatures().slowGather512) {
                return decodeRans32Avx2(encoded, output);
            }
            return decodeRans32Avx512(encoded, output);
#endif
#if defined(CYFOLD_HAS_AVX2_TU)
        case SimdBackend::Avx2:
            return decodeRans32Avx2(encoded, output);
#endif
#if defined(CYFOLD_HAS_NEON_TU)
        case SimdBackend::Neon:
            // Without gathers the NEON kernel does the same scalar lookups plus lane shuffles; the
            // branch-free scalar decoder measured faster on Cortex-class cores (Quest 3: 0.38 vs
            // 0.34 GB/s on code, 1.41 vs 1.29 GB/s on text). Output is bit-identical.
            return decodeRans32Scalar(encoded, output);
#endif
        default:
            return decodeRans32Scalar(encoded, output);
    }
}

} // namespace cyfold
