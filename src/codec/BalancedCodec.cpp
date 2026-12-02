#include "core/Trace.h"

#include "cyfold/codec/BalancedCodec.h"

#include "../core/FixedMath.h"
#include "../core/Scratch.h"
#include "LzCopy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "cyfold/codec/Rans32.h"
#include "cyfold/core/Cpu.h"
#include "cyfold/core/Types.h"
#include "cyfold/shared/GpuFrameDesc.h"

namespace cyfold {

namespace {

inline uint32_t readLe32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline void writeLe32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline size_t alignUp4(size_t n) noexcept {
    return (n + 3u) & ~size_t{3u};
}

inline uint32_t hash3(const uint8_t* p, uint32_t bits) noexcept {
    const uint32_t v = static_cast<uint32_t>(p[0]) |
                       (static_cast<uint32_t>(p[1]) << 8u) |
                       (static_cast<uint32_t>(p[2]) << 16u);
    return (v * 2654435761u) >> (32u - bits);
}

inline uint32_t matchLength(const uint8_t* src, uint32_t pos, uint32_t cand, uint32_t n) noexcept {
    const uint32_t maxLen = n - pos;
    uint32_t len = 0u;
    while (len + 4u <= maxLen && readLe32(src + cand + len) == readLe32(src + pos + len)) {
        len += 4u;
    }
    while (len < maxLen && src[cand + len] == src[pos + len]) {
        ++len;
    }
    return len;
}

// Same as matchLength but never scans past `cap` bytes (bounds the optimal parser's work on long runs).
inline uint32_t matchLengthCapped(const uint8_t* src, uint32_t pos, uint32_t cand, uint32_t n, uint32_t cap) noexcept {
    const uint32_t maxLen = std::min<uint32_t>(n - pos, cap);
    uint32_t len = 0u;
    while (len + 4u <= maxLen && readLe32(src + cand + len) == readLe32(src + pos + len)) {
        len += 4u;
    }
    while (len < maxLen && src[cand + len] == src[pos + len]) {
        ++len;
    }
    return len;
}

// Optimal parser: matches at least this long are taken greedily and the covered positions are skipped,
// which keeps the DP linear on long runs (zeros, repeated records) instead of O(n^2).
inline constexpr uint32_t kOptNiceLen = 256u;
inline constexpr uint32_t kOptScanCap = 1024u;

struct Sequence {
    uint32_t litStart = 0u;
    uint32_t litLen = 0u;
    uint32_t matchLen = 0u;
    uint32_t offset = 0u;
};

struct RepState {
    uint32_t r[3] = {1u, 4u, 8u};
};

// LZ window / extension parameters of a layout.
//  * classic : 64 KiB window, 16-bit extensions (litLen 255 + u16, matchLen 258 + u16, offset u16);
//  * parallel: whole-block window up to 2^24 - 1, 24-bit extensions (same codes, u24 payloads).
struct LzWindow {
    uint32_t maxOffset = 65535u;
    uint32_t hashBits = 14u;
    bool wide = false;
};

inline void appendExtra(std::vector<uint8_t>& extraBytes, uint32_t v, bool wide) {
    extraBytes.push_back(static_cast<uint8_t>(v & 0xFFu));
    extraBytes.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    if (wide) {
        extraBytes.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    }
}

// Returns offsetCode in [0..255] and updates rep state identically to decoder.
uint8_t encodeOffsetWithRep(uint32_t offset, RepState& rep, std::vector<uint8_t>& extraBytes, bool wide) {
    if (offset == rep.r[0]) {
        return 0u;
    }
    if (offset == rep.r[1]) {
        std::swap(rep.r[0], rep.r[1]);
        return 1u;
    }
    if (offset == rep.r[2]) {
        const uint32_t v = rep.r[2];
        rep.r[2] = rep.r[1];
        rep.r[1] = rep.r[0];
        rep.r[0] = v;
        return 2u;
    }

    rep.r[2] = rep.r[1];
    rep.r[1] = rep.r[0];
    rep.r[0] = offset;

    if (offset <= 192u) {
        return static_cast<uint8_t>(offset + 2u); // 3..194
    }
    if (offset <= 15552u) {
        const uint32_t adj = offset - 193u;
        extraBytes.push_back(static_cast<uint8_t>(adj & 0xFFu));
        return static_cast<uint8_t>(195u + (adj >> 8u)); // 195..254
    }
    appendExtra(extraBytes, offset, wide);
    return 255u;
}

uint8_t classifyOffsetCode(uint32_t offset, const RepState& rep) noexcept {
    if (offset == rep.r[0]) return 0u;
    if (offset == rep.r[1]) return 1u;
    if (offset == rep.r[2]) return 2u;
    if (offset <= 192u) return static_cast<uint8_t>(offset + 2u);
    if (offset <= 15552u) return static_cast<uint8_t>(195u + ((offset - 193u) >> 8u));
    return 255u;
}

RepState nextRepState(uint32_t offset, RepState rep) noexcept {
    if (offset == rep.r[0]) {
        return rep;
    }
    if (offset == rep.r[1]) {
        std::swap(rep.r[0], rep.r[1]);
        return rep;
    }
    if (offset == rep.r[2]) {
        const uint32_t v = rep.r[2];
        rep.r[2] = rep.r[1];
        rep.r[1] = rep.r[0];
        rep.r[0] = v;
        return rep;
    }
    rep.r[2] = rep.r[1];
    rep.r[1] = rep.r[0];
    rep.r[0] = offset;
    return rep;
}

struct EntropyCostModel {
    std::array<uint32_t, 256> litCost{};       // fixed-point 1/256 bits
    std::array<uint32_t, 256> litLenCost{};
    std::array<uint32_t, 256> matchLenCost{};
    std::array<uint32_t, 256> offsetCodeCost{};

    uint32_t wideExtraBits = 16u; // extension payload bits (24 in the parallel layout)

    void initStatic() noexcept {
        litCost.fill(7u * 256u);
        for (uint32_t i = 0u; i < 256u; ++i) {
            litLenCost[i] = (i == 0u ? 2u : (i < 16u ? 5u : 8u)) * 256u;
            matchLenCost[i] = (i < 16u ? 4u : (i < 64u ? 6u : 8u)) * 256u;
            if (i == 0u) {
                offsetCodeCost[i] = 2u * 256u;
            } else if (i <= 2u) {
                offsetCodeCost[i] = 3u * 256u;
            } else if (i <= 194u) {
                offsetCodeCost[i] = 7u * 256u;
            } else if (i <= 254u) {
                offsetCodeCost[i] = 15u * 256u; // 7 bits code + 8 bits extra
            } else {
                offsetCodeCost[i] = (7u + wideExtraBits) * 256u; // 7 bits code + 16 (24) bits extra
            }
        }
    }

    void fitFromStreams(
        std::span<const uint8_t> literals,
        std::span<const uint8_t> litLenCodes,
        std::span<const uint8_t> matchLenCodes,
        std::span<const uint8_t> offsetCodes) noexcept {
        auto fitOne = [](std::span<const uint8_t> data, std::array<uint32_t, 256>& dst, uint32_t defaultBits) {
            if (data.empty()) {
                dst.fill(defaultBits * 256u);
                return;
            }
            std::array<uint32_t, 256> hist{};
            for (uint8_t b : data) {
                ++hist[b];
            }
            // cost = -log2((h + 0.5) / (N + 16)) in Q8, computed with integers only so that the
            // optimal parser makes identical decisions on every platform / libm.
            const uint32_t logTotal = detail::log2Q8(2ULL * data.size() + 32ULL);
            for (uint32_t s = 0u; s < 256u; ++s) {
                const uint32_t logCount = detail::log2Q8(2ULL * hist[s] + 1ULL);
                const uint32_t bitsQ8 = logTotal > logCount ? logTotal - logCount : 0u;
                dst[s] = std::clamp<uint32_t>(bitsQ8, 64u, 12u * 256u);
            }
        };

        fitOne(literals, litCost, 7u);
        fitOne(litLenCodes, litLenCost, 5u);
        fitOne(matchLenCodes, matchLenCost, 5u);
        fitOne(offsetCodes, offsetCodeCost, 7u);

        // Add raw extra-byte cost directly into offsetCodeCost for DP simplicity.
        for (uint32_t i = 195u; i <= 254u; ++i) {
            offsetCodeCost[i] += 8u * 256u;
        }
        offsetCodeCost[255] += wideExtraBits * 256u;
    }

    [[nodiscard]] uint32_t matchCost(uint32_t len, uint32_t off, const RepState& rep) const noexcept {
        const uint8_t mlCode = static_cast<uint8_t>(std::min<uint32_t>(len - 3u, 255u));
        const uint32_t mlExtra = (mlCode == 255u) ? (wideExtraBits * 256u) : 0u;
        const uint8_t oc = classifyOffsetCode(off, rep);
        // Amortized litLenCode == 0 cost included lightly
        return matchLenCost[mlCode] + mlExtra + offsetCodeCost[oc] + (litLenCost[0] >> 1u);
    }
};

void buildSequencesToStreams(
    const uint8_t* src,
    uint32_t n,
    const std::vector<Sequence>& seqs,
    uint32_t trailingLitStart,
    std::vector<uint8_t>& literals,
    std::vector<uint8_t>& litLenCodes,
    std::vector<uint8_t>& matchLenCodes,
    std::vector<uint8_t>& offsetCodes,
    std::vector<uint8_t>& extraBytes,
    uint32_t& outTrailingLitLen,
    bool wide) {
    literals.clear();
    litLenCodes.clear();
    matchLenCodes.clear();
    offsetCodes.clear();
    extraBytes.clear();

    litLenCodes.reserve(seqs.size());
    matchLenCodes.reserve(seqs.size());
    offsetCodes.reserve(seqs.size());

    RepState rep{};
    for (const auto& s : seqs) {
        if (s.litLen > 0u) {
            literals.insert(literals.end(), src + s.litStart, src + s.litStart + s.litLen);
        }

        if (s.litLen < 255u) {
            litLenCodes.push_back(static_cast<uint8_t>(s.litLen));
        } else {
            litLenCodes.push_back(255u);
            appendExtra(extraBytes, s.litLen - 255u, wide);
        }

        const uint32_t mlAdj = s.matchLen - 3u;
        if (mlAdj < 255u) {
            matchLenCodes.push_back(static_cast<uint8_t>(mlAdj));
        } else {
            matchLenCodes.push_back(255u);
            appendExtra(extraBytes, mlAdj - 255u, wide);
        }

        offsetCodes.push_back(encodeOffsetWithRep(s.offset, rep, extraBytes, wide));
    }

    outTrailingLitLen = n - trailingLitStart;
    if (outTrailingLitLen > 0u) {
        literals.insert(literals.end(), src + trailingLitStart, src + n);
    }
}

void parseFastHash(
    const uint8_t* src,
    uint32_t n,
    uint8_t level,
    const LzWindow& win,
    std::vector<Sequence>& seqs,
    uint32_t& outAnchor) {
    const uint32_t kHashBits = win.hashBits;
    const uint32_t kHashSize = 1u << kHashBits;
    // Positions are < n - 3 <= 2^18: never equal to kInvalid (classic blocks: same parse as 16-bit slots).
    constexpr uint32_t kInvalid = 0xFFFFFFFFu;

    std::vector<uint32_t> head(kHashSize, kInvalid);
    RepState rep{};

    uint32_t anchor = 0u;
    uint32_t pos = 0u;
    const uint32_t limit = (n >= 4u) ? (n - 3u) : 0u;
    const uint32_t skipShift = (level == 1u) ? 5u : 8u;

    while (pos < limit) {
        uint32_t bestLen = 0u;
        uint32_t bestOff = 0u;

        // Check repeat offsets first.
        for (uint32_t ri = 0u; ri < 3u; ++ri) {
            const uint32_t off = rep.r[ri];
            if (off > 0u && off <= pos) {
                const uint32_t len = matchLength(src, pos, pos - off, n);
                if (len >= 3u && len > bestLen) {
                    bestLen = len;
                    bestOff = off;
                }
            }
        }

        const uint32_t h = hash3(src + pos, kHashBits);
        const uint32_t cand = head[h];
        head[h] = pos;

        if (cand != kInvalid && cand < pos) {
            const uint32_t off = pos - cand;
            if (off <= win.maxOffset) {
                const uint32_t len = matchLength(src, pos, cand, n);
                const uint32_t minUseful = (off > 192u) ? 4u : 3u;
                if (len >= minUseful && len > bestLen + (bestOff == rep.r[0] ? 1u : 0u)) {
                    bestLen = len;
                    bestOff = off;
                }
            }
        }

        if (bestLen < 3u) {
            pos += 1u + ((pos - anchor) >> skipShift);
            continue;
        }

        seqs.push_back(Sequence{anchor, pos - anchor, bestLen, bestOff});
        rep = nextRepState(bestOff, rep);

        const uint32_t nextPos = pos + bestLen;
        if (level >= 2u && nextPos < limit) {
            const uint32_t endU = std::min<uint32_t>(nextPos, limit);
            const uint32_t stepU = (level >= 3u) ? 1u : 2u;
            for (uint32_t u = pos + 1u; u < endU; u += stepU) {
                head[hash3(src + u, kHashBits)] = u;
            }
        }
        pos = nextPos;
        anchor = pos;
    }

    outAnchor = anchor;
}

struct HashChain {
    static constexpr uint32_t kInvalid = 0xFFFFFFFFu;

    uint32_t hashBits = 14u;
    std::vector<uint32_t> head;
    std::vector<uint32_t> prev;

    void init(uint32_t n, uint32_t bits) {
        hashBits = bits;
        head.assign(size_t{1u} << bits, kInvalid);
        prev.assign(n, kInvalid);
    }

    void insert(const uint8_t* src, uint32_t pos) noexcept {
        const uint32_t h = hash3(src + pos, hashBits);
        prev[pos] = head[h];
        head[h] = pos;
    }
};

void parseLazyHashChain(
    const uint8_t* src,
    uint32_t n,
    uint8_t level,
    const LzWindow& win,
    std::vector<Sequence>& seqs,
    uint32_t& outAnchor) {
    HashChain chain;
    chain.init(n, win.hashBits);

    const uint32_t maxDepth = (level <= 4u) ? 8u : (level == 5u ? 20u : 48u);
    RepState rep{};

    uint32_t anchor = 0u;
    uint32_t pos = 0u;
    const uint32_t limit = (n >= 4u) ? (n - 3u) : 0u;

    auto findBest = [&](uint32_t p, const RepState& rState, uint32_t& outLen, uint32_t& outOff) {
        outLen = 0u;
        outOff = 0u;
        int32_t bestGain = 0;

        auto scoreMatch = [&](uint32_t len, uint32_t off) -> int32_t {
            int32_t bits = static_cast<int32_t>(len) * 7;
            if (off == rState.r[0]) {
                bits -= 2;
            } else if (off == rState.r[1] || off == rState.r[2]) {
                bits -= 4;
            } else if (off <= 192u) {
                bits -= 10;
            } else if (off <= 15552u) {
                bits -= 17;
            } else if (off <= 65535u) {
                bits -= 25;
            } else {
                bits -= 33; // parallel layout only: 24-bit offset
            }
            return bits;
        };

        for (uint32_t ri = 0u; ri < 3u; ++ri) {
            const uint32_t off = rState.r[ri];
            if (off > 0u && off <= p) {
                const uint32_t len = matchLength(src, p, p - off, n);
                if (len >= 3u) {
                    const int32_t g = scoreMatch(len, off);
                    if (g > bestGain) {
                        bestGain = g;
                        outLen = len;
                        outOff = off;
                    }
                }
            }
        }

        uint32_t cand = chain.head[hash3(src + p, chain.hashBits)];
        uint32_t depth = 0u;
        while (cand != HashChain::kInvalid && depth < maxDepth) {
            if (cand < p) {
                const uint32_t off = p - cand;
                if (off <= win.maxOffset) {
                    const uint32_t len = matchLength(src, p, cand, n);
                    if (len >= 3u) {
                        const int32_t g = scoreMatch(len, off);
                        if (g > bestGain) {
                            bestGain = g;
                            outLen = len;
                            outOff = off;
                            if (len >= 128u) {
                                break;
                            }
                        }
                    }
                }
            }
            cand = chain.prev[cand];
            ++depth;
        }
    };

    while (pos < limit) {
        uint32_t curLen = 0u;
        uint32_t curOff = 0u;
        findBest(pos, rep, curLen, curOff);
        chain.insert(src, pos);

        if (curLen < 3u) {
            ++pos;
            continue;
        }

        // Lazy evaluation at pos + 1
        if (pos + 1u < limit && curLen < 64u) {
            uint32_t nextLen = 0u;
            uint32_t nextOff = 0u;
            findBest(pos + 1u, rep, nextLen, nextOff);
            const bool nextIsBetter =
                (nextLen >= curLen + 2u) ||
                (nextLen == curLen + 1u && (nextOff == rep.r[0] || nextOff < curOff / 4u));
            if (nextIsBetter) {
                ++pos;
                continue;
            }
        }

        seqs.push_back(Sequence{anchor, pos - anchor, curLen, curOff});
        rep = nextRepState(curOff, rep);

        const uint32_t nextPos = pos + curLen;
        const uint32_t endU = std::min<uint32_t>(nextPos, limit);
        for (uint32_t u = pos + 1u; u < endU; ++u) {
            chain.insert(src, u);
        }
        pos = nextPos;
        anchor = pos;
    }

    outAnchor = anchor;
}

void parseOptimalDp(
    const uint8_t* src,
    uint32_t n,
    uint8_t level,
    const LzWindow& win,
    std::vector<Sequence>& seqs,
    uint32_t& outAnchor) {
    if (n < 4u) {
        outAnchor = 0u;
        return;
    }

    // Estimate empirical entropy cost model via a fast Lazy pass for levels 8..9.
    EntropyCostModel model{};
    model.wideExtraBits = win.wide ? 24u : 16u;
    if (level >= 8u) {
        std::vector<Sequence> seedSeqs;
        uint32_t seedAnchor = 0u;
        parseLazyHashChain(src, n, 5u, win, seedSeqs, seedAnchor);

        std::vector<uint8_t> sLits, sLL, sML, sOff, sExtra;
        uint32_t sTrail = 0u;
        buildSequencesToStreams(src, n, seedSeqs, seedAnchor, sLits, sLL, sML, sOff, sExtra, sTrail, win.wide);
        model.fitFromStreams(sLits, sLL, sML, sOff);
    } else {
        model.initStatic();
    }

    HashChain chain;
    chain.init(n, win.hashBits);

    const uint32_t maxDepth = (level == 7u) ? 48u : (level == 8u ? 96u : 192u);
    const uint32_t limit = n - 3u;

    struct DpNode {
        uint32_t cost = (std::numeric_limits<uint32_t>::max)();
        uint32_t prevPos = 0u;
        uint32_t matchOff = 0u; // 0 = literal
        RepState rep{};
    };

    std::vector<DpNode> dp(n + 1u);
    dp[0].cost = 0u;
    dp[0].rep = RepState{};

    for (uint32_t pos = 0u; pos < n; ++pos) {
        const uint32_t baseCost = dp[pos].cost;
        if (baseCost == (std::numeric_limits<uint32_t>::max)()) {
            if (pos < limit) {
                chain.insert(src, pos);
            }
            continue;
        }
        const RepState curRep = dp[pos].rep;

        // 1. Literal transition: pos -> pos + 1
        const uint32_t litEdgeCost = baseCost + model.litCost[src[pos]];
        if (litEdgeCost < dp[pos + 1u].cost) {
            dp[pos + 1u].cost = litEdgeCost;
            dp[pos + 1u].prevPos = pos;
            dp[pos + 1u].matchOff = 0u;
            dp[pos + 1u].rep = curRep;
        }

        if (pos >= limit) {
            continue;
        }

        auto relaxMatch = [&](uint32_t len, uint32_t off) {
            const uint32_t edgeCost = baseCost + model.matchCost(len, off, curRep);
            DpNode& dst = dp[pos + len];
            if (edgeCost < dst.cost) {
                dst.cost = edgeCost;
                dst.prevPos = pos;
                dst.matchOff = off;
                dst.rep = nextRepState(off, curRep);
            }
        };

        uint32_t bestLenFound = 0u;

        // 2. Check repeat offsets (rep0, rep1, rep2)
        for (uint32_t ri = 0u; ri < 3u; ++ri) {
            const uint32_t off = curRep.r[ri];
            if (off > 0u && off <= pos) {
                const uint32_t len = matchLengthCapped(src, pos, pos - off, n, kOptScanCap);
                if (len >= 3u) {
                    const uint32_t capped = len;
                    if (capped > bestLenFound) {
                        bestLenFound = capped;
                    }
                    // Relax full length plus key prefixes so optimal parser can align with better downstream matches
                    relaxMatch(len, off);
                    if (len > 4u) {
                        const uint32_t maxPrefix = std::min<uint32_t>(len - 1u, 16u);
                        for (uint32_t pl = 3u; pl <= maxPrefix; ++pl) {
                            relaxMatch(pl, off);
                        }
                    }
                }
            }
        }

        // 3. Walk hash chain for strictly improving lengths (and short-offset alternatives)
        uint32_t cand = chain.head[hash3(src + pos, chain.hashBits)];
        uint32_t depth = 0u;
        uint32_t longestChainLen = 2u;
        while (cand != HashChain::kInvalid && depth < maxDepth) {
            if (cand < pos) {
                const uint32_t off = pos - cand;
                if (off <= win.maxOffset) {
                    const uint32_t len = matchLengthCapped(src, pos, cand, n, kOptScanCap);
                    if (len > longestChainLen) {
                        const uint32_t startL = std::max<uint32_t>(3u, longestChainLen + 1u);
                        const uint32_t prefixLimit = std::min<uint32_t>(len, 24u);
                        for (uint32_t pl = startL; pl <= prefixLimit; ++pl) {
                            relaxMatch(pl, off);
                        }
                        if (len > prefixLimit) {
                            relaxMatch(len, off);
                        }
                        longestChainLen = len;
                        if (len >= 256u) {
                            break;
                        }
                    }
                }
            }
            cand = chain.prev[cand];
            ++depth;
        }

        chain.insert(src, pos);

        // Long-match skip: the long match edge has been relaxed above; positions it covers are only
        // indexed (not expanded), so the DP stays O(n) on long runs.
        const uint32_t longest = std::max(bestLenFound, longestChainLen);
        if (longest >= kOptNiceLen) {
            const uint32_t skipEnd = pos + longest;
            for (uint32_t q = pos + 1u; q < skipEnd; ++q) {
                if (q < limit) {
                    chain.insert(src, q);
                }
            }
            pos = skipEnd - 1u;
        }
    }

    // Reconstruct optimal path backwards from n -> 0.
    struct Step {
        uint32_t pos;
        uint32_t len;
        uint32_t off;
    };
    std::vector<Step> steps;
    steps.reserve(n / 4u + 16u);
    uint32_t cursor = n;
    while (cursor > 0u) {
        const DpNode& node = dp[cursor];
        const uint32_t prev = node.prevPos;
        if (node.matchOff > 0u) {
            steps.push_back(Step{prev, cursor - prev, node.matchOff});
        }
        cursor = prev;
    }
    std::reverse(steps.begin(), steps.end());

    uint32_t anchor = 0u;
    for (const auto& st : steps) {
        seqs.push_back(Sequence{anchor, st.pos - anchor, st.len, st.off});
        anchor = st.pos + st.len;
    }
    outAnchor = anchor;
}

} // namespace

namespace {

Status encodeBalancedImpl(
    std::span<const uint8_t> input,
    uint8_t level,
    const LzWindow& win,
    std::vector<uint8_t>& outPayload) {
    const uint32_t n = static_cast<uint32_t>(input.size());
    const uint8_t* const src = input.data();

    std::vector<Sequence> seqs;
    seqs.reserve(n / 8u + 16u);
    uint32_t anchor = 0u;

    if (level <= 3u) {
        parseFastHash(src, n, level, win, seqs, anchor);
    } else if (level <= 6u) {
        parseLazyHashChain(src, n, level, win, seqs, anchor);
    } else {
        parseOptimalDp(src, n, level, win, seqs, anchor);
    }

    std::vector<uint8_t> literals;
    std::vector<uint8_t> litLenCodes;
    std::vector<uint8_t> matchLenCodes;
    std::vector<uint8_t> offsetCodes;
    std::vector<uint8_t> extraBytes;
    uint32_t trailingLitLen = 0u;

    buildSequencesToStreams(
        src, n, seqs, anchor,
        literals, litLenCodes, matchLenCodes, offsetCodes, extraBytes, trailingLitLen, win.wide);

    std::vector<uint8_t> rLiterals, rLitLen, rMatchLen, rOffset;
    Status st = encodeRans32(literals, rLiterals);
    if (!st.isOk()) return st;
    st = encodeRans32(litLenCodes, rLitLen);
    if (!st.isOk()) return st;
    st = encodeRans32(matchLenCodes, rMatchLen);
    if (!st.isOk()) return st;
    st = encodeRans32(offsetCodes, rOffset);
    if (!st.isOk()) return st;

    const size_t offLit = sizeof(gpu::BalancedBlockHeader);
    const size_t offLL = offLit + alignUp4(rLiterals.size());
    const size_t offML = offLL + alignUp4(rLitLen.size());
    const size_t offOC = offML + alignUp4(rMatchLen.size());
    const size_t offExtra = offOC + alignUp4(rOffset.size());
    const size_t totalBytes = offExtra + extraBytes.size();

    outPayload.assign(totalBytes, 0u);
    uint8_t* dst = outPayload.data();

    writeLe32(dst + 0u, static_cast<uint32_t>(seqs.size()));
    writeLe32(dst + 4u, static_cast<uint32_t>(literals.size()));
    writeLe32(dst + 8u, trailingLitLen);
    writeLe32(dst + 12u, static_cast<uint32_t>(extraBytes.size()));

    writeLe32(dst + 16u, static_cast<uint32_t>(offLit));
    writeLe32(dst + 20u, static_cast<uint32_t>(rLiterals.size()));
    writeLe32(dst + 24u, static_cast<uint32_t>(offLL));
    writeLe32(dst + 28u, static_cast<uint32_t>(rLitLen.size()));

    writeLe32(dst + 32u, static_cast<uint32_t>(offML));
    writeLe32(dst + 36u, static_cast<uint32_t>(rMatchLen.size()));
    writeLe32(dst + 40u, static_cast<uint32_t>(offOC));
    writeLe32(dst + 44u, static_cast<uint32_t>(rOffset.size()));

    if (!rLiterals.empty()) std::memcpy(dst + offLit, rLiterals.data(), rLiterals.size());
    if (!rLitLen.empty()) std::memcpy(dst + offLL, rLitLen.data(), rLitLen.size());
    if (!rMatchLen.empty()) std::memcpy(dst + offML, rMatchLen.data(), rMatchLen.size());
    if (!rOffset.empty()) std::memcpy(dst + offOC, rOffset.data(), rOffset.size());
    if (!extraBytes.empty()) std::memcpy(dst + offExtra, extraBytes.data(), extraBytes.size());

    return Status::ok();
}

template <bool kWide>
Status decodeBalancedImpl(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output) {
    if (payload.size() < sizeof(gpu::BalancedBlockHeader)) {
        return Status::error(ErrorCode::TruncatedInput, "Balanced block shorter than header");
    }

    const uint8_t* const base = payload.data();
    const uint32_t seqCount = readLe32(base + 0u);
    const uint32_t litCount = readLe32(base + 4u);
    const uint32_t trailingLitLen = readLe32(base + 8u);
    const uint32_t extraSize = readLe32(base + 12u);

    const uint32_t offLit = readLe32(base + 16u);
    const uint32_t szLit = readLe32(base + 20u);
    const uint32_t offLL = readLe32(base + 24u);
    const uint32_t szLL = readLe32(base + 28u);
    const uint32_t offML = readLe32(base + 32u);
    const uint32_t szML = readLe32(base + 36u);
    const uint32_t offOC = readLe32(base + 40u);
    const uint32_t szOC = readLe32(base + 44u);

    const size_t outCap = output.size();
    if (litCount > outCap || trailingLitLen > litCount || seqCount > outCap) {
        return Status::error(ErrorCode::CorruptedStream, "Balanced block header counts exceed block size");
    }

    auto checkSlice = [&](uint32_t off, uint32_t sz) -> bool {
        return off >= sizeof(gpu::BalancedBlockHeader) &&
               off <= payload.size() &&
               sz <= payload.size() - off;
    };

    if (!checkSlice(offLit, szLit) || !checkSlice(offLL, szLL) ||
        !checkSlice(offML, szML) || !checkSlice(offOC, szOC)) {
        return Status::error(ErrorCode::TruncatedInput, "Balanced block rANS sub-stream out of bounds");
    }

    const uint64_t offExtra = static_cast<uint64_t>(offOC) + alignUp4(szOC);
    if (offExtra > payload.size() || extraSize > payload.size() - offExtra) {
        return Status::error(ErrorCode::TruncatedInput, "Balanced block extraBytes out of bounds");
    }

    // Decode all 4 entropy streams using 32-way SIMD rANS into the per-thread scratch buffer (no heap
    // allocation per block). Literals get detail::lz::kWildSlack bytes of padding so literal runs can
    // be copied with fixed 16-byte chunks.
    const size_t litBytes = static_cast<size_t>(litCount) + detail::lz::kWildSlack;
    uint8_t* const scratch =
        detail::threadScratch(detail::ScratchSlot::Balanced, litBytes + 3u * static_cast<size_t>(seqCount));
    if (scratch == nullptr) {
        return Status::error(ErrorCode::InternalError, "Balanced decode scratch allocation failed");
    }
    const std::span<uint8_t> literals(scratch, litCount);
    const std::span<uint8_t> litLenCodes(scratch + litBytes, seqCount);
    const std::span<uint8_t> matchLenCodes(litLenCodes.data() + seqCount, seqCount);
    const std::span<uint8_t> offsetCodes(matchLenCodes.data() + seqCount, seqCount);

    Status st = decodeRans32(payload.subspan(offLit, szLit), literals);
    if (!st.isOk()) return st;
    st = decodeRans32(payload.subspan(offLL, szLL), litLenCodes);
    if (!st.isOk()) return st;
    st = decodeRans32(payload.subspan(offML, szML), matchLenCodes);
    if (!st.isOk()) return st;
    st = decodeRans32(payload.subspan(offOC, szOC), offsetCodes);
    if (!st.isOk()) return st;
    // Wild literal copies may read the padding: clear it so a block that fails half-way can never
    // expose bytes left in this thread's scratch by an earlier decode.
    std::memset(scratch + litCount, 0, detail::lz::kWildSlack);
    const size_t litAvailEnd = litBytes; // readable bytes from literals.data()

    const uint8_t* const extraPtr = base + offExtra;
    uint8_t* const out = output.data();
    // Extension payload width: u16 (classic) or u24 (parallel layout).
    constexpr size_t kExtW = kWide ? 3u : 2u;
    auto readExtra = [](const uint8_t* p) -> uint32_t {
        uint32_t v = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u);
        if constexpr (kWide) {
            v |= static_cast<uint32_t>(p[2]) << 16u;
        }
        return v;
    };

    size_t outPos = 0u;
    size_t litCursor = 0u;
    size_t extraCursor = 0u;
    RepState rep{};

    for (uint32_t s = 0u; s < seqCount; ++s) {
        uint32_t litLen = litLenCodes[s];
        if (litLen == 255u) {
            if (extraCursor + kExtW > extraSize) {
                return Status::error(ErrorCode::TruncatedInput, "Balanced extraBytes truncated on litLen");
            }
            litLen = 255u + readExtra(extraPtr + extraCursor);
            extraCursor += kExtW;
        }
        if (litLen > litCount - litCursor || litLen > outCap - outPos) {
            return Status::error(ErrorCode::CorruptedStream, "Balanced literal run out of bounds");
        }
        if (litLen > 0u) {
            detail::lz::copyLiterals(out + outPos, literals.data() + litCursor, litLen, outCap - outPos,
                                     litAvailEnd - litCursor);
            litCursor += litLen;
            outPos += litLen;
        }

        uint32_t matchLen = static_cast<uint32_t>(matchLenCodes[s]) + 3u;
        if (matchLenCodes[s] == 255u) {
            if (extraCursor + kExtW > extraSize) {
                return Status::error(ErrorCode::TruncatedInput, "Balanced extraBytes truncated on matchLen");
            }
            matchLen = 258u + readExtra(extraPtr + extraCursor);
            extraCursor += kExtW;
        }

        const uint8_t oc = offsetCodes[s];
        uint32_t offset = 0u;
        if (oc == 0u) {
            offset = rep.r[0];
        } else if (oc == 1u) {
            offset = rep.r[1];
            std::swap(rep.r[0], rep.r[1]);
        } else if (oc == 2u) {
            offset = rep.r[2];
            rep.r[2] = rep.r[1];
            rep.r[1] = rep.r[0];
            rep.r[0] = offset;
        } else if (oc <= 194u) {
            offset = static_cast<uint32_t>(oc) - 2u;
            rep.r[2] = rep.r[1];
            rep.r[1] = rep.r[0];
            rep.r[0] = offset;
        } else if (oc <= 254u) {
            if (extraCursor + 1u > extraSize) {
                return Status::error(ErrorCode::TruncatedInput, "Balanced extraBytes truncated on medium offset");
            }
            offset = 193u + ((static_cast<uint32_t>(oc) - 195u) << 8u) + extraPtr[extraCursor++];
            rep.r[2] = rep.r[1];
            rep.r[1] = rep.r[0];
            rep.r[0] = offset;
        } else {
            if (extraCursor + kExtW > extraSize) {
                return Status::error(ErrorCode::TruncatedInput, "Balanced extraBytes truncated on long offset");
            }
            offset = readExtra(extraPtr + extraCursor);
            extraCursor += kExtW;
            rep.r[2] = rep.r[1];
            rep.r[1] = rep.r[0];
            rep.r[0] = offset;
        }

        if (offset == 0u || offset > outPos) {
            return Status::error(ErrorCode::InvalidLzOffset, "Balanced invalid LZ offset");
        }
        if (matchLen > outCap - outPos) {
            return Status::error(ErrorCode::CorruptedStream, "Balanced match exceeds block bounds");
        }
        detail::lz::copyMatch(out + outPos, offset, matchLen, outCap - outPos);
        outPos += matchLen;
    }

    // Trailing literals
    if (trailingLitLen > litCount - litCursor || trailingLitLen > outCap - outPos) {
        return Status::error(ErrorCode::CorruptedStream, "Balanced trailing literals out of bounds");
    }
    if (trailingLitLen > 0u) {
        std::memcpy(out + outPos, literals.data() + litCursor, trailingLitLen);
        litCursor += trailingLitLen;
        outPos += trailingLitLen;
    }

    if (outPos != outCap || litCursor != litCount || extraCursor != extraSize) {
        return Status::error(ErrorCode::OutputSizeMismatch, "Balanced decoded block size/stream mismatch");
    }

    return Status::ok();
}

} // namespace

Status encodeBalancedBlock(
    std::span<const uint8_t> input,
    uint8_t level,
    std::vector<uint8_t>& outPayload) {
    CYFOLD_TRACE_SCOPE("CyFold.Balanced.Encode");
    if (input.size() > kMaxBlockSize) {
        return Status::error(ErrorCode::InvalidArgument, "Balanced block input exceeds 64 KB");
    }
    return encodeBalancedImpl(input, level, LzWindow{}, outPayload);
}

Status encodeParallelBalancedBlock(
    std::span<const uint8_t> input,
    uint8_t level,
    std::vector<uint8_t>& outPayload) {
    CYFOLD_TRACE_SCOPE("CyFold.ParallelBalanced.Encode");
    if (input.size() > kParallelLayoutMaxBlockSize) {
        return Status::error(ErrorCode::InvalidArgument, "Parallel Balanced block input exceeds 256 KiB");
    }
    LzWindow win{};
    win.maxOffset = (1u << 24u) - 1u;
    win.hashBits = input.size() > 65536u ? 16u : 14u;
    win.wide = true;
    return encodeBalancedImpl(input, level, win, outPayload);
}

Status decodeBalancedBlock(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output) {
    CYFOLD_TRACE_SCOPE("CyFold.Balanced.Decode");
    return decodeBalancedImpl<false>(payload, output);
}

Status decodeParallelBalancedBlock(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output) {
    CYFOLD_TRACE_SCOPE("CyFold.ParallelBalanced.Decode");
    return decodeBalancedImpl<true>(payload, output);
}

} // namespace cyfold
