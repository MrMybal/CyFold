#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "cyfold/CyFold.h"

namespace {

int gFailures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] SecurityFuzzRegression.cpp:" << line << " -> " << expr << "\n";
        ++gFailures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

inline void writeLe32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

std::vector<uint8_t> makeSampleInput(size_t n) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0u; i < n; ++i) {
        out[i] = static_cast<uint8_t>(((i / 4u) * 7u + (i & 3u)) & 0xFFu);
    }
    return out;
}

void testExhaustiveTruncationAllProfiles() {
    const auto sample = makeSampleInput(2048u);
    const cyfold::Profile profiles[] = {
        cyfold::Profile::Fast,
        cyfold::Profile::Balanced,
        cyfold::Profile::Structured,
        cyfold::Profile::Texture,
    };

    for (auto p : profiles) {
        cyfold::CompressOptions opts{};
        opts.profile = p;
        opts.level = 5u;
        opts.structuredStride = 4u;
        opts.textureFormat = cyfold::TextureFormat::BC7;

        auto comp = cyfold::compress(sample, opts);
        CHECK(comp.isOk());
        if (!comp.isOk()) continue;

        const auto& bytes = comp.value();
        auto info = cyfold::inspectFrame(bytes);
        CHECK(info.isOk());
        size_t payloadEnd = bytes.size();
        if (info.isOk() && !info.value().blocks.empty()) {
            const auto& lastBlk = info.value().blocks.back();
            payloadEnd = static_cast<size_t>(lastBlk.compressedOffsetLo) + lastBlk.compressedSize;
        }
        // Truncate at EVERY SINGLE payload byte offset [0 .. payloadEnd-1]: must reject cleanly without crash/OOB
        for (size_t len = 0u; len < payloadEnd; ++len) {
            std::span<const uint8_t> trunc(bytes.data(), len);
            auto res = cyfold::decompress(trunc);
            CHECK(!res.isOk());
        }
    }
}

void testCraftedRans32BadFrequencyTables() {
    // 1. Frequency sum != 4096 (sum = 4095)
    {
        std::vector<uint8_t> bad(16u + 2u * 4u + 128u + 64u, 0u);
        writeLe32(bad.data() + 0u, 1024u); // symbolCount
        writeLe32(bad.data() + 4u, 0u);    // streamBytes
        writeLe32(bad.data() + 8u, 2u);    // activeCount
        writeLe32(bad.data() + 12u, 0u);   // flags
        writeLe32(bad.data() + 16u, 0u | (2048u << 8u));
        writeLe32(bad.data() + 20u, 1u | (2047u << 8u)); // sum = 4095 != 4096
        std::vector<uint8_t> out(1024u);
        auto st = cyfold::decodeRans32(bad, out);
        CHECK(!st.isOk());
        CHECK(st.code == cyfold::ErrorCode::InvalidFrequencyTable);
    }

    // 2. Frequency sum > 4096 (sum = 4097)
    {
        std::vector<uint8_t> bad(16u + 2u * 4u + 128u + 64u, 0u);
        writeLe32(bad.data() + 0u, 1024u);
        writeLe32(bad.data() + 4u, 0u);
        writeLe32(bad.data() + 8u, 2u);
        writeLe32(bad.data() + 12u, 0u);
        writeLe32(bad.data() + 16u, 0u | (2048u << 8u));
        writeLe32(bad.data() + 20u, 1u | (2049u << 8u)); // sum = 4097
        std::vector<uint8_t> out(1024u);
        auto st = cyfold::decodeRans32(bad, out);
        CHECK(!st.isOk());
        CHECK(st.code == cyfold::ErrorCode::InvalidFrequencyTable);
    }

    // 3. Unsorted / duplicate symbols
    {
        std::vector<uint8_t> bad(16u + 2u * 4u + 128u + 64u, 0u);
        writeLe32(bad.data() + 0u, 1024u);
        writeLe32(bad.data() + 4u, 0u);
        writeLe32(bad.data() + 8u, 2u);
        writeLe32(bad.data() + 12u, 0u);
        writeLe32(bad.data() + 16u, 5u | (2048u << 8u));
        writeLe32(bad.data() + 20u, 5u | (2048u << 8u)); // duplicate sym 5
        std::vector<uint8_t> out(1024u);
        auto st = cyfold::decodeRans32(bad, out);
        CHECK(!st.isOk());
        CHECK(st.code == cyfold::ErrorCode::InvalidFrequencyTable);
    }
}

void testCraftedInvalidLzOffsetsAndOomBombs() {
    // 1. Fast block with offset == 0
    {
        std::vector<uint8_t> bad(16u + 4u + 1u + 4u, 0u);
        writeLe32(bad.data() + 0u, 1u); // tokenCount
        writeLe32(bad.data() + 4u, 4u); // literalCount
        writeLe32(bad.data() + 8u, 1u); // matchCount
        writeLe32(bad.data() + 12u, 0u);
        // offset = 0 at bytes 16..17
        bad[20] = static_cast<uint8_t>((4u << 4u) | 1u); // 4 lits, matchLen = 4
        std::vector<uint8_t> out(8u);
        auto st = cyfold::decodeFastBlock(bad, out);
        CHECK(!st.isOk());
        CHECK(st.code == cyfold::ErrorCode::InvalidLzOffset);
    }

    // 2. Fast block with offset > outPos (offset = 10 when outPos = 4)
    {
        std::vector<uint8_t> bad(16u + 4u + 1u + 4u, 0u);
        writeLe32(bad.data() + 0u, 1u);
        writeLe32(bad.data() + 4u, 4u);
        writeLe32(bad.data() + 8u, 1u);
        writeLe32(bad.data() + 12u, 0u);
        bad[16] = 10u; // offset = 10 > 4
        bad[20] = static_cast<uint8_t>((4u << 4u) | 1u);
        std::vector<uint8_t> out(8u);
        auto st = cyfold::decodeFastBlock(bad, out);
        CHECK(!st.isOk());
        CHECK(st.code == cyfold::ErrorCode::InvalidLzOffset);
    }

    // 3. OOM decompression bomb: crafted FrameHeader claiming 100 GiB uncompressed size
    {
        std::vector<uint8_t> bomb(48u, 0u);
        writeLe32(bomb.data() + 0u, cyfold::gpu::kFrameMagic0);
        writeLe32(bomb.data() + 4u, cyfold::gpu::kFrameMagic1);
        const uint64_t hugeSize = 100ULL * 1024ULL * 1024ULL * 1024ULL;
        writeLe32(bomb.data() + 8u, static_cast<uint32_t>(hugeSize & 0xFFFFFFFFULL));
        writeLe32(bomb.data() + 12u, static_cast<uint32_t>(hugeSize >> 32u));
        writeLe32(bomb.data() + 16u, 65536u);
        writeLe32(bomb.data() + 20u, static_cast<uint32_t>(hugeSize / 65536ULL));
        writeLe32(bomb.data() + 24u, 0u);
        writeLe32(bomb.data() + 40u, 48u);
        const uint32_t hcrc = static_cast<uint32_t>(cyfold::xxh64(bomb.data(), 44u, 0ULL));
        writeLe32(bomb.data() + 44u, hcrc);

        auto res = cyfold::decompress(bomb);
        CHECK(!res.isOk());
        CHECK(res.status().code == cyfold::ErrorCode::LimitExceeded);
    }
}

void testBitFlipAndRandomFuzz() {
    const auto sample = makeSampleInput(8192u);
    std::vector<std::vector<uint8_t>> seeds;

    for (auto p : {cyfold::Profile::Fast, cyfold::Profile::Balanced,
                   cyfold::Profile::Structured, cyfold::Profile::Texture}) {
        cyfold::CompressOptions o{};
        o.profile = p;
        o.level = 5u;
        o.structuredStride = 4u;
        o.textureFormat = cyfold::TextureFormat::BC7;
        auto c = cyfold::compress(sample, o);
        CHECK(c.isOk());
        if (c.isOk()) seeds.push_back(std::move(c.value()));
    }

    // Disable checksum verification during fuzzing so mutations actually exercise deep decoder paths!
    cyfold::DecodeLimits fuzzLimits{};
    fuzzLimits.maxUncompressedBytes = 1024u * 1024u;
    fuzzLimits.verifyHeaderChecksum = false;
    fuzzLimits.verifyFrameChecksum = false;
    fuzzLimits.verifyBlockChecksums = false;

    uint64_t rng = 0x517CC1B727220A95ULL;
    auto nextRand = [&]() -> uint64_t {
        rng ^= rng << 13u;
        rng ^= rng >> 7u;
        rng ^= rng << 17u;
        return rng;
    };

    // 4000 bit-flip & splice mutations across all 4 profiles (must NEVER crash/UB under ASan)
    for (uint32_t iter = 0u; iter < 4000u; ++iter) {
        std::vector<uint8_t> mut = seeds[iter % seeds.size()];
        const uint32_t flips = 1u + static_cast<uint32_t>(nextRand() % 6u);
        for (uint32_t f = 0u; f < flips; ++f) {
            const size_t pos = static_cast<size_t>(nextRand() % mut.size());
            mut[pos] ^= static_cast<uint8_t>(1u << (nextRand() & 7u));
        }
        auto res = cyfold::decompress(mut, fuzzLimits);
        (void)res;
    }

    // 500 completely random garbage buffers
    for (uint32_t iter = 0u; iter < 500u; ++iter) {
        const size_t len = static_cast<size_t>(nextRand() % 2048u);
        std::vector<uint8_t> junk(len);
        for (size_t i = 0u; i < len; ++i) {
            junk[i] = static_cast<uint8_t>(nextRand() & 0xFFu);
        }
        auto res = cyfold::decompress(junk);
        CHECK(!res.isOk());
    }
}

} // namespace

int main() {
    testExhaustiveTruncationAllProfiles();
    testCraftedRans32BadFrequencyTables();
    testCraftedInvalidLzOffsetsAndOomBombs();
    testBitFlipAndRandomFuzz();

    if (gFailures != 0) {
        std::cerr << "[SUMMARY] SecurityFuzzRegression FAILED with " << gFailures << " error(s).\n";
        return 1;
    }
    std::cout << "[SUMMARY] SecurityFuzzRegression PASSED (0 crashes, 0 errors across 4500+ adversarial cases).\n";
    return 0;
}
