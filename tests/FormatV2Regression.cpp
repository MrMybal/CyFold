// Format v2 (FastV2 payloads, blocks up to 256 KiB) CPU regression: round trips, version gating,
// v1 compatibility and malformed-payload robustness.
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "cyfold/CyFold.h"

namespace {

int gFailures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] FormatV2Regression.cpp:" << line << " -> " << expr << "\n";
        ++gFailures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct Rng {
    uint64_t x = 0x9E3779B97F4A7C15ULL;
    uint32_t next() {
        x ^= x << 13u;
        x ^= x >> 7u;
        x ^= x << 17u;
        return static_cast<uint32_t>(x >> 16u);
    }
};

std::vector<uint8_t> makeText(size_t size) {
    static const char* words[] = {"vertex", "index", "meshlet", "material", "albedo", "normal", "roughness",
                                  "{\"lod\":", "0.125,", "cluster", "bounds", "texture", "streaming", "\n"};
    Rng rng;
    std::vector<uint8_t> out;
    out.reserve(size);
    while (out.size() < size) {
        const char* w = words[rng.next() % 14u];
        for (const char* p = w; *p != '\0' && out.size() < size; ++p) out.push_back(static_cast<uint8_t>(*p));
        if (out.size() < size) out.push_back(' ');
    }
    return out;
}

std::vector<uint8_t> makeRandom(size_t size, uint64_t seed = 1u) {
    Rng rng;
    rng.x ^= seed * 0x2545F4914F6CDD1DULL;
    std::vector<uint8_t> out(size);
    for (auto& b : out) b = static_cast<uint8_t>(rng.next());
    return out;
}

// 70 KiB of noise followed by 150 KiB of zeros, then the noise again (far 24-bit match): exercises
// literal runs > 65805 (split), matches > 65808 (split), ext16 words and 3-byte offsets.
std::vector<uint8_t> makeLongRuns() {
    std::vector<uint8_t> noise = makeRandom(70000u, 7u);
    std::vector<uint8_t> out = noise;
    out.resize(out.size() + 150000u, 0u);
    out.insert(out.end(), noise.begin(), noise.begin() + 30000);
    return out;
}

// Mixed short / medium periodic patterns (offsets 1..3 overlap paths, ext8 lengths).
std::vector<uint8_t> makePeriodic(size_t size) {
    std::vector<uint8_t> out;
    out.reserve(size);
    Rng rng;
    while (out.size() < size) {
        const uint32_t period = 1u + rng.next() % 5u;
        const uint32_t len = 4u + rng.next() % 600u;
        uint8_t pat[5];
        for (auto& p : pat) p = static_cast<uint8_t>(rng.next());
        for (uint32_t i = 0u; i < len && out.size() < size; ++i) out.push_back(pat[i % period]);
        const uint32_t lits = rng.next() % 40u;
        for (uint32_t i = 0u; i < lits && out.size() < size; ++i) out.push_back(static_cast<uint8_t>(rng.next()));
    }
    return out;
}

uint32_t frameVersion(const std::vector<uint8_t>& frame) {
    return frame.size() >= 8u ? frame[7] : 0u;
}

void roundTrip(const char* label, const std::vector<uint8_t>& input, uint32_t blockSize, uint8_t level,
               cyfold::IJobSystem& jobs) {
    cyfold::CompressOptions o{};
    o.profile = cyfold::Profile::Fast;
    o.level = level;
    o.blockSize = blockSize;
    o.formatVersion = 2u;
    auto comp = cyfold::compress(input, o);
    CHECK(comp.isOk());
    if (!comp.isOk()) {
        std::cerr << "  compress " << label << ": " << comp.status().toString() << "\n";
        return;
    }
    const auto& frame = comp.value();
    CHECK(frameVersion(frame) == 2u);

    // All-zero 256 KiB blocks compress ~4000:1, beyond the default anti-bomb ratio (1024): disable it here.
    cyfold::DecodeLimits lim{};
    lim.maxExpansionRatio = 0u;
    auto dec = cyfold::decompress(frame, lim);
    CHECK(dec.isOk());
    if (!dec.isOk()) {
        std::cerr << "  decompress " << label << " bs=" << blockSize << " L" << int(level) << ": "
                  << dec.status().toString() << "\n";
        return;
    }
    CHECK(dec.value() == input);

    std::vector<uint8_t> par(input.size());
    auto parRes = cyfold::decompressToBuffer(frame, par, lim, jobs);
    CHECK(parRes.isOk() && par == input);

    // Streaming API: header -> directory -> per-block payloads.
    auto dirBytes = cyfold::frameDirectoryBytes(std::span<const uint8_t>(frame.data(), 48u), lim);
    CHECK(dirBytes.isOk());
    if (dirBytes.isOk()) {
        auto info = cyfold::inspectFrameDirectory(std::span<const uint8_t>(frame.data(), dirBytes.value()), frame.size(), lim);
        CHECK(info.isOk());
        if (info.isOk()) {
            CHECK(info.value().formatVersion == 2u);
            std::vector<uint8_t> out(input.size());
            bool ok = true;
            for (uint32_t bi = 0u; bi < info.value().blockCount; ++bi) {
                const auto& d = info.value().blocks[bi];
                auto r = cyfold::decodeBlock(
                    info.value(), bi,
                    std::span<const uint8_t>(frame.data() + cyfold::blockCompressedOffset(d), d.compressedSize),
                    std::span<uint8_t>(out.data() + cyfold::blockUncompressedOffset(d), d.uncompressedSize));
                ok = ok && r.isOk();
            }
            CHECK(ok && out == input);
        }
    }
    std::cout << "[V2 ROUNDTRIP OK] " << label << " bs=" << blockSize << " L" << int(level) << " : "
              << input.size() << " -> " << frame.size() << " B\n";
}

// Returns the payload of the first FastV2 block of a v2 frame (empty if none).
std::vector<uint8_t> firstFastPayload(const std::vector<uint8_t>& frame, uint32_t& outSize) {
    auto info = cyfold::inspectFrame(frame);
    if (!info.isOk()) return {};
    for (const auto& d : info.value().blocks) {
        if ((d.blockCodecMode & 0xFFu) == cyfold::gpu::kBlockModeFast) {
            outSize = d.uncompressedSize;
            const auto* p = frame.data() + cyfold::blockCompressedOffset(d);
            return std::vector<uint8_t>(p, p + d.compressedSize);
        }
    }
    return {};
}

void fuzzPayload(const char* label, const std::vector<uint8_t>& input, uint32_t blockSize) {
    cyfold::CompressOptions o{};
    o.formatVersion = 2u;
    o.blockSize = blockSize;
    auto comp = cyfold::compress(input, o);
    CHECK(comp.isOk());
    if (!comp.isOk()) return;
    uint32_t outSize = 0u;
    const std::vector<uint8_t> payload = firstFastPayload(comp.value(), outSize);
    CHECK(!payload.empty());
    if (payload.empty()) return;

    std::vector<uint8_t> out(outSize);
    CHECK(cyfold::decodeFastV2Block(payload, out).isOk());

    Rng rng;
    uint32_t accepted = 0u;
    for (int iter = 0; iter < 3000; ++iter) {
        std::vector<uint8_t> bad = payload;
        const uint32_t flips = 1u + rng.next() % 4u;
        for (uint32_t f = 0u; f < flips; ++f) {
            // Bias towards the header and the small streams at the front.
            const size_t span = (rng.next() & 1u) ? std::min<size_t>(bad.size(), 512u) : bad.size();
            bad[rng.next() % span] ^= static_cast<uint8_t>(1u << (rng.next() % 8u));
        }
        if (cyfold::decodeFastV2Block(bad, out).isOk()) ++accepted;
    }
    for (size_t cut = 0u; cut < payload.size(); cut += 1u + payload.size() / 97u) {
        std::vector<uint8_t> trunc(payload.begin(), payload.begin() + static_cast<std::ptrdiff_t>(cut));
        CHECK(!cyfold::decodeFastV2Block(trunc, out).isOk());
    }
    // Wrong output size must be rejected (streams not fully consumed / out of bounds).
    if (outSize > 1u) {
        std::vector<uint8_t> small(outSize - 1u);
        CHECK(!cyfold::decodeFastV2Block(payload, small).isOk());
    }
    std::cout << "[V2 FUZZ OK] " << label << " : 3000 mutations, " << accepted << " decoded without error\n";
}

void versionGating() {
    const auto text = makeText(200000u);

    // Default options still write format v1 frames.
    auto v1 = cyfold::compress(text, cyfold::CompressOptions{});
    CHECK(v1.isOk() && frameVersion(v1.value()) == 1u);

    cyfold::CompressOptions o{};
    o.formatVersion = 2u;
    o.profile = cyfold::Profile::Balanced;
    CHECK(!cyfold::compress(text, o).isOk());
    o.profile = cyfold::Profile::Fast;
    o.formatVersion = 3u;
    CHECK(!cyfold::compress(text, o).isOk());

    cyfold::CompressOptions big{};
    big.blockSize = 262144u; // v1 cannot express 256 KiB blocks
    CHECK(!cyfold::compress(text, big).isOk());
    big.formatVersion = 2u;
    auto v2 = cyfold::compress(text, big);
    CHECK(v2.isOk());
    if (!v2.isOk()) return;
    std::vector<uint8_t> frame = v2.value();

    // A v2 frame whose limits forbid 256 KiB blocks is rejected.
    cyfold::DecodeLimits lim{};
    lim.maxBlockSize = 65536u;
    CHECK(!cyfold::decompress(frame, lim).isOk());

    // Relabelling a v2 block as Balanced (not defined in v2) is rejected by the directory parser.
    // (The header checksum covers only the header, so the directory edit alone is enough.)
    std::vector<uint8_t> relabel = frame;
    relabel[48u + 24u] = static_cast<uint8_t>(cyfold::gpu::kBlockModeBalanced);
    CHECK(!cyfold::inspectFrame(relabel).isOk());

    // Turning the version byte back to 1 makes the header checksum fail; with header verification
    // off, the 256 KiB block size is invalid for v1.
    std::vector<uint8_t> asV1 = frame;
    asV1[7] = 1u;
    CHECK(!cyfold::decompress(asV1).isOk());
    cyfold::DecodeLimits noHdr{};
    noHdr.verifyHeaderChecksum = false;
    CHECK(!cyfold::decompress(asV1, noHdr).isOk());

    // v1 frames of every profile are untouched by the v2 code paths.
    for (cyfold::Profile p : {cyfold::Profile::Fast, cyfold::Profile::Balanced, cyfold::Profile::Structured,
                              cyfold::Profile::Auto}) {
        cyfold::CompressOptions po{};
        po.profile = p;
        auto c = cyfold::compress(text, po);
        CHECK(c.isOk());
        if (!c.isOk()) continue;
        CHECK(frameVersion(c.value()) == 1u);
        auto d = cyfold::decompress(c.value());
        CHECK(d.isOk() && d.value() == text);
    }
    std::cout << "[V2 VERSION GATING OK]\n";
}

void ratioSanity() {
    // Same parse as v1 for <= 64 KiB blocks: v2 must stay within a few percent of v1.
    const auto text = makeText(1u << 20u);
    cyfold::CompressOptions o1{};
    o1.level = 5u;
    cyfold::CompressOptions o2 = o1;
    o2.formatVersion = 2u;
    auto c1 = cyfold::compress(text, o1);
    auto c2 = cyfold::compress(text, o2);
    CHECK(c1.isOk() && c2.isOk());
    if (!c1.isOk() || !c2.isOk()) return;
    const double r = static_cast<double>(c2.value().size()) / static_cast<double>(c1.value().size());
    CHECK(r < 1.05);
    o2.blockSize = 262144u;
    auto c3 = cyfold::compress(text, o2);
    CHECK(c3.isOk() && c3.value().size() <= c2.value().size());
    std::cout << "[V2 RATIO] text 1 MiB: v1/64K=" << c1.value().size() << " v2/64K=" << c2.value().size()
              << " v2/256K=" << (c3.isOk() ? c3.value().size() : 0u) << " B\n";
}

} // namespace

int main() {
    cyfold::DefaultJobSystem jobs(4u);

    const auto text = makeText(900000u);
    const auto noise = makeRandom(300000u);
    const auto longRuns = makeLongRuns();
    const auto periodic = makePeriodic(700000u);
    const std::vector<uint8_t> zeros(600000u, 0u);

    const uint32_t blockSizes[] = {16384u, 65536u, 131072u, 262144u};
    const uint8_t levels[] = {1u, 5u, 9u};
    for (uint32_t bs : blockSizes) {
        for (uint8_t lv : levels) {
            roundTrip("text", text, bs, lv, jobs);
            roundTrip("periodic", periodic, bs, lv, jobs);
            roundTrip("longRuns", longRuns, bs, lv, jobs);
        }
        roundTrip("noise", noise, bs, 5u, jobs);
        roundTrip("zeros", zeros, bs, 5u, jobs);
    }
    for (size_t n : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 15u, 16u, 17u, 100u, 4095u, 65537u}) {
        auto small = makeText(n);
        roundTrip("small", small, 65536u, 5u, jobs);
    }

    // The long-run corpus must actually exercise 3-byte offsets in a 256 KiB block.
    {
        cyfold::CompressOptions o{};
        o.formatVersion = 2u;
        o.blockSize = 262144u;
        auto c = cyfold::compress(longRuns, o);
        CHECK(c.isOk());
        uint32_t outSize = 0u;
        const auto payload = c.isOk() ? firstFastPayload(c.value(), outSize) : std::vector<uint8_t>{};
        CHECK(payload.size() >= 32u && payload[20] == 3u);
    }

    versionGating();
    ratioSanity();

    fuzzPayload("text/64K", text, 65536u);
    fuzzPayload("periodic/256K", periodic, 262144u);
    fuzzPayload("longRuns/256K", longRuns, 262144u);

    if (gFailures != 0) {
        std::cerr << gFailures << " failure(s)\n";
        return 1;
    }
    std::cout << "FormatV2Regression: all checks passed\n";
    return 0;
}
