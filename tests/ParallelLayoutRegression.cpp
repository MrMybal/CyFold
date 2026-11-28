// Parallel frame layout (FrameLayout::Parallel, docs/ParallelLayout.md) CPU regression: round trips of
// every profile, layout gating, classic-layout compatibility and malformed-payload robustness.
#include <cmath>
#include <cstddef>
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
        std::cerr << "[FAIL] ParallelLayoutRegression.cpp:" << line << " -> " << expr << "\n";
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

// 70 KiB of noise, 150 KiB of zeros, then the noise again (far 24-bit match): literal runs and matches
// longer than one Fast token, ext16 words, 24-bit offsets / extensions in 256 KiB blocks.
std::vector<uint8_t> makeLongRuns() {
    std::vector<uint8_t> noise = makeRandom(70000u, 7u);
    std::vector<uint8_t> out = noise;
    out.resize(out.size() + 150000u, 0u);
    out.insert(out.end(), noise.begin(), noise.begin() + 30000);
    return out;
}

// Mixed short / medium periodic patterns (overlapping matches, repeat offsets).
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

std::vector<uint8_t> makeFloatSoa(size_t size) {
    std::vector<uint8_t> out(size & ~size_t{3u});
    for (size_t i = 0u; i * 4u < out.size(); ++i) {
        const float f = 250.0f + std::sin(static_cast<float>(i) * 0.001f) * 8.0f;
        std::memcpy(out.data() + i * 4u, &f, 4u);
    }
    return out;
}

std::vector<uint8_t> makeBcBlocks(size_t size, uint32_t blockBytes) {
    std::vector<uint8_t> out((size / blockBytes) * blockBytes);
    Rng rng;
    for (size_t i = 0u; i < out.size() / blockBytes; ++i) {
        uint8_t* b = out.data() + i * blockBytes;
        b[0] = blockBytes == 16u ? 0x40u : static_cast<uint8_t>(0x80u | ((i / 64u) & 0x3Fu));
        b[1] = static_cast<uint8_t>((i / 8u) & 0x7Fu);
        for (uint32_t k = 2u; k < blockBytes; ++k) {
            b[k] = (k < 6u) ? static_cast<uint8_t>((i / 16u) * k) : static_cast<uint8_t>(rng.next() & 0x0Fu);
        }
    }
    return out;
}

uint32_t frameVersionByte(const std::vector<uint8_t>& frame) {
    return frame.size() >= 8u ? frame[7] : 0u;
}

cyfold::DecodeLimits noRatioLimits() {
    // All-zero 256 KiB blocks compress ~4000:1, beyond the default anti-bomb ratio (1024).
    cyfold::DecodeLimits lim{};
    lim.maxExpansionRatio = 0u;
    return lim;
}

cyfold::CompressOptions parallelOptions(cyfold::Profile profile, uint32_t blockSize, uint8_t level) {
    cyfold::CompressOptions o{};
    o.profile = profile;
    o.level = level;
    o.blockSize = blockSize;
    o.frameLayout = cyfold::FrameLayout::Parallel;
    return o;
}

void roundTrip(const std::string& label, const std::vector<uint8_t>& input, const cyfold::CompressOptions& o,
               cyfold::IJobSystem& jobs) {
    auto comp = cyfold::compress(input, o);
    CHECK(comp.isOk());
    if (!comp.isOk()) {
        std::cerr << "  compress " << label << ": " << comp.status().toString() << "\n";
        return;
    }
    const auto& frame = comp.value();
    CHECK(frameVersionByte(frame) == 2u);
    const cyfold::DecodeLimits lim = noRatioLimits();

    auto dec = cyfold::decompress(frame, lim);
    CHECK(dec.isOk());
    if (!dec.isOk()) {
        std::cerr << "  decompress " << label << ": " << dec.status().toString() << "\n";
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
        auto info = cyfold::inspectFrameDirectory(std::span<const uint8_t>(frame.data(), dirBytes.value()),
                                                  frame.size(), lim);
        CHECK(info.isOk());
        if (info.isOk()) {
            CHECK(info.value().layout == cyfold::FrameLayout::Parallel);
            std::vector<uint8_t> out(input.size());
            bool ok = true;
            for (uint32_t bi = 0u; bi < info.value().blockCount; ++bi) {
                const auto& d = info.value().blocks[bi];
                auto r = cyfold::decodeBlock(
                    info.value(), bi,
                    std::span<const uint8_t>(frame.data() + cyfold::blockCompressedOffset(d), d.compressedSize),
                    std::span<uint8_t>(out.data() + cyfold::blockUncompressedOffset(d), d.uncompressedSize), lim);
                ok = ok && r.isOk();
            }
            CHECK(ok && out == input);
        }
    }
}

// Mutates block payload bytes of a parallel-layout frame (container left valid): decoding must fail
// cleanly or succeed, never crash (run under ASan / UBSan in CI).
void fuzzFrame(const std::string& label, const std::vector<uint8_t>& input, const cyfold::CompressOptions& o,
               int iterations) {
    auto comp = cyfold::compress(input, o);
    CHECK(comp.isOk());
    if (!comp.isOk()) return;
    auto info = cyfold::inspectFrame(comp.value(), noRatioLimits());
    CHECK(info.isOk());
    if (!info.isOk()) return;
    cyfold::DecodeLimits lim = noRatioLimits();
    lim.verifyBlockChecksums = false;
    lim.verifyFrameChecksum = false;

    Rng rng;
    int accepted = 0;
    for (int iter = 0; iter < iterations; ++iter) {
        std::vector<uint8_t> frame = comp.value();
        const auto& d = info.value().blocks[rng.next() % info.value().blockCount];
        if ((d.blockCodecMode & 0xFFu) == cyfold::gpu::kBlockModeStoredRaw || d.compressedSize == 0u) continue;
        uint8_t* p = frame.data() + cyfold::blockCompressedOffset(d);
        const uint32_t flips = 1u + rng.next() % 4u;
        for (uint32_t f = 0u; f < flips; ++f) {
            const uint32_t span = (rng.next() & 1u) ? std::min<uint32_t>(d.compressedSize, 512u) : d.compressedSize;
            p[rng.next() % span] ^= static_cast<uint8_t>(1u << (rng.next() % 8u));
        }
        if (cyfold::decompress(frame, lim).isOk()) ++accepted;
    }
    // Truncated payloads (directory still pointing at the full size) must be rejected.
    const auto& d0 = info.value().blocks[0];
    if ((d0.blockCodecMode & 0xFFu) != cyfold::gpu::kBlockModeStoredRaw) {
        const uint8_t* p = comp.value().data() + cyfold::blockCompressedOffset(d0);
        std::vector<uint8_t> out(d0.uncompressedSize);
        for (uint32_t cut = 0u; cut < d0.compressedSize; cut += 1u + d0.compressedSize / 61u) {
            CHECK(!cyfold::detail::decodeBlockPayload(std::span<const uint8_t>(p, cut), d0, out,
                                                      cyfold::FrameLayout::Parallel)
                       .isOk());
        }
    }
    std::cout << "[PARALLEL FUZZ OK] " << label << " : " << iterations << " mutations, " << accepted
              << " decoded without error\n";
}

std::vector<uint8_t> firstPayloadOfMode(const std::vector<uint8_t>& frame, uint32_t mode, uint32_t& outSize) {
    auto info = cyfold::inspectFrame(frame, noRatioLimits());
    if (!info.isOk()) return {};
    for (const auto& d : info.value().blocks) {
        if ((d.blockCodecMode & 0xFFu) == mode) {
            outSize = d.uncompressedSize;
            const auto* p = frame.data() + cyfold::blockCompressedOffset(d);
            return std::vector<uint8_t>(p, p + d.compressedSize);
        }
    }
    return {};
}

void layoutGating() {
    const auto text = makeText(200000u);

    // Default options still write classic-layout frames (container version 1).
    auto classic = cyfold::compress(text, cyfold::CompressOptions{});
    CHECK(classic.isOk() && frameVersionByte(classic.value()) == 1u);
    if (classic.isOk()) {
        auto info = cyfold::inspectFrame(classic.value());
        CHECK(info.isOk() && info.value().layout == cyfold::FrameLayout::Classic);
    }

    cyfold::CompressOptions o{};
    o.frameLayout = static_cast<cyfold::FrameLayout>(3u);
    CHECK(!cyfold::compress(text, o).isOk());

    cyfold::CompressOptions big{};
    big.blockSize = 262144u; // the classic layout cannot express 256 KiB blocks
    CHECK(!cyfold::compress(text, big).isOk());
    big.frameLayout = cyfold::FrameLayout::Parallel;
    auto par = cyfold::compress(text, big);
    CHECK(par.isOk());
    if (!par.isOk()) return;
    const std::vector<uint8_t> frame = par.value();

    // Limits forbidding 256 KiB blocks reject the frame.
    cyfold::DecodeLimits lim{};
    lim.maxBlockSize = 65536u;
    CHECK(!cyfold::decompress(frame, lim).isOk());

    // Turning the version byte back to 1 breaks the header checksum; with header verification off,
    // 256 KiB blocks are invalid for the classic layout.
    std::vector<uint8_t> asClassic = frame;
    asClassic[7] = 1u;
    CHECK(!cyfold::decompress(asClassic).isOk());
    cyfold::DecodeLimits noHdr{};
    noHdr.verifyHeaderChecksum = false;
    CHECK(!cyfold::decompress(asClassic, noHdr).isOk());

    // A parallel Fast payload relabelled as Balanced must be rejected, not misdecoded.
    std::vector<uint8_t> relabel = frame;
    relabel[48u + 24u] = static_cast<uint8_t>(cyfold::gpu::kBlockModeBalanced);
    cyfold::DecodeLimits noSums{};
    noSums.verifyBlockChecksums = false;
    noSums.verifyFrameChecksum = false;
    CHECK(!cyfold::decompress(relabel, noSums).isOk());

    // A classic-layout Fast payload is not a valid parallel Fast payload (and vice versa).
    {
        cyfold::CompressOptions co{};
        auto c = cyfold::compress(text, co);
        uint32_t n = 0u;
        const auto payload = c.isOk() ? firstPayloadOfMode(c.value(), cyfold::gpu::kBlockModeFast, n) : std::vector<uint8_t>{};
        CHECK(!payload.empty());
        std::vector<uint8_t> out(n);
        if (!payload.empty()) CHECK(!cyfold::decodeParallelFastBlock(payload, out).isOk());
    }

    // Classic frames of every profile are untouched by the parallel code paths.
    for (cyfold::Profile p : {cyfold::Profile::Fast, cyfold::Profile::Balanced, cyfold::Profile::Structured,
                              cyfold::Profile::Texture, cyfold::Profile::Auto}) {
        cyfold::CompressOptions po{};
        po.profile = p;
        auto c = cyfold::compress(text, po);
        CHECK(c.isOk());
        if (!c.isOk()) continue;
        CHECK(frameVersionByte(c.value()) == 1u);
        auto d = cyfold::decompress(c.value());
        CHECK(d.isOk() && d.value() == text);
    }
    std::cout << "[PARALLEL LAYOUT GATING OK]\n";
}

void ratioSanity() {
    // Same Fast parse as the classic layout for <= 64 KiB blocks: within a few percent of it.
    const auto text = makeText(1u << 20u);
    for (cyfold::Profile p : {cyfold::Profile::Fast, cyfold::Profile::Balanced}) {
        cyfold::CompressOptions o1{};
        o1.profile = p;
        o1.level = 5u;
        cyfold::CompressOptions o2 = o1;
        o2.frameLayout = cyfold::FrameLayout::Parallel;
        auto c1 = cyfold::compress(text, o1);
        auto c2 = cyfold::compress(text, o2);
        CHECK(c1.isOk() && c2.isOk());
        if (!c1.isOk() || !c2.isOk()) continue;
        const double r = static_cast<double>(c2.value().size()) / static_cast<double>(c1.value().size());
        CHECK(r < 1.05);
        o2.blockSize = 262144u;
        auto c3 = cyfold::compress(text, o2);
        CHECK(c3.isOk() && c3.value().size() <= c2.value().size());
        std::cout << "[PARALLEL RATIO] " << cyfold::profileName(p) << " text 1 MiB: classic/64K=" << c1.value().size()
                  << " parallel/64K=" << c2.value().size() << " parallel/256K=" << (c3.isOk() ? c3.value().size() : 0u)
                  << " B\n";
    }
}

} // namespace

int main() {
    cyfold::DefaultJobSystem jobs(4u);

    const auto text = makeText(600000u);
    const auto noise = makeRandom(200000u);
    const auto longRuns = makeLongRuns();
    const auto periodic = makePeriodic(500000u);
    const std::vector<uint8_t> zeros(600000u, 0u);
    const auto floats = makeFloatSoa(400000u);
    const auto bc1 = makeBcBlocks(300000u, 8u);
    const auto bc7 = makeBcBlocks(300000u, 16u);

    const uint32_t blockSizes[] = {16384u, 65536u, 131072u, 262144u};
    int cases = 0;
    for (uint32_t bs : blockSizes) {
        const std::string b = " bs=" + std::to_string(bs);
        for (uint8_t lv : {uint8_t{1u}, uint8_t{5u}, uint8_t{9u}}) {
            const std::string l = " L" + std::to_string(lv);
            for (cyfold::Profile p : {cyfold::Profile::Fast, cyfold::Profile::Balanced, cyfold::Profile::Auto}) {
                const auto o = parallelOptions(p, bs, lv);
                const std::string n = std::string(cyfold::profileName(p)) + b + l;
                roundTrip(n + " text", text, o, jobs);
                roundTrip(n + " periodic", periodic, o, jobs);
                roundTrip(n + " longRuns", longRuns, o, jobs);
                cases += 3;
            }
            for (uint8_t stride : {uint8_t{2u}, uint8_t{4u}, uint8_t{8u}}) {
                auto o = parallelOptions(cyfold::Profile::Structured, bs, lv);
                o.structuredStride = stride;
                roundTrip("Structured" + b + l + " floats s" + std::to_string(stride), floats, o, jobs);
                ++cases;
            }
            for (cyfold::TextureFormat f : {cyfold::TextureFormat::BC1, cyfold::TextureFormat::BC7}) {
                auto o = parallelOptions(cyfold::Profile::Texture, bs, lv);
                o.textureFormat = f;
                roundTrip("Texture" + b + l + " " + std::string(cyfold::textureFormatName(f)),
                          f == cyfold::TextureFormat::BC1 ? bc1 : bc7, o, jobs);
                ++cases;
            }
        }
        for (cyfold::Profile p : {cyfold::Profile::Fast, cyfold::Profile::Balanced, cyfold::Profile::Structured,
                                  cyfold::Profile::Auto}) {
            const auto o = parallelOptions(p, bs, 5u);
            roundTrip(std::string(cyfold::profileName(p)) + b + " noise", noise, o, jobs);
            roundTrip(std::string(cyfold::profileName(p)) + b + " zeros", zeros, o, jobs);
            cases += 2;
        }
    }
    for (size_t n : {size_t{1u}, size_t{2u}, size_t{3u}, size_t{4u}, size_t{5u}, size_t{7u}, size_t{8u},
                     size_t{9u}, size_t{15u}, size_t{16u}, size_t{17u}, size_t{100u}, size_t{4095u}, size_t{65537u}}) {
        const auto small = makeText(n);
        for (cyfold::Profile p : {cyfold::Profile::Fast, cyfold::Profile::Balanced, cyfold::Profile::Structured,
                                  cyfold::Profile::Auto}) {
            roundTrip("small " + std::to_string(n), small, parallelOptions(p, 65536u, 5u), jobs);
            ++cases;
        }
    }
    std::cout << "[PARALLEL ROUNDTRIP] " << cases << " cases\n";

    // The long-run corpus must actually exercise 3-byte offsets (Fast) in a 256 KiB block.
    {
        auto c = cyfold::compress(longRuns, parallelOptions(cyfold::Profile::Fast, 262144u, 5u));
        CHECK(c.isOk());
        uint32_t n = 0u;
        const auto payload = c.isOk() ? firstPayloadOfMode(c.value(), cyfold::gpu::kBlockModeFast, n)
                                      : std::vector<uint8_t>{};
        CHECK(payload.size() >= 32u && payload[20] == 3u);
    }

    layoutGating();
    ratioSanity();

    fuzzFrame("Fast text/64K", text, parallelOptions(cyfold::Profile::Fast, 65536u, 5u), 2000);
    fuzzFrame("Fast periodic/256K", periodic, parallelOptions(cyfold::Profile::Fast, 262144u, 5u), 2000);
    fuzzFrame("Balanced text/64K L5", text, parallelOptions(cyfold::Profile::Balanced, 65536u, 5u), 2000);
    fuzzFrame("Balanced longRuns/256K L9", longRuns, parallelOptions(cyfold::Profile::Balanced, 262144u, 9u), 1000);
    {
        auto o = parallelOptions(cyfold::Profile::Structured, 131072u, 5u);
        fuzzFrame("Structured floats/128K", floats, o, 1500);
        o.level = 1u;
        fuzzFrame("Structured floats/128K L1", floats, o, 1000);
    }
    {
        auto o = parallelOptions(cyfold::Profile::Texture, 65536u, 5u);
        o.textureFormat = cyfold::TextureFormat::BC7;
        fuzzFrame("Texture BC7/64K", bc7, o, 1500);
    }

    if (gFailures != 0) {
        std::cerr << gFailures << " failure(s)\n";
        return 1;
    }
    std::cout << "ParallelLayoutRegression: all checks passed\n";
    return 0;
}
