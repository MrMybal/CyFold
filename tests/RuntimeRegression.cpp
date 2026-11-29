// Regression tests for the runtime / game-streaming hardening pass:
// strict frame directory validation, streaming block API, parallel decode, persistent job system,
// wild-copy LZ decoders on every SIMD backend, optimal-parser time bound, Structured BitPackRle on
// 64 KiB blocks, Profile::Auto, minSavingsPercent and alpha-aware texture RDO.

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "cyfold/CyFold.h"

namespace {

int gFailures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] RuntimeRegression.cpp:" << line << " -> " << expr << "\n";
        ++gFailures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

uint64_t gRng = 0x243F6A8885A308D3ULL;
uint64_t nextRand() {
    gRng ^= gRng << 13u;
    gRng ^= gRng >> 7u;
    gRng ^= gRng << 17u;
    return gRng;
}

uint32_t readLe32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

void writeLe32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8u);
    p[2] = static_cast<uint8_t>(v >> 16u);
    p[3] = static_cast<uint8_t>(v >> 24u);
}

void fixHeaderChecksum(std::vector<uint8_t>& frame) {
    writeLe32(frame.data() + 44u, static_cast<uint32_t>(cyfold::xxh64(frame.data(), 44u, 0ULL)));
}

std::vector<cyfold::SimdBackend> supportedBackends() {
    std::vector<cyfold::SimdBackend> out;
    for (auto b : {cyfold::SimdBackend::Scalar, cyfold::SimdBackend::Sse2, cyfold::SimdBackend::Avx2,
                   cyfold::SimdBackend::Avx512, cyfold::SimdBackend::Neon}) {
        if (cyfold::isSimdBackendSupported(b)) {
            out.push_back(b);
        }
    }
    return out;
}

// Periodic data with sparse noise: exercises every match offset class (1, 2..15, >= 16) and the
// exact-copy tail path near the end of blocks of odd sizes.
void testWildCopyAllOffsetsAllBackends() {
    const auto backends = supportedBackends();
    for (uint32_t period = 1u; period <= 40u; ++period) {
        for (size_t size : {size_t{15}, size_t{16}, size_t{17}, size_t{33}, size_t{65}, size_t{1000},
                            size_t{16383}, size_t{16385}, size_t{40000}}) {
            std::vector<uint8_t> in(size);
            std::vector<uint8_t> unit(period);
            for (auto& b : unit) b = static_cast<uint8_t>(nextRand());
            for (size_t i = 0u; i < size; ++i) {
                in[i] = (nextRand() % 97u == 0u) ? static_cast<uint8_t>(nextRand()) : unit[i % period];
            }
            for (auto profile : {cyfold::Profile::Fast, cyfold::Profile::Balanced}) {
                for (uint8_t level : {uint8_t{1}, uint8_t{5}, uint8_t{9}}) {
                    cyfold::CompressOptions o{};
                    o.profile = profile;
                    o.level = level;
                    o.blockSize = 16384u;
                    auto c = cyfold::compress(in, o);
                    CHECK(c.isOk());
                    if (!c.isOk()) continue;
                    for (auto be : backends) {
                        cyfold::setSimdBackendOverride(be);
                        auto d = cyfold::decompress(c.value());
                        CHECK(d.isOk() && d.value() == in);
                    }
                    cyfold::setSimdBackendOverride(cyfold::SimdBackend::Automatic);
                }
            }
        }
    }
}

// Every rANS kernel compiled in and supported by this CPU must match the scalar decoder, including
// kernels the dispatcher would not pick here (e.g. AVX-512 rANS on CPUs flagged slowGather512).
void testRansKernelsDirect() {
    for (size_t n : {size_t{256}, size_t{300}, size_t{4097}, size_t{65536}}) {
        for (uint32_t alphabet : {2u, 5u, 40u, 256u}) {
            std::vector<uint8_t> in(n);
            for (auto& b : in) b = static_cast<uint8_t>(nextRand() % alphabet);
            std::vector<uint8_t> enc;
            CHECK(cyfold::encodeRans32(in, enc).isOk());
            std::vector<uint8_t> ref(n);
            CHECK(cyfold::decodeRans32Scalar(enc, ref).isOk() && ref == in);
#if defined(CYFOLD_HAS_AVX2_TU)
            if (cyfold::isSimdBackendSupported(cyfold::SimdBackend::Avx2)) {
                std::vector<uint8_t> out(n);
                CHECK(cyfold::decodeRans32Avx2(enc, out).isOk() && out == in);
            }
#endif
#if defined(CYFOLD_HAS_AVX512_TU)
            if (cyfold::isSimdBackendSupported(cyfold::SimdBackend::Avx512)) {
                std::vector<uint8_t> out(n);
                CHECK(cyfold::decodeRans32Avx512(enc, out).isOk() && out == in);
            }
#endif
#if defined(CYFOLD_HAS_NEON_TU)
            if (cyfold::isSimdBackendSupported(cyfold::SimdBackend::Neon)) {
                std::vector<uint8_t> out(n);
                CHECK(cyfold::decodeRans32Neon(enc, out).isOk() && out == in);
            }
#endif
        }
    }
}

void testStrictDirectoryValidation() {
    std::vector<uint8_t> in(40000u);
    for (size_t i = 0u; i < in.size(); ++i) in[i] = static_cast<uint8_t>((i * 7u) ^ (i >> 5u));
    cyfold::CompressOptions o{};
    o.blockSize = 16384u;
    auto c = cyfold::compress(in, o);
    CHECK(c.isOk());
    const std::vector<uint8_t> good = c.value();
    CHECK(cyfold::inspectFrame(good).isOk());
    const size_t dir = 48u;

    {   // directoryOffset must be exactly 48
        auto f = good;
        writeLe32(f.data() + 40u, 52u);
        fixHeaderChecksum(f);
        CHECK(!cyfold::inspectFrame(f).isOk());
    }
    {   // payload offsets must be 4-byte aligned
        auto f = good;
        writeLe32(f.data() + dir + 0u, readLe32(f.data() + dir + 0u) + 1u);
        CHECK(!cyfold::inspectFrame(f).isOk());
    }
    {   // non-final blocks must hold exactly blockSize bytes (sizes 7232/16384/16384 sum to 40000)
        auto f = good;
        writeLe32(f.data() + dir + 0u * 32u + 12u, 7232u);
        writeLe32(f.data() + dir + 1u * 32u + 16u, 7232u);
        writeLe32(f.data() + dir + 2u * 32u + 12u, 16384u);
        writeLe32(f.data() + dir + 2u * 32u + 16u, 23616u);
        CHECK(!cyfold::inspectFrame(f).isOk());
    }
    {   // payloads may not overlap
        auto f = good;
        writeLe32(f.data() + dir + 1u * 32u + 0u, readLe32(f.data() + dir + 0u));
        CHECK(!cyfold::inspectFrame(f).isOk());
    }
}

void testStreamingApi() {
    std::vector<uint8_t> in(200001u);
    for (size_t i = 0u; i < in.size(); ++i) in[i] = static_cast<uint8_t>((i % 251u) * 3u + (i / 4096u));
    cyfold::CompressOptions o{};
    o.profile = cyfold::Profile::Balanced;
    o.blockSize = 32768u;
    auto c = cyfold::compress(in, o);
    CHECK(c.isOk());
    const auto& frame = c.value();

    // 1. header only -> directory size
    auto dirBytes = cyfold::frameDirectoryBytes(std::span<const uint8_t>(frame.data(), 48u));
    CHECK(dirBytes.isOk());
    if (!dirBytes.isOk()) return;
    CHECK(dirBytes.value() == 48u + 7u * 32u);

    // 2. header + directory only (payloads not provided)
    auto info = cyfold::inspectFrameDirectory(std::span<const uint8_t>(frame.data(), dirBytes.value()), frame.size());
    CHECK(info.isOk());
    if (!info.isOk()) return;
    CHECK(!cyfold::inspectFrameDirectory(std::span<const uint8_t>(frame.data(), dirBytes.value() - 1u), frame.size()).isOk());

    // 3. each block from its own payload bytes
    std::vector<uint8_t> out(in.size());
    for (uint32_t b = 0u; b < info.value().blockCount; ++b) {
        const auto& d = info.value().blocks[b];
        const std::vector<uint8_t> payload(frame.begin() + static_cast<ptrdiff_t>(cyfold::blockCompressedOffset(d)),
                                           frame.begin() + static_cast<ptrdiff_t>(cyfold::blockCompressedOffset(d) + d.compressedSize));
        auto r = cyfold::decodeBlock(info.value(), b, payload, std::span<uint8_t>(out).subspan(cyfold::blockUncompressedOffset(d)));
        CHECK(r.isOk() && r.value() == d.uncompressedSize);
        if (!payload.empty()) {
            auto bad = cyfold::decodeBlock(info.value(), b, std::span<const uint8_t>(payload.data(), payload.size() - 1u), out);
            CHECK(!bad.isOk());
        }
    }
    CHECK(out == in);
    CHECK(!cyfold::decodeBlock(info.value(), 99u, {}, out).isOk());

    // 4. random access with a pre-parsed FrameInfo
    std::vector<uint8_t> blk(32768u);
    auto rb = cyfold::decompressBlock(info.value(), frame, 3u, blk);
    CHECK(rb.isOk() && std::memcmp(blk.data(), in.data() + 3u * 32768u, rb.value()) == 0);
}

void testParallelDecodeAndJobSystem() {
    std::vector<uint8_t> in(3u * 1024u * 1024u + 77u);
    for (size_t i = 0u; i < in.size(); ++i) in[i] = static_cast<uint8_t>((i * 31u) >> (i % 7u));
    cyfold::CompressOptions o{};
    o.profile = cyfold::Profile::Auto;
    o.maxThreads = 4u;
    auto c = cyfold::compress(in, o);
    CHECK(c.isOk());
    if (!c.isOk()) return;

    cyfold::DefaultJobSystem pool(6u);
    for (int round = 0; round < 3; ++round) { // the pool is reused across calls
        std::vector<uint8_t> out(in.size());
        auto r = cyfold::decompressToBuffer(c.value(), out, cyfold::DecodeLimits::streaming(), pool);
        CHECK(r.isOk() && out == in);
    }

    // A throwing task must surface on the caller (not std::terminate), and the pool stays usable.
    bool caught = false;
    try {
        pool.parallelFor(64u, [](uint32_t i) {
            if (i == 7u) throw std::runtime_error("task failure");
        });
    } catch (const std::runtime_error&) {
        caught = true;
    }
    CHECK(caught);
    std::vector<uint32_t> hits(1000u, 0u);
    pool.parallelFor(1000u, [&](uint32_t i) { hits[i] += 1u; });
    bool allOnce = true;
    for (uint32_t h : hits) allOnce = allOnce && (h == 1u);
    CHECK(allOnce);

    // Nested parallelFor from inside a task runs inline (no deadlock).
    std::vector<uint32_t> nested(16u * 16u, 0u);
    pool.parallelFor(16u, [&](uint32_t i) {
        pool.parallelFor(16u, [&](uint32_t j) { nested[i * 16u + j] += 1u; });
    });
    bool nestedOk = true;
    for (uint32_t h : nested) nestedOk = nestedOk && (h == 1u);
    CHECK(nestedOk);
}

void testOptimalParserIsLinearOnRuns() {
    std::vector<uint8_t> in(2u * 1024u * 1024u, 0u);
    const char rec[] = "{\"id\":0,\"lod\":0,\"flags\":7,\"material\":\"rock_basalt\"}\n";
    for (size_t i = in.size() / 2u; i < in.size(); ++i) in[i] = static_cast<uint8_t>(rec[i % (sizeof(rec) - 1u)]);
    cyfold::CompressOptions o{};
    o.profile = cyfold::Profile::Balanced;
    o.level = 9u;
    const auto t0 = std::chrono::steady_clock::now();
    auto c = cyfold::compress(in, o);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(c.isOk());
    std::cout << "[INFO] Balanced L9 on 2 MiB of runs: " << sec << " s\n";
    CHECK(sec < 5.0); // was ~70 s before the long-match skip
    if (c.isOk()) {
        auto d = cyfold::decompress(c.value());
        CHECK(d.isOk() && d.value() == in);
    }
}

void testStructuredBitPackRleOn64KBlocks() {
    std::vector<uint8_t> rgba(512u * 1024u);
    for (size_t i = 0u; i < rgba.size(); ++i) rgba[i] = (i % 4u == 3u) ? 0xFFu : static_cast<uint8_t>(nextRand());
    for (uint32_t bs : {16384u, 32768u, 65536u}) {
        cyfold::CompressOptions o{};
        o.profile = cyfold::Profile::Structured;
        o.blockSize = bs;
        o.structuredStride = 4u;
        o.structuredFilterMask = static_cast<uint8_t>(cyfold::StructuredFilter::BitPackRle);
        auto c = cyfold::compress(rgba, o);
        CHECK(c.isOk());
        if (!c.isOk()) continue;
        auto d = cyfold::decompress(c.value());
        CHECK(d.isOk() && d.value() == rgba);
        auto info = cyfold::inspectFrame(c.value());
        CHECK(info.isOk());
        if (!info.isOk()) continue;
        for (const auto& b : info.value().blocks) {
            if ((b.blockCodecMode & 0xFFu) == cyfold::gpu::kBlockModeStructured) {
                const uint32_t filteredSize = readLe32(c.value().data() + cyfold::blockCompressedOffset(b) + 12u);
                CHECK(filteredSize <= b.uncompressedSize); // never expands (GPU-decodable in place)
            }
        }
    }
}

void testAutoProfileAndMinSavings() {
    std::vector<uint8_t> in;
    const char* txt = "player.inventory.slot[3] = {\"id\":\"potion\",\"count\":12}\n";
    while (in.size() < 128u * 1024u) in.insert(in.end(), txt, txt + std::strlen(txt));
    for (uint32_t i = 0u; i < 32768u; ++i) { // float32 SoA
        const float v = 100.0f + static_cast<float>(i % 1000u) * 0.01f;
        uint8_t b[4];
        std::memcpy(b, &v, 4u);
        in.insert(in.end(), b, b + 4);
    }
    for (uint32_t i = 0u; i < 65536u; ++i) in.push_back(static_cast<uint8_t>(nextRand())); // noise

    cyfold::CompressOptions o{};
    o.profile = cyfold::Profile::Auto;
    o.level = 6u;
    auto c = cyfold::compress(in, o);
    CHECK(c.isOk());
    if (c.isOk()) {
        auto info = cyfold::inspectFrame(c.value());
        CHECK(info.isOk() && info.value().profile == cyfold::Profile::Auto);
        auto d = cyfold::decompress(c.value());
        CHECK(d.isOk() && d.value() == in);
        bool sawRaw = false;
        for (const auto& b : info.value().blocks) sawRaw = sawRaw || (b.blockCodecMode & 0xFFu) == 0u;
        CHECK(sawRaw); // the noise block is stored raw
    }

    cyfold::CompressOptions bad{};
    bad.profile = static_cast<cyfold::Profile>(7);
    CHECK(!cyfold::compress(in, bad).isOk());

    // minSavingsPercent: a block saving less than the threshold is stored raw.
    std::vector<uint8_t> mild(65536u);
    for (size_t i = 0u; i < mild.size(); ++i) mild[i] = (i % 8u == 0u) ? 0u : static_cast<uint8_t>(nextRand());
    cyfold::CompressOptions ms{};
    ms.profile = cyfold::Profile::Balanced;
    ms.minSavingsPercent = 50u;
    auto cm = cyfold::compress(mild, ms);
    CHECK(cm.isOk());
    if (cm.isOk()) {
        auto info = cyfold::inspectFrame(cm.value());
        CHECK(info.isOk() && (info.value().blocks[0].blockCodecMode & 0xFFu) == 0u);
    }
}

// Profile::Auto below level 6 must still find the right Structured stride (2 / 4 / 8) through the
// estimator instead of always trying stride 4.
void testAutoPicksStructuredStride() {
    struct Case { uint32_t stride; std::vector<uint8_t> data; };
    std::vector<Case> cases;
    {
        std::vector<uint8_t> v(1u << 20);
        for (size_t i = 0u; i < v.size() / 2u; ++i) {
            const uint16_t x = static_cast<uint16_t>(i / 3u + nextRand() % 48u);
            std::memcpy(&v[i * 2u], &x, 2u);
        }
        cases.push_back({2u, std::move(v)});
    }
    {
        std::vector<uint8_t> v(1u << 20);
        for (size_t i = 0u; i < v.size() / 8u; ++i) {
            const double x = 6.371e6 + static_cast<double>(i % 4096u) * 0.25 + static_cast<double>(nextRand() % 100u) * 1e-3;
            std::memcpy(&v[i * 8u], &x, 8u);
        }
        cases.push_back({8u, std::move(v)});
    }
    for (const auto& c : cases) {
        cyfold::CompressOptions a{};
        a.profile = cyfold::Profile::Auto;
        a.level = 5u;
        cyfold::CompressOptions st{};
        st.profile = cyfold::Profile::Structured;
        st.level = 5u;
        st.structuredStride = static_cast<uint8_t>(c.stride);
        auto ca = cyfold::compress(c.data, a);
        auto cs = cyfold::compress(c.data, st);
        CHECK(ca.isOk() && cs.isOk());
        if (!ca.isOk() || !cs.isOk()) continue;
        // Within 1 % of the hand-picked stride.
        CHECK(ca.value().size() * 100u <= cs.value().size() * 101u);
        auto d = cyfold::decompress(ca.value());
        CHECK(d.isOk() && d.value() == c.data);
    }
}

// Alpha of a BC1 texel: index 3 in 3-colour mode (c0 <= c1) is transparent.
uint8_t bc1Alpha(const uint8_t* blk, uint32_t texel) {
    const uint32_t c0 = static_cast<uint32_t>(blk[0]) | (static_cast<uint32_t>(blk[1]) << 8u);
    const uint32_t c1 = static_cast<uint32_t>(blk[2]) | (static_cast<uint32_t>(blk[3]) << 8u);
    const uint32_t idx = (readLe32(blk + 4u) >> (texel * 2u)) & 3u;
    return (c0 <= c1 && idx == 3u) ? 0u : 255u;
}

void testTextureRdoAlphaAndCoverage() {
    // BC1: alternate opaque 4-colour blocks and cut-out 3-colour blocks with similar colours.
    std::vector<uint8_t> bc1(8u * 4096u);
    for (size_t i = 0u; i < 4096u; ++i) {
        uint8_t* b = bc1.data() + i * 8u;
        const uint16_t base = static_cast<uint16_t>(0x7BEFu + (i % 8u));
        if (i % 2u == 0u) { // opaque: c0 > c1
            writeLe32(b, static_cast<uint32_t>(base + 1u) | (static_cast<uint32_t>(base) << 16u));
            writeLe32(b + 4u, static_cast<uint32_t>(nextRand()) & 0x55555555u); // indices 0/1 only
        } else {            // cut-out: c0 <= c1, half the texels transparent (index 3)
            writeLe32(b, static_cast<uint32_t>(base) | (static_cast<uint32_t>(base + 1u) << 16u));
            writeLe32(b + 4u, 0xFF00FF00u);
        }
    }
    cyfold::CompressOptions o{};
    o.profile = cyfold::Profile::Texture;
    o.textureFormat = cyfold::TextureFormat::BC1;
    o.rdoLambda = 50.0f; // very aggressive
    auto c = cyfold::compress(bc1, o);
    CHECK(c.isOk());
    if (c.isOk()) {
        auto d = cyfold::decompress(c.value());
        CHECK(d.isOk());
        if (d.isOk()) {
            bool alphaPreserved = true;
            for (size_t i = 0u; i < 4096u; ++i) {
                for (uint32_t t = 0u; t < 16u; ++t) {
                    alphaPreserved = alphaPreserved && bc1Alpha(bc1.data() + i * 8u, t) == bc1Alpha(d.value().data() + i * 8u, t);
                }
            }
            CHECK(alphaPreserved);
        }
    }

    // ASTC and non-mode-6 BC7 are never modified by RDO (no exact decoder to bound the error).
    std::vector<uint8_t> blocks16(16u * 4096u);
    for (size_t i = 0u; i < blocks16.size(); ++i) blocks16[i] = static_cast<uint8_t>((i / 16u) % 7u + (i % 16u));
    for (size_t i = 0u; i < 4096u; ++i) blocks16[i * 16u] = 0x01u; // BC7 mode 0
    for (auto fmt : {cyfold::TextureFormat::ASTC, cyfold::TextureFormat::BC7}) {
        cyfold::CompressOptions t{};
        t.profile = cyfold::Profile::Texture;
        t.textureFormat = fmt;
        t.rdoLambda = 50.0f;
        auto ct = cyfold::compress(blocks16, t);
        CHECK(ct.isOk());
        if (ct.isOk()) {
            auto dt = cyfold::decompress(ct.value());
            CHECK(dt.isOk() && dt.value() == blocks16);
        }
    }
}

void testHashAndFastStreamContracts() {
    // XXH64 of the empty input (also with a null pointer): reference value.
    CHECK(cyfold::xxh64(nullptr, 0u, 0ULL) == 0xEF46DB3751D8E999ULL);

    // Fast block with matchCount > tokenCount is rejected up front.
    std::vector<uint8_t> bad(16u + 8u + 1u, 0u);
    writeLe32(bad.data() + 0u, 1u); // tokenCount
    writeLe32(bad.data() + 4u, 0u); // literalCount
    writeLe32(bad.data() + 8u, 3u); // matchCount
    writeLe32(bad.data() + 12u, 0u);
    std::vector<uint8_t> out(8u);
    CHECK(!cyfold::decodeFastBlock(bad, out).isOk());
}

} // namespace

int main() {
    testWildCopyAllOffsetsAllBackends();
    testRansKernelsDirect();
    testStrictDirectoryValidation();
    testStreamingApi();
    testParallelDecodeAndJobSystem();
    testOptimalParserIsLinearOnRuns();
    testStructuredBitPackRleOn64KBlocks();
    testAutoProfileAndMinSavings();
    testAutoPicksStructuredStride();
    testTextureRdoAlphaAndCoverage();
    testHashAndFastStreamContracts();

    if (gFailures != 0) {
        std::cerr << "[SUMMARY] RuntimeRegression FAILED with " << gFailures << " error(s).\n";
        return 1;
    }
    std::cout << "[SUMMARY] RuntimeRegression PASSED.\n";
    return 0;
}
