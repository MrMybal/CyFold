#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "cyfold/CyFold.h"

namespace {

int gFailures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] FastRegression.cpp:" << line << " -> " << expr << "\n";
        ++gFailures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

std::vector<uint8_t> makeTextLikeCorpus(size_t size) {
    const char* phrases[] = {
        "{\"entity\":1024,\"transform\":{\"pos\":[12.5,3.25,-98.0],\"rot\":[0,0,0,1]},\"mesh\":\"asteroid_lod0\"}\n",
        "{\"entity\":1025,\"transform\":{\"pos\":[12.5,4.25,-97.0],\"rot\":[0,0,0,1]},\"mesh\":\"asteroid_lod0\"}\n",
        "{\"entity\":1026,\"transform\":{\"pos\":[13.5,3.25,-98.0],\"rot\":[0,0,0,1]},\"mesh\":\"asteroid_lod1\"}\n",
        "{\"entity\":1027,\"transform\":{\"pos\":[14.5,5.25,-96.0],\"rot\":[0,0,0,1]},\"mesh\":\"station_hull_a\"}\n",
    };
    std::vector<uint8_t> out;
    out.reserve(size);
    size_t idx = 0u;
    while (out.size() < size) {
        const char* p = phrases[idx % 4u];
        const size_t len = std::strlen(p);
        const size_t take = (out.size() + len <= size) ? len : (size - out.size());
        out.insert(out.end(), reinterpret_cast<const uint8_t*>(p), reinterpret_cast<const uint8_t*>(p) + take);
        ++idx;
    }
    return out;
}

std::vector<uint8_t> makePseudoRandom(size_t size, uint64_t seed) {
    std::vector<uint8_t> out(size);
    uint64_t x = seed;
    for (size_t i = 0u; i < size; ++i) {
        x ^= x << 13u;
        x ^= x >> 7u;
        x ^= x << 17u;
        out[i] = static_cast<uint8_t>((x >> 24u) & 0xFFu);
    }
    return out;
}

void testFastRoundTripAndRatios() {
    const std::vector<std::vector<uint8_t>> datasets = {
        {},
        {0x5Au},
        {1u, 2u, 3u, 4u, 5u, 6u, 7u},
        std::vector<uint8_t>(65536u, 0x00u),
        std::vector<uint8_t>(70000u, 0xCCu),
        makeTextLikeCorpus(16384u),
        makeTextLikeCorpus(65536u),
        makeTextLikeCorpus(250000u),
        makePseudoRandom(150000u, 0x123456789ABCDEFULL),
    };

    for (size_t di = 0u; di < datasets.size(); ++di) {
        const auto& data = datasets[di];
        for (uint8_t level : {uint8_t{1}, uint8_t{3}, uint8_t{6}, uint8_t{9}}) {
            cyfold::CompressOptions opts{};
            opts.profile = cyfold::Profile::Fast;
            opts.level = level;
            opts.maxThreads = 1u;

            auto c1 = cyfold::compress(data, opts);
            CHECK(c1.isOk());
            if (!c1.isOk()) {
                continue;
            }
            CHECK(c1.value().size() <= cyfold::maxCompressedSize(data.size(), opts.blockSize));

            // Multi-thread determinism check
            opts.maxThreads = 4u;
            auto c4 = cyfold::compress(data, opts);
            CHECK(c4.isOk());
            CHECK(c4.value() == c1.value());

            // Incompressible random data must fall back to StoredRaw with zero expansion
            if (di == 8u) {
                auto info = cyfold::inspectFrame(c1.value());
                CHECK(info.isOk());
                if (info.isOk()) {
                    for (const auto& b : info.value().blocks) {
                        CHECK((b.blockCodecMode & 0xFFu) == cyfold::gpu::kBlockModeStoredRaw);
                    }
                }
            }

            // Text-like 250KB corpus must achieve strong compression (> 4x)
            if (di == 7u) {
                const double ratio = static_cast<double>(data.size()) / static_cast<double>(c1.value().size());
                CHECK(ratio > 4.0);
            }

            // Verify bit-exact decode across all supported SIMD backends
            const cyfold::SimdBackend backends[] = {
                cyfold::SimdBackend::Scalar,
                cyfold::SimdBackend::Sse2,
                cyfold::SimdBackend::Avx2,
                cyfold::SimdBackend::Avx512,
                cyfold::SimdBackend::Neon,
            };

            for (auto backend : backends) {
                if (!cyfold::isSimdBackendSupported(backend)) {
                    continue;
                }
                cyfold::setSimdBackendOverride(backend);
                auto dec = cyfold::decompress(c1.value());
                CHECK(dec.isOk());
                if (dec.isOk()) {
                    CHECK(dec.value() == data);
                }
            }
            cyfold::setSimdBackendOverride(cyfold::SimdBackend::Automatic);
        }
    }
}

void testFastRandomBlockAccess() {
    auto data = makeTextLikeCorpus(220000u);
    cyfold::CompressOptions opts{};
    opts.profile = cyfold::Profile::Fast;
    opts.blockSize = 32768u;
    opts.maxThreads = 4u;

    auto comp = cyfold::compress(data, opts);
    CHECK(comp.isOk());
    if (!comp.isOk()) {
        return;
    }

    auto info = cyfold::inspectFrame(comp.value());
    CHECK(info.isOk());
    if (!info.isOk()) {
        return;
    }

    CHECK(info.value().blockCount == 7u);
    for (uint32_t bi = 0u; bi < info.value().blockCount; ++bi) {
        std::vector<uint8_t> blockOut(opts.blockSize);
        auto bres = cyfold::decompressBlock(comp.value(), bi, blockOut);
        CHECK(bres.isOk());
        if (bres.isOk()) {
            const size_t off = static_cast<size_t>(bi) * opts.blockSize;
            const size_t len = (off + opts.blockSize <= data.size()) ? opts.blockSize : (data.size() - off);
            CHECK(bres.value() == len);
            CHECK(std::memcmp(blockOut.data(), data.data() + off, len) == 0);
        }
    }
}

} // namespace

int main() {
    testFastRoundTripAndRatios();
    testFastRandomBlockAccess();

    if (gFailures != 0) {
        std::cerr << "[SUMMARY] FastRegression FAILED with " << gFailures << " error(s).\n";
        return 1;
    }
    std::cout << "[SUMMARY] FastRegression PASSED (0 errors).\n";
    return 0;
}
