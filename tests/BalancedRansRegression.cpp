#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "cyfold/CyFold.h"

namespace {

int gFailures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] BalancedRansRegression.cpp:" << line << " -> " << expr << "\n";
        ++gFailures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

std::vector<uint8_t> makeSkewedSymbols(size_t n) {
    std::vector<uint8_t> out(n);
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (size_t i = 0u; i < n; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const uint32_t r = static_cast<uint32_t>((rng >> 32u) & 0xFFu);
        if (r < 120u) {
            out[i] = 0u;
        } else if (r < 190u) {
            out[i] = 1u;
        } else if (r < 230u) {
            out[i] = 2u;
        } else if (r < 250u) {
            out[i] = static_cast<uint8_t>(3u + (r & 7u));
        } else {
            out[i] = static_cast<uint8_t>(r);
        }
    }
    return out;
}

std::vector<uint8_t> makeMixedSourceCorpus(size_t size) {
    const char* lines[] = {
        "struct MeshletCluster { uint32_t vertexOffset; uint32_t triangleOffset; float bounds[4]; };\n",
        "void decodeClusterPage(const uint8_t* src, uint8_t* dst, uint32_t blockIndex, uint32_t count) {\n",
        "    for (uint32_t i = 0; i < count; ++i) { dst[i] = src[i ^ (blockIndex & 7u)]; }\n",
        "}\n",
        "// Deterministic streaming payload with structured offsets and repeated identifiers.\n",
        "cyfold::CompressOptions opts{.profile = cyfold::Profile::Balanced, .level = 9};\n",
    };
    std::vector<uint8_t> out;
    out.reserve(size);
    uint32_t counter = 0u;
    while (out.size() < size) {
        const char* s = lines[(counter * 7u + (counter >> 2u)) % 6u];
        const size_t len = std::strlen(s);
        const size_t take = (out.size() + len <= size) ? len : (size - out.size());
        out.insert(out.end(), reinterpret_cast<const uint8_t*>(s), reinterpret_cast<const uint8_t*>(s) + take);
        if (out.size() + 8u < size && (counter % 5u == 0u)) {
            char tag[8];
            std::snprintf(tag, sizeof(tag), "%05u;\n", counter % 10000u);
            out.insert(out.end(), reinterpret_cast<const uint8_t*>(tag), reinterpret_cast<const uint8_t*>(tag) + 7u);
        }
        ++counter;
    }
    return out;
}

void testRans32StandaloneAndSimdParity() {
    const std::vector<std::vector<uint8_t>> streams = {
        {},
        {7u},
        std::vector<uint8_t>(31u, 0x33u),
        std::vector<uint8_t>(4096u, 0xAAu),
        makeSkewedSymbols(513u),
        makeSkewedSymbols(32768u),
        makeSkewedSymbols(65536u),
    };

    const cyfold::SimdBackend backends[] = {
        cyfold::SimdBackend::Scalar,
        cyfold::SimdBackend::Sse2,
        cyfold::SimdBackend::Avx2,
        cyfold::SimdBackend::Avx512,
        cyfold::SimdBackend::Neon,
    };

    for (size_t i = 0u; i < streams.size(); ++i) {
        std::vector<uint8_t> encoded;
        auto st = cyfold::encodeRans32(streams[i], encoded);
        CHECK(st.isOk());

        // Skewed 64KB stream should achieve ~3x+ entropy compression
        if (i == 6u) {
            const double ratio = static_cast<double>(streams[i].size()) / static_cast<double>(encoded.size());
            std::cout << "[INFO] Rans32 skewed 64KB ratio = " << ratio << "x\n";
            CHECK(ratio > 2.5);
        }

        for (auto backend : backends) {
            if (!cyfold::isSimdBackendSupported(backend)) {
                continue;
            }
            cyfold::setSimdBackendOverride(backend);
            std::vector<uint8_t> decoded(streams[i].size(), 0x55u);
            auto dst = cyfold::decodeRans32(encoded, decoded);
            CHECK(dst.isOk());
            CHECK(decoded == streams[i]);
        }
        cyfold::setSimdBackendOverride(cyfold::SimdBackend::Automatic);
    }
}

void testBalancedAllLevelsAndMonotonicity() {
    const auto corpus = makeMixedSourceCorpus(180000u);

    size_t fastSize = 0u;
    size_t lazySize = 0u;
    size_t optimalSize = 0u;

    for (uint8_t level = 1u; level <= 9u; ++level) {
        cyfold::CompressOptions opts{};
        opts.profile = cyfold::Profile::Balanced;
        opts.level = level;
        opts.maxThreads = 1u;

        auto c1 = cyfold::compress(corpus, opts);
        CHECK(c1.isOk());
        if (!c1.isOk()) {
            continue;
        }

        // Multi-thread determinism check
        opts.maxThreads = 4u;
        auto c4 = cyfold::compress(corpus, opts);
        CHECK(c4.isOk());
        CHECK(c4.value() == c1.value());

        if (level == 1u) fastSize = c1.value().size();
        if (level == 5u) lazySize = c1.value().size();
        if (level == 9u) optimalSize = c1.value().size();

        // Verify bit-exact decode across all supported SIMD backends
        const cyfold::SimdBackend backends[] = {
            cyfold::SimdBackend::Scalar,
            cyfold::SimdBackend::Avx2,
            cyfold::SimdBackend::Avx512,
            cyfold::SimdBackend::Neon,
        };
        for (auto b : backends) {
            if (!cyfold::isSimdBackendSupported(b)) {
                continue;
            }
            cyfold::setSimdBackendOverride(b);
            auto dec = cyfold::decompress(c1.value());
            CHECK(dec.isOk());
            if (dec.isOk()) {
                CHECK(dec.value() == corpus);
            }
        }
        cyfold::setSimdBackendOverride(cyfold::SimdBackend::Automatic);
    }

    // Compare against Fast profile
    cyfold::CompressOptions fastOpts{};
    fastOpts.profile = cyfold::Profile::Fast;
    fastOpts.level = 5u;
    auto fastFrame = cyfold::compress(corpus, fastOpts);
    CHECK(fastFrame.isOk());

    std::cout << "[INFO] Mixed 180KB sizes: Fast=" << fastFrame.value().size()
              << " Balanced-L1=" << fastSize
              << " Balanced-L5(Lazy)=" << lazySize
              << " Balanced-L9(Optimal)=" << optimalSize << "\n";

    // General ratio monotonicity: Optimal >= Lazy >= Fast(L1) (i.e. smaller or equal byte size)
    CHECK(lazySize <= fastSize);
    CHECK(optimalSize <= lazySize);
    CHECK(optimalSize < fastFrame.value().size());
}

} // namespace

int main() {
    testRans32StandaloneAndSimdParity();
    testBalancedAllLevelsAndMonotonicity();

    if (gFailures != 0) {
        std::cerr << "[SUMMARY] BalancedRansRegression FAILED with " << gFailures << " error(s).\n";
        return 1;
    }
    std::cout << "[SUMMARY] BalancedRansRegression PASSED (0 errors).\n";
    return 0;
}
